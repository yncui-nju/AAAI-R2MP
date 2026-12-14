from dataclasses import dataclass
import math
import time
import numpy as np
import torch
from scipy.sparse import coo_matrix
from sklearn.cluster import BisectingKMeans
from sklearn.preprocessing import normalize


@dataclass
class AlignmentPairClusterIndex:
    source_entity_group: torch.Tensor
    target_entity_group: torch.Tensor
    source_group_count: int
    target_group_count: int
    source_group_relation_profile: torch.Tensor
    target_group_relation_profile: torch.Tensor
    pattern_source_group: torch.Tensor
    pattern_target_group: torch.Tensor
    pair_cluster: torch.Tensor
    cluster_count: int
    mean_pool_size: float
    min_pool_size: int
    max_pool_size: int
    build_seconds: float


def build_relation_signature_matrix(triples, entity_num, relation_offset):
    """Build L2-normalized, direction-aware one-hop relation signatures."""
    triples = np.asarray(triples, dtype=np.int64)
    if triples.size == 0:
        return coo_matrix((entity_num, 2 * relation_offset), dtype=np.float32).tocsr()
    if triples[:, 1].max(initial=-1) >= relation_offset:
        raise ValueError("cluster signatures must use triples before inversion")
    rows = np.concatenate([triples[:, 0], triples[:, 2]])
    columns = np.concatenate([triples[:, 1], relation_offset + triples[:, 1]])
    values = np.ones(rows.size, dtype=np.float32)
    signatures = coo_matrix(
        (values, (rows, columns)),
        shape=(entity_num, 2 * relation_offset),
        dtype=np.float32,
    ).tocsr()
    signatures.sum_duplicates()
    signatures.data.fill(1.0)
    return normalize(signatures, norm="l2", axis=1, copy=False)


def _normalized_rows(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _assign_by_cosine(signatures, centers, batch_size=10000):
    labels = np.empty(signatures.shape[0], dtype=np.int64)
    center_columns = centers.T
    for start in range(0, signatures.shape[0], batch_size):
        end = min(signatures.shape[0], start + batch_size)
        scores = signatures[start:end].dot(center_columns)
        labels[start:end] = np.asarray(scores).argmax(axis=1)
    return labels


def _refine_spherical_clusters(signatures, centers, iterations=3):
    centers = _normalized_rows(centers)
    for _ in range(iterations):
        labels = _assign_by_cosine(signatures, centers)
        updated = centers.copy()
        for cluster in range(centers.shape[0]):
            members = np.flatnonzero(labels == cluster)
            if members.size:
                updated[cluster] = np.asarray(signatures[members].mean(axis=0)).ravel()
        centers = _normalized_rows(updated)
    return (_assign_by_cosine(signatures, centers), centers)


def build_alignment_pair_cluster_index(
    source_signatures,
    target_signatures,
    source_entity_ids,
    target_entity_ids,
    source_anchor_ids,
    target_anchor_ids,
    entity_num,
    seed,
    device,
    source_group_count=None,
    target_group_count=None,
    grouping_mode="structural",
):
    """Cluster every entity by local role and type pairs bilaterally."""
    started = time.time()
    source_entity_ids = np.asarray(source_entity_ids, dtype=np.int64)
    target_entity_ids = np.asarray(target_entity_ids, dtype=np.int64)
    source_anchor_ids = np.asarray(source_anchor_ids, dtype=np.int64)
    target_anchor_ids = np.asarray(target_anchor_ids, dtype=np.int64)
    pair_count = source_anchor_ids.size
    if pair_count == 0 or target_anchor_ids.size != pair_count:
        raise ValueError("pair clustering requires non-empty aligned train pairs")
    source_side_signatures = source_signatures[source_entity_ids]
    target_side_signatures = target_signatures[target_entity_ids]

    def cluster_side(signatures, requested_count, side_seed):
        requested_count = max(1, int(requested_count))
        requested_count = min(requested_count, signatures.shape[0])
        if requested_count == 1:
            return (np.zeros(signatures.shape[0], dtype=np.int64), 1)
        if grouping_mode == "random":
            generator = np.random.default_rng(side_seed)
            labels = np.arange(signatures.shape[0], dtype=np.int64)
            generator.shuffle(labels)
            return (labels % requested_count, requested_count)
        if grouping_mode != "structural":
            raise ValueError("entity grouping mode must be structural or random")
        model = BisectingKMeans(
            n_clusters=requested_count,
            init="k-means++",
            n_init=1,
            max_iter=100,
            random_state=side_seed,
            bisecting_strategy="largest_cluster",
        )
        model.fit(signatures)
        labels, _ = _refine_spherical_clusters(signatures, model.cluster_centers_)
        _, labels = np.unique(labels, return_inverse=True)
        return (labels.astype(np.int64), int(labels.max()) + 1)

    if source_group_count is None:
        source_group_count = math.ceil(math.sqrt(source_signatures.shape[1]))
    if target_group_count is None:
        target_group_count = math.ceil(math.sqrt(target_signatures.shape[1]))
    source_labels, source_group_count = cluster_side(
        source_side_signatures, source_group_count, seed
    )
    target_labels, target_group_count = cluster_side(
        target_side_signatures, target_group_count, seed + 1
    )
    source_entity_local_index = np.full(entity_num, -1, dtype=np.int64)
    target_entity_local_index = np.full(entity_num, -1, dtype=np.int64)
    source_entity_local_index[source_entity_ids] = np.arange(
        source_entity_ids.size, dtype=np.int64
    )
    target_entity_local_index[target_entity_ids] = np.arange(
        target_entity_ids.size, dtype=np.int64
    )
    source_anchor_local = source_entity_local_index[source_anchor_ids]
    target_anchor_local = target_entity_local_index[target_anchor_ids]
    source_anchor_groups = source_labels[source_anchor_local]
    target_anchor_groups = target_labels[target_anchor_local]
    pair_keys = np.stack([source_anchor_groups, target_anchor_groups], axis=1)
    unique_pair_keys, pair_labels = np.unique(pair_keys, axis=0, return_inverse=True)
    pair_labels = pair_labels.astype(np.int64)
    cluster_count = int(pair_labels.max()) + 1
    pools = [np.flatnonzero(pair_labels == cluster) for cluster in range(cluster_count)]
    source_entity_group = np.full(entity_num, -1, dtype=np.int64)
    target_entity_group = np.full(entity_num, -1, dtype=np.int64)
    source_entity_group[source_entity_ids] = source_labels
    target_entity_group[target_entity_ids] = target_labels

    def build_group_relation_profile(signatures, entity_ids, labels, group_count):
        binary = signatures[entity_ids].copy().tocsr()
        binary.data.fill(1.0)
        membership = coo_matrix(
            (
                np.ones(labels.size, dtype=np.float32),
                (labels, np.arange(labels.size, dtype=np.int64)),
            ),
            shape=(group_count, labels.size),
            dtype=np.float32,
        ).tocsr()
        profile = normalize(membership @ binary, norm="l1", axis=1, copy=False).tocoo()
        indices = torch.as_tensor(
            np.stack([profile.row, profile.col]), dtype=torch.long, device=device
        )
        values = torch.as_tensor(profile.data, dtype=torch.float, device=device)
        return torch.sparse_coo_tensor(
            indices, values, profile.shape, device=device
        ).coalesce()

    source_group_relation_profile = build_group_relation_profile(
        source_signatures, source_entity_ids, source_labels, source_group_count
    )
    target_group_relation_profile = build_group_relation_profile(
        target_signatures, target_entity_ids, target_labels, target_group_count
    )
    pool_sizes = np.asarray([pool.size for pool in pools], dtype=np.int64)
    return AlignmentPairClusterIndex(
        source_entity_group=torch.as_tensor(
            source_entity_group, dtype=torch.long, device=device
        ),
        target_entity_group=torch.as_tensor(
            target_entity_group, dtype=torch.long, device=device
        ),
        source_group_count=source_group_count,
        target_group_count=target_group_count,
        source_group_relation_profile=source_group_relation_profile,
        target_group_relation_profile=target_group_relation_profile,
        pattern_source_group=torch.as_tensor(
            unique_pair_keys[:, 0], dtype=torch.long, device=device
        ),
        pattern_target_group=torch.as_tensor(
            unique_pair_keys[:, 1], dtype=torch.long, device=device
        ),
        pair_cluster=torch.as_tensor(pair_labels, dtype=torch.long, device=device),
        cluster_count=cluster_count,
        mean_pool_size=float(pool_sizes.mean()),
        min_pool_size=int(pool_sizes.min()),
        max_pool_size=int(pool_sizes.max()),
        build_seconds=time.time() - started,
    )
