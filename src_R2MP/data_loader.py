import os
import numpy as np
import torch
import pickle
from collections import defaultdict
from scipy.sparse import csr_matrix


class Reader:
    def __init__(self, data_dir, args=None):
        """
        Initialize the Entity Alignment Dataset Loader

        Args:
            data_dir: Path to the processed dataset directory
            args: Arguments containing additional configuration
        """
        self.args = args
        self.data_dir = data_dir
        self.name = os.path.basename(data_dir)
        print("=+=", self.name)
        self._load_id_mappings()
        self._load_kg_data()
        self._load_alignment_data()
        self._load_fold_data()

    def _load_id_mappings(self):
        """Load entity and relation ID mappings"""
        mapping_file = os.path.join(self.data_dir, "id_mappings.pkl")
        if os.path.exists(mapping_file):
            with open(mapping_file, "rb") as f:
                mappings = pickle.load(f)
                self.entity2id_1 = mappings["entity2id_1"]
                self.entity2id_2 = mappings["entity2id_2"]
                self.relation2id_1 = mappings["relation2id_1"]
                self.relation2id_2 = mappings["relation2id_2"]
                self.relation2id_common = mappings.get("relation2id_common", {})
        else:
            raise FileNotFoundError(f"ID mappings file not found: {mapping_file}")
        self.id2entity_1 = {v: k for k, v in self.entity2id_1.items()}
        self.id2entity_2 = {v: k for k, v in self.entity2id_2.items()}
        self.id2relation_1 = {v: k for k, v in self.relation2id_1.items()}
        self.id2relation_2 = {v: k for k, v in self.relation2id_2.items()}
        self.entity_num_1 = len(self.entity2id_1)
        self.entity_num_2 = len(self.entity2id_2)
        self.relation_num_1 = len(self.relation2id_1)
        self.relation_num_2 = len(self.relation2id_2)
        self.relation_list_1 = [k for k in self.id2relation_1.keys()]
        self.relation_list_2 = [k for k in self.id2relation_2.keys()]
        self.entity_list_1 = [k for k in self.id2entity_1.keys()]
        self.entity_list_2 = [k for k in self.id2entity_2.keys()]
        self.entity_list_1 = torch.tensor(self.entity_list_1, dtype=torch.long).to(
            self.args.device
        )
        self.entity_list_2 = torch.tensor(self.entity_list_2, dtype=torch.long).to(
            self.args.device
        )
        self.relation_list_1 = torch.tensor(self.relation_list_1, dtype=torch.long).to(
            self.args.device
        )
        self.relation_list_2 = torch.tensor(self.relation_list_2, dtype=torch.long).to(
            self.args.device
        )

    def _load_kg_data(self):
        """Load knowledge graph triples"""
        kg1_file = os.path.join(self.data_dir, "triples_id_1.npy")
        if os.path.exists(kg1_file):
            self.kg1_triples = np.load(kg1_file)
        else:
            self.kg1_triples = np.empty((0, 3), dtype=np.int32)
        kg2_file = os.path.join(self.data_dir, "triples_id_2.npy")
        if os.path.exists(kg2_file):
            self.kg2_triples = np.load(kg2_file)
        else:
            self.kg2_triples = np.empty((0, 3), dtype=np.int32)

    def _load_alignment_data(self):
        """Load entity alignment pairs"""
        alignment_file = os.path.join(self.data_dir, "alignment_pairs.npy")
        if os.path.exists(alignment_file):
            self.alignment_pairs = np.load(alignment_file)
        else:
            self.alignment_pairs = np.empty((0, 2), dtype=np.int32)

    def _load_fold_data(self):
        """Load fold data for train/valid/test splits"""
        self.fold_data = {}
        fold_dir = os.path.join(self.data_dir, "5fold")
        if os.path.exists(fold_dir):
            for fold_id in range(1, 6):
                fold_path = os.path.join(fold_dir, str(fold_id))
                if os.path.exists(fold_path):
                    self.fold_data[fold_id] = {}
                    train_file = os.path.join(fold_path, "train_links.npy")
                    if os.path.exists(train_file):
                        self.fold_data[fold_id]["train"] = np.load(train_file)
                    valid_file = os.path.join(fold_path, "valid_links.npy")
                    if os.path.exists(valid_file):
                        self.fold_data[fold_id]["valid"] = np.load(valid_file)
                    test_file = os.path.join(fold_path, "test_links.npy")
                    if os.path.exists(test_file):
                        self.fold_data[fold_id]["test"] = np.load(test_file)
                    train_links = self.fold_data[fold_id].get("train", None)
                    valid_links = self.fold_data[fold_id].get("valid", None)
                    test_links = self.fold_data[fold_id].get("test", None)
                    if (
                        train_links is not None
                        and valid_links is not None
                        and (test_links is not None)
                    ):
                        visible_ratio = float(
                            getattr(self.args, "train_anchor_visible_ratio", "1.0")
                        )
                        if not 0.0 < visible_ratio <= 1.0:
                            raise ValueError(
                                "train_anchor_visible_ratio must be in (0, 1]"
                            )
                        if visible_ratio < 1.0:
                            original_train_links = train_links.copy()
                            target_num = int(
                                np.floor(len(original_train_links) * visible_ratio)
                            )
                            if target_num < 1:
                                raise ValueError(
                                    "anchor ratio leaves no visible training anchors"
                                )
                            rng = np.random.RandomState(
                                int(getattr(self.args, "seed", 0)) + fold_id
                            )
                            indices = rng.permutation(len(original_train_links))[
                                :target_num
                            ]
                            self.fold_data[fold_id]["train"] = original_train_links[
                                indices
                            ]
                            print(
                                f"[AnchorVisibility fold={fold_id}] original_train={len(original_train_links)} visible_train={target_num} ratio={visible_ratio:.2f} source=train_only"
                            )
                            continue

    def get_kg_data(self, kg_id):
        """
        Get knowledge graph data

        Args:
            kg_id: Knowledge graph ID (1 or 2)

        Returns:
            numpy array of triples
        """
        if kg_id == 1:
            return self.kg1_triples
        elif kg_id == 2:
            return self.kg2_triples
        else:
            raise ValueError("kg_id must be 1 or 2")

    def get_alignment_data(self):
        """
        Get entity alignment pairs

        Returns:
            numpy array of alignment pairs [entity1_id, entity2_id]
        """
        return self.alignment_pairs

    def get_fold_data(self, fold_id, split):
        """
        Get train/valid/test data for a specific fold

        Args:
            fold_id: Fold ID (1-5)
            split: Data split ('train', 'valid', or 'test')

        Returns:
            numpy array of entity pairs
        """
        if fold_id in self.fold_data and split in self.fold_data[fold_id]:
            return self.fold_data[fold_id][split]
        else:
            return np.empty((0, 2), dtype=np.int32)


class EAKG:
    def __init__(self, data_loader, kg_id):
        """
        Knowledge Graph representation for Entity Alignment

        Args:
            data_loader: EADatasetLoader instance
            kg_id: Knowledge graph ID (1 or 2)
        """
        self.data_loader = data_loader
        self.kg_id = kg_id
        self.triples = data_loader.get_kg_data(kg_id)
        if kg_id == 1:
            self.entity2id = data_loader.entity2id_1
            self.relation2id = data_loader.relation2id_1
            self.id2entity = data_loader.id2entity_1
            self.id2relation = data_loader.id2relation_1
            self.entity_num = data_loader.entity_num_1
            self.original_relation_num = data_loader.relation_num_1
            self.relation_num = None
            self.relation_list = data_loader.relation_list_1
            self.entity_list = data_loader.entity_list_1
            self.name = data_loader.name.split("_")[0]
        else:
            self.entity2id = data_loader.entity2id_2
            self.relation2id = data_loader.relation2id_2
            self.id2entity = data_loader.id2entity_2
            self.id2relation = data_loader.id2relation_2
            self.entity_num = data_loader.entity_num_2
            self.original_relation_num = data_loader.relation_num_2
            self.relation_num = None
            self.relation_list = data_loader.relation_list_2
            self.entity_list = data_loader.entity_list_2
            self.name = data_loader.name.rsplit("_", 1)[-1]
        self._build_adjacency_info()

    def _add_inverse_triples(self, global_relation_offset):
        """Add inverse triples to the knowledge graph"""
        inverse_triples = []
        for h, r, t in self.triples:
            inverse_triples.append((t, r + global_relation_offset, h))
        self.triples = np.vstack([self.triples, inverse_triples])

    def _build_adjacency_info(self):
        """Build adjacency information for efficient graph operations"""
        self.hr2t = defaultdict(set)
        self.tr2h = defaultdict(set)
        for h, r, t in self.triples:
            self.hr2t[h, r].add(t)
            self.tr2h[t, r].add(h)


class EADataLoader:
    def __init__(self, data_dir, fold_id=1, args=None):
        """
        Entity Alignment Data Loader

        Args:
            data_dir: Path to the processed dataset directory
            fold_id: Fold ID for train/valid/test splits (1-5)
            args: Arguments containing additional configuration
        """
        self.args = args
        self.reader = Reader(data_dir, args)
        self.fold_id = fold_id
        self.kg1 = EAKG(self.reader, 1)
        self.kg2 = EAKG(self.reader, 2)
        self._setup_global_relations()
        self._validate_kg_partitions()
        self.id2relation = {**self.kg1.id2relation, **self.kg2.id2relation}
        self.relation2inverse = {
            relation: relation + self.global_relation_offset
            for relation in self.id2relation.keys()
        }
        self.relation2inverse.update(
            {
                relation + self.global_relation_offset: relation
                for relation in self.id2relation.keys()
            }
        )
        self.kg1._add_inverse_triples(self.global_relation_offset)
        self.kg2._add_inverse_triples(self.global_relation_offset)
        self.kg1.relation_num = self.global_relation_count
        self.kg2.relation_num = self.global_relation_count
        self.train_links = self.reader.get_fold_data(fold_id, "train")
        self.valid_links = self.reader.get_fold_data(fold_id, "valid")
        self.test_links = self.reader.get_fold_data(fold_id, "test")
        self._validate_alignment_splits()
        self.entity_num = (
            max(max(self.kg1.id2entity.keys()), max(self.kg2.id2entity.keys())) + 1
        )
        self.relation_num = self.global_relation_count + 2
        self.alignment_pairs = self.reader.get_alignment_data()
        import time

        tic = time.time()
        self.init_ea_relation_graph_cache()
        self.args.logger.info("Generate relation graph time:" + str(time.time() - tic))
        self.build_loader_fact_matrices()
        self._build_role_index()
        self._build_alignment_mapping()
        self._build_global_mappings()
        print("entity_num:", self.entity_num)
        print("relation_num:", self.relation_num)
        self.name = (
            os.path.basename(os.path.dirname(os.path.normpath(data_dir)))
            + "_"
            + os.path.basename(os.path.normpath(data_dir))
        )
        print("+=+ -", self.name)

    def _setup_global_relations(self):
        """Setup global relation count and offset for inverse relations"""
        self.global_relation_count = (
            max(
                max(self.kg1.id2relation.keys()) if self.kg1.id2relation.keys() else -1,
                max(self.kg2.id2relation.keys()) if self.kg2.id2relation.keys() else -1,
            )
            + 1
        )
        self.global_relation_offset = self.global_relation_count
        self.global_relation_count *= 2

    def _validate_kg_partitions(self):
        """Fail early when canonical KG1/KG2 IDs or split direction are inconsistent."""
        kg1_entities = set(self.kg1.id2entity)
        kg2_entities = set(self.kg2.id2entity)
        overlap = kg1_entities.intersection(kg2_entities)
        if overlap:
            raise ValueError(
                f"KG1 and KG2 entity IDs must be disjoint; found {len(overlap)} overlaps"
            )
        kg1_triple_entities = set(map(int, self.kg1.triples[:, 0]))
        kg1_triple_entities.update(map(int, self.kg1.triples[:, 2]))
        kg2_triple_entities = set(map(int, self.kg2.triples[:, 0]))
        kg2_triple_entities.update(map(int, self.kg2.triples[:, 2]))
        if not kg1_triple_entities.issubset(kg1_entities):
            raise ValueError("KG1 triples contain an entity ID outside the KG1 mapping")
        if not kg2_triple_entities.issubset(kg2_entities):
            raise ValueError("KG2 triples contain an entity ID outside the KG2 mapping")
        kg1_relation_ids = set(self.kg1.relation2id.values())
        kg2_relation_ids = set(self.kg2.relation2id.values())
        common_relation_ids = {
            int(value) for value in self.reader.relation2id_common.values()
        }
        unexpected_relation_overlap = (
            kg1_relation_ids.intersection(kg2_relation_ids) - common_relation_ids
        )
        if unexpected_relation_overlap:
            raise ValueError(
                f"KG1/KG2 relation IDs overlap without being declared common: {sorted(unexpected_relation_overlap)[:10]}"
            )

    def _validate_alignment_splits(self):
        kg1_entities = set(self.kg1.id2entity)
        kg2_entities = set(self.kg2.id2entity)
        for split_name, links in (
            ("train", self.train_links),
            ("valid", self.valid_links),
            ("test", self.test_links),
        ):
            if links.size == 0:
                continue
            source_ids = set(map(int, links[:, 0]))
            target_ids = set(map(int, links[:, 1]))
            if not source_ids.issubset(kg1_entities):
                raise ValueError(f"{split_name} links column 0 is not canonical KG1")
            if not target_ids.issubset(kg2_entities):
                raise ValueError(f"{split_name} links column 1 is not canonical KG2")

    def _build_alignment_mapping(self):
        """Build mappings for efficient entity alignment lookup"""
        self.kg1_to_kg2 = {}
        self.kg2_to_kg1 = {}
        for kg1_entity, kg2_entity in self.train_links:
            self.kg1_to_kg2[kg1_entity] = kg2_entity
            self.kg2_to_kg1[kg2_entity] = kg1_entity
        self.kg1_to_kg2_test = {}
        self.kg2_to_kg1_test = {}
        test_anchor_source = getattr(
            self.args, "test_anchor_source", "train_plus_valid"
        ).lower()
        if test_anchor_source == "train_only":
            test_alignment_links = self.train_links
        else:
            test_alignment_links = np.concatenate((self.train_links, self.valid_links))
        for kg1_entity, kg2_entity in test_alignment_links:
            self.kg1_to_kg2_test[kg1_entity] = kg2_entity
            self.kg2_to_kg1_test[kg2_entity] = kg1_entity
        self.kg_to_kg = dict()
        self.kg_to_kg.update(self.kg1_to_kg2)
        self.kg_to_kg.update(self.kg2_to_kg1)
        self.kg_to_kg_test = dict()
        self.kg_to_kg_test.update(self.kg1_to_kg2_test)
        self.kg_to_kg_test.update(self.kg2_to_kg1_test)

    def _build_role_index(self):
        """Build all-entity roles and training-anchor role correspondences."""
        if self.train_links.ndim != 2 or self.train_links.shape[1] != 2:
            raise ValueError("train_links must contain canonical (KG1, KG2) pairs")
        device = self.args.device
        self.training_anchor_kg1 = torch.as_tensor(
            self.train_links[:, 0].copy(), dtype=torch.long, device=device
        )
        self.training_anchor_kg2 = torch.as_tensor(
            self.train_links[:, 1].copy(), dtype=torch.long, device=device
        )
        from role_partition import (
            build_alignment_pair_cluster_index,
            build_relation_signature_matrix,
        )

        seed = int(getattr(self.args, "seed", 0))
        group_scale = float(getattr(self.args, "entity_group_relation_scale", 1.0))
        if group_scale < 0:
            raise ValueError("entity_group_relation_scale must be non-negative")
        source_relation_count = max(1, np.unique(self.reader.kg1_triples[:, 1]).size)
        target_relation_count = max(1, np.unique(self.reader.kg2_triples[:, 1]).size)
        source_group_count = max(
            1, int(np.ceil(group_scale * np.sqrt(2.0 * source_relation_count)))
        )
        target_group_count = max(
            1, int(np.ceil(group_scale * np.sqrt(2.0 * target_relation_count)))
        )
        grouping_mode = getattr(self.args, "entity_group_mode", "structural").lower()
        kg1_signatures = build_relation_signature_matrix(
            self.reader.kg1_triples, self.entity_num, self.global_relation_offset
        )
        kg2_signatures = build_relation_signature_matrix(
            self.reader.kg2_triples, self.entity_num, self.global_relation_offset
        )
        self.role_index = build_alignment_pair_cluster_index(
            kg1_signatures,
            kg2_signatures,
            sorted(self.kg1.id2entity),
            sorted(self.kg2.id2entity),
            self.train_links[:, 0],
            self.train_links[:, 1],
            self.entity_num,
            seed + 17,
            device,
            source_group_count,
            target_group_count,
            grouping_mode,
        )
        index = self.role_index
        self.args.logger.info(
            "Alignment-pair clusters %s: %d clusters, pool %.1f [%d,%d], entity groups (%d,%d), build %.3fs, all entities clustered (%s); patterns use train pairs only",
            self.reader.name,
            index.cluster_count,
            index.mean_pool_size,
            index.min_pool_size,
            index.max_pool_size,
            index.source_group_count,
            index.target_group_count,
            index.build_seconds,
            grouping_mode,
        )
        self._validate_sameas_train_only()

    def _validate_sameas_train_only(self):
        """Fail closed if a non-training alignment could enter sameAs edges."""
        train_pairs = {tuple(map(int, pair)) for pair in self.train_links}
        held_out_pairs = {
            tuple(map(int, pair))
            for links in (self.valid_links, self.test_links)
            for pair in links
        }
        overlap = train_pairs.intersection(held_out_pairs)
        if overlap:
            raise ValueError("alignment splits overlap; refusing to build sameAs edges")
        pair_cluster = self.role_index.pair_cluster
        if pair_cluster.numel() != len(self.train_links):
            raise ValueError("pair cluster labels are not train-link aligned")
        if pair_cluster.min().item() < 0:
            raise ValueError("pair cluster labels must be non-negative")

    def get_cluster_sameas_triples(self, mode):
        """Return train-only cross-KG triples with dynamic relation slots."""
        index = self.role_index
        cluster = index.pair_cluster
        relation_base = self.relation_num
        forward_relation = relation_base + cluster
        reverse_relation = forward_relation
        forward = torch.stack(
            [self.training_anchor_kg1, forward_relation, self.training_anchor_kg2],
            dim=1,
        )
        reverse = torch.stack(
            [self.training_anchor_kg2, reverse_relation, self.training_anchor_kg1],
            dim=1,
        )
        return torch.cat([forward, reverse], dim=0)

    def _build_global_mappings(self):
        """
        Build global entity and relation mappings combining both KGs.
        For id2relation, when there are duplicate IDs, the value is a list.
        """
        self.entity2id = dict()
        self.entity2id.update(self.kg1.entity2id)
        self.entity2id.update(self.kg2.entity2id)
        self.id2entity = dict()
        for entity, id_ in self.entity2id.items():
            self.id2entity[id_] = entity
        self.relation2id = dict()
        self.relation2id.update(self.kg1.relation2id)
        self.relation2id.update(self.kg2.relation2id)
        self.id2relation = dict()
        for relation, id_ in self.relation2id.items():
            if id_ in self.id2relation:
                if not isinstance(self.id2relation[id_], list):
                    self.id2relation[id_] = [self.id2relation[id_]]
                self.id2relation[id_].append(relation)
            else:
                self.id2relation[id_] = relation

    def build_loader_fact_matrices(self):
        """Build triples and the sparse subject index used for neighbor lookup."""
        triples = np.concatenate((self.kg1.triples, self.kg2.triples))
        graph = torch.LongTensor(triples).to(self.args.device)
        self.graph = graph
        fact_num = graph.size(0)
        entity_num = self.entity_num
        indices_sub = torch.cat(
            [
                torch.arange(fact_num, device=self.args.device).long().unsqueeze(1),
                graph[:, 0].unsqueeze(1),
            ],
            dim=1,
        ).t()
        values = torch.ones(fact_num, device=self.args.device)
        size = torch.Size([fact_num, entity_num])
        self.M_sub = torch.sparse_coo_tensor(indices_sub, values, size).to(
            self.args.device
        )

    def merge_kgs_and_build_relation_graph(
        self, kg1_triples, kg2_triples, align_pairs, device="cpu"
    ):
        """Merge aligned entities for relation-graph construction. Returns a dictionary with num_relations, edge_index [edges, 2], and edge_type [edges]. Types 0..4 denote HH, HT, TH, TT, and inverse relations."""
        kg1 = torch.as_tensor(kg1_triples, dtype=torch.long, device=device).clone()
        kg2 = torch.as_tensor(kg2_triples, dtype=torch.long, device=device).clone()
        align = torch.as_tensor(align_pairs, dtype=torch.long, device=device)
        max_ent_kg1 = torch.max(torch.stack([kg1[:, 0].max(), kg1[:, 2].max()]))
        max_ent_kg2 = torch.max(torch.stack([kg2[:, 0].max(), kg2[:, 2].max()]))
        assert torch.all(kg2[:, 0] > max_ent_kg1)
        ent_offset = max_ent_kg1 + 1
        mapping_size = max(
            int(max_ent_kg2) + 1, int(align[:, 1].max()) + 1 if align.numel() else 0
        )
        mapping_kg2 = (
            torch.arange(mapping_size, dtype=torch.long, device=device) + ent_offset
        )
        if align.numel() > 0:
            e1 = align[:, 0]
            e2 = align[:, 1]
            mapping_kg2[e2] = e1
        kg2_h_orig = kg2[:, 0].clone()
        kg2_t_orig = kg2[:, 2].clone()
        kg2[:, 0] = mapping_kg2[kg2_h_orig]
        kg2[:, 2] = mapping_kg2[kg2_t_orig]
        merged_triples = torch.cat([kg1, kg2], dim=0)
        triples_np = merged_triples.cpu().numpy()
        h = triples_np[:, 0]
        r = triples_np[:, 1]
        t = triples_np[:, 2]
        num_ents = int(max(h.max(), t.max()) + 1)
        num_rels = int(r.max() + 1)
        # Counts can exceed 255 on high-degree graphs; int8 silently loses edges.
        data = np.ones_like(r, dtype=np.int64)
        H = csr_matrix((data, (h, r)), shape=(num_ents, num_rels))
        T = csr_matrix((data, (t, r)), shape=(num_ents, num_rels))
        HH = H.T @ H
        TT = T.T @ T
        HT = H.T @ T
        TH = T.T @ H
        HH.setdiag(0)
        TT.setdiag(0)
        HH.eliminate_zeros()
        TT.eliminate_zeros()
        edges_list = []
        types_list = []

        def extract_edges(mat, etype):
            if mat.nnz == 0:
                return
            row, col = mat.nonzero()
            edges_list.append(np.stack([row, col], axis=1))
            types_list.append(np.full(row.shape[0], etype, dtype=np.int64))

        extract_edges(HH, 0)
        extract_edges(HT, 1)
        extract_edges(TH, 2)
        extract_edges(TT, 3)
        for r1, r2 in self.relation2inverse.items():
            edges_list.append([[r1, r2]])
            types_list.append([4])
        if not edges_list:
            rel_edge_index = torch.empty((0, 2), dtype=torch.long, device=device)
            rel_edge_type = torch.empty((0,), dtype=torch.long, device=device)
        else:
            edges = np.concatenate(edges_list, axis=0)
            edge_types = np.concatenate(types_list, axis=0)
            edge_view = np.concatenate([edges, edge_types[:, None]], axis=1)
            edge_unique = np.unique(edge_view, axis=0)
            edges_unique = edge_unique[:, :2]
            types_unique = edge_unique[:, 2]
            rel_edge_index = torch.as_tensor(
                edges_unique, dtype=torch.long, device=device
            )
            rel_edge_type = torch.as_tensor(
                types_unique, dtype=torch.long, device=device
            )
        relation_graph = {
            "num_relations": num_rels,
            "edge_index": rel_edge_index,
            "edge_type": rel_edge_type,
        }
        return relation_graph

    def init_ea_relation_graph_cache(self):
        """Cache the training-anchor graph for both training and validation. The separate test graph also includes validation anchors unless train_only is selected."""
        self.ea_relation_graph_train = self.merge_kgs_and_build_relation_graph(
            self.kg1.triples, self.kg2.triples, self.train_links, self.args.device
        )
        test_anchor_source = getattr(
            self.args, "test_anchor_source", "train_plus_valid"
        ).lower()
        if (
            test_anchor_source != "train_only"
            and hasattr(self, "valid_links")
            and (self.valid_links is not None)
        ):
            all_align = np.concatenate([self.train_links, self.valid_links], axis=0)
        else:
            all_align = self.train_links
        self.ea_relation_graph_valid = self.merge_kgs_and_build_relation_graph(
            self.kg1.triples, self.kg2.triples, all_align, self.args.device
        )

    def get_ea_relation_graph(self, use_train_only: bool = False):
        """Return the cached training-anchor graph when use_train_only is true; otherwise return the test graph selected by the anchor protocol."""
        if use_train_only:
            return self.ea_relation_graph_train
        else:
            return self.ea_relation_graph_valid

    def get_relation_index(self, graph_type="kg1", mode="train"):
        """Return relation edges and types for the requested split. Training and validation always use training anchors; test follows test_anchor_source. graph_type is retained for caller compatibility."""
        test_anchor_source = getattr(
            self.args, "test_anchor_source", "train_plus_valid"
        ).lower()
        if mode in ("train", "valid") or test_anchor_source == "train_only":
            return (
                self.ea_relation_graph_train["edge_index"],
                self.ea_relation_graph_train["edge_type"],
            )
        else:
            return (
                self.ea_relation_graph_valid["edge_index"],
                self.ea_relation_graph_valid["edge_type"],
            )

    def get_aligned_neighbors_in_kg(
        self, subs, nodes, hop_count=3, include_valid_anchors=False
    ):
        """Expand nodes [batch, entity] by hop_count hops and collect reachable aligned anchors. Returns query-side and counterpart-side [batch, entity] lists; each query itself is excluded from anchor lookup."""
        nodes_source = [[i, subs[i]] for i in range(len(subs))]
        test_anchor_source = getattr(
            self.args, "test_anchor_source", "train_plus_valid"
        ).lower()
        use_test_mapping = include_valid_anchors and test_anchor_source != "train_only"
        anchor_mapping = self.kg_to_kg_test if use_test_mapping else self.kg_to_kg
        nodes_target = []
        for hop in range(hop_count):
            nodes, sampled_edges, old_nodes_new_idx = self.get_neighbors(nodes)
        for nd in nodes.detach().cpu().numpy():
            if nd[1] not in anchor_mapping:
                continue
            if subs[nd[0]] == nd[1]:
                continue
            nodes_target.append([nd[0], anchor_mapping[nd[1]]])
            nodes_source.append([nd[0], nd[1]])
        return (nodes_source, nodes_target)

    def get_neighbors(
        self,
        nodes,
        subs=None,
        rels=None,
        objs=None,
        mask_relations=None,
        training=False,
        kg_name="kg1",
    ):
        """Expand [batch, entity] nodes through factual triples and self loops. Returns tail nodes, six-column batched edges, and the old-to-new node index. Optional query arguments are retained for caller compatibility."""
        if type(nodes) == np.ndarray:
            indices_ = torch.cat(
                [
                    torch.from_numpy(nodes[:, 1])
                    .to(self.args.device)
                    .long()
                    .unsqueeze(1),
                    torch.from_numpy(nodes[:, 0])
                    .to(self.args.device)
                    .long()
                    .unsqueeze(1),
                ],
                dim=1,
            ).t()
        elif type(nodes) == torch.Tensor:
            indices_ = torch.cat(
                [nodes[:, 1].unsqueeze(1), nodes[:, 0].unsqueeze(1)], dim=1
            ).t()
        node_1hot = torch.sparse_coo_tensor(
            indices_,
            torch.ones(len(nodes)).to(self.args.device),
            torch.Size([self.entity_num, nodes.shape[0]]),
        )
        edge_1hot = torch.sparse.mm(self.M_sub, node_1hot)
        edges = edge_1hot.indices()
        selected_edges = torch.index_select(self.graph, 0, edges[0])
        sampled_edges = torch.cat([edges[1].unsqueeze(1), selected_edges], dim=1).long()
        if training:
            mask = sampled_edges[:, 2] == self.relation_num - 1
            sampled_edges = sampled_edges[~mask]
        if type(nodes) == np.ndarray:
            nodes_torch = torch.from_numpy(nodes).to(self.args.device).long()
        else:
            nodes_torch = nodes.to(self.args.device).long()
        self_loop_edges = torch.cat(
            [
                nodes_torch[:, 0].unsqueeze(1),
                nodes_torch[:, 1].unsqueeze(1),
                (self.relation_num - 1)
                * torch.ones((len(nodes), 1)).to(self.args.device).long(),
                nodes_torch[:, 1].unsqueeze(1),
            ],
            1,
        )
        sampled_edges = torch.cat([sampled_edges, self_loop_edges], 0)
        head_nodes, head_index = torch.unique(
            sampled_edges[:, [0, 1]], dim=0, sorted=False, return_inverse=True
        )
        tail_nodes, tail_index = torch.unique(
            sampled_edges[:, [0, 3]], dim=0, sorted=False, return_inverse=True
        )
        sampled_edges = torch.cat(
            [sampled_edges, head_index.unsqueeze(1), tail_index.unsqueeze(1)], 1
        )
        mask = sampled_edges[:, 2] == self.relation_num - 1
        _, old_idx = head_index[mask].sort()
        old_nodes_new_idx = tail_index[mask][old_idx]
        return (tail_nodes, sampled_edges, old_nodes_new_idx)
