import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add
import numpy as np


def _deterministic_index_layout(index):
    """Precompute a stable segmented-reduction layout for an index tensor."""
    order = torch.argsort(index, stable=True)
    sorted_index = index.index_select(0, order)
    segment_end = torch.ones(
        sorted_index.numel(), dtype=torch.bool, device=index.device
    )
    if sorted_index.numel() > 1:
        segment_end[:-1] = sorted_index[:-1].ne(sorted_index[1:])
    end_positions = segment_end.nonzero(as_tuple=False).flatten()
    start_positions = torch.cat([end_positions.new_zeros(1), end_positions[:-1] + 1])
    lengths = end_positions - start_positions + 1
    unique_index = sorted_index.index_select(0, end_positions)
    return (order, lengths, unique_index)


def _deterministic_index_sum(values, index, dim_size, layout=None):
    """Sum rows by index with a fixed CUDA reduction order."""
    if values.dim() != 2 or index.dim() != 1:
        raise ValueError("deterministic index sum expects [N,D] and [N]")
    if values.size(0) != index.numel():
        raise ValueError("values and index must contain the same row count")
    output = values.new_zeros((dim_size, values.size(1)))
    if index.numel() == 0:
        return output
    if not torch.are_deterministic_algorithms_enabled():
        return scatter_add(values, index=index, dim=0, dim_size=dim_size)
    if layout is None:
        layout = _deterministic_index_layout(index)
    order, lengths, unique_index = layout
    sorted_values = values.index_select(0, order)
    sums = torch.segment_reduce(sorted_values, reduce="sum", lengths=lengths)
    return output.index_copy(0, unique_index, sums)


class GNNLayer(torch.nn.Module):
    def __init__(self, args, in_dim, out_dim, attn_dim, act=lambda x: x):
        super(GNNLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act
        self.args = args
        self.Ws_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.Wr_attn = nn.Linear(in_dim, attn_dim, bias=False)
        self.w_alpha = nn.Linear(2 * attn_dim, 1)
        self.W_h = nn.Linear(in_dim, out_dim, bias=False)
        if act is not None:
            self.activation = act
        else:
            self.activation = lambda x: x

    def forward(
        self,
        q_sub,
        hidden,
        edges,
        n_node,
        rel_embeddings,
        qr_embeddings,
        loader,
        kg_name="kg1",
        aggregation_layout=None,
    ):
        """Aggregate entity messages. Edges have columns [batch, head, relation, tail, flat_head, flat_tail]; relation states have shape [batch, relations, dim]. The query and loader arguments are retained for caller compatibility."""
        relation_count = rel_embeddings.size(1)
        rel_embeddings = rel_embeddings.view(-1, self.in_dim)
        hidden_proj = self.Ws_attn(hidden)
        rel_proj_wr = self.Wr_attn(rel_embeddings)
        batch_idx = edges[:, 0]
        sub = edges[:, 4]
        rel = edges[:, 2]
        obj = edges[:, 5]
        max_rel_id = relation_count
        rel_offset = rel + batch_idx * max_rel_id
        hs = hidden.index_select(0, sub)
        hr = rel_embeddings.index_select(0, rel_offset)
        hs_attn = hidden_proj.index_select(0, sub)
        hr_attn = rel_proj_wr.index_select(0, rel_offset)
        alpha_input = torch.cat([hr_attn, hs_attn], dim=-1)
        alpha = self.w_alpha(F.leaky_relu(alpha_input))
        alpha = torch.sigmoid(alpha)
        message = hs + hr
        hidden_agg = _deterministic_index_sum(
            alpha * message, obj, n_node, aggregation_layout
        )
        hidden = self.W_h(hidden_agg)
        hidden = self.activation(hidden)
        return hidden


class RelationGNNLayer(torch.nn.Module):
    def __init__(self, args, in_dim, out_dim, attn_dim, act=lambda x: x):
        super(RelationGNNLayer, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.attn_dim = attn_dim
        self.act = act
        self.args = args
        self.W_r = nn.Linear(in_dim, out_dim, bias=False)
        self.W_msg = nn.Linear(in_dim, out_dim, bias=False)
        self.W_alpha = nn.Linear(in_dim * 2, 1, bias=False)
        self.prototype_embeddings = nn.Embedding(5, in_dim)
        if act is not None:
            self.activation = act
        else:
            self.activation = lambda x: x

    def forward(
        self, n, rel_embeddings, edge_index, edge_type, aggregation_layout=None
    ):
        """Update relation states [batch, relations, dim] using edges [batch, edges, 2] and edge types [batch, edges] (HH, HT, TH, TT, inverse)."""
        if isinstance(edge_index, np.ndarray):
            edge_index = torch.from_numpy(edge_index)
        if isinstance(edge_type, np.ndarray):
            edge_type = torch.from_numpy(edge_type)
        edge_index = edge_index.to(rel_embeddings.device).long()
        edge_type = edge_type.to(rel_embeddings.device).long()
        num_relations = rel_embeddings.size(1)
        B, N, D = rel_embeddings.shape
        sub_idx = edge_index[:, :, 0]
        obj_idx = edge_index[:, :, 1]
        sub_embeddings = torch.gather(
            rel_embeddings, dim=1, index=sub_idx.unsqueeze(-1).expand(-1, -1, D)
        )
        obj_embeddings = torch.gather(
            rel_embeddings, dim=1, index=obj_idx.unsqueeze(-1).expand(-1, -1, D)
        )
        proto_emb = self.prototype_embeddings(edge_type)
        sub_embeddings = sub_embeddings + proto_emb
        alpha_input = torch.cat([sub_embeddings, obj_embeddings], dim=-1)
        alpha = torch.sigmoid(self.W_alpha(alpha_input))
        messages = self.W_msg(sub_embeddings)
        weighted_messages = alpha * messages
        weighted_messages = weighted_messages.view(-1, self.out_dim)
        obj_idx = (
            torch.arange(obj_idx.size(0), device=obj_idx.device).unsqueeze(-1)
            * num_relations
            + obj_idx
        )
        obj_idx = obj_idx.view(-1)
        aggregated = _deterministic_index_sum(
            weighted_messages, obj_idx, n * num_relations, aggregation_layout
        )
        aggregated = aggregated.view(n, num_relations, self.out_dim)
        updated_rel_emb = self.W_r(rel_embeddings) + aggregated
        updated_rel_emb = self.activation(updated_rel_emb)
        updated_rel_emb = updated_rel_emb.view(n, num_relations, self.out_dim)
        return updated_rel_emb


class EntityEncoder(torch.nn.Module):
    def __init__(self, params):
        self.args = params
        super(EntityEncoder, self).__init__()
        self.n_layer = params.n_layer
        self.hidden_dim = params.hidden_dim
        self.attn_dim = params.attn_dim
        acts = {"relu": nn.ReLU(), "tanh": torch.tanh, "idd": lambda x: x}
        act = acts[params.act]
        self.case_cluster_sameas = getattr(
            params, "case_cluster_sameas", "none"
        ).lower()
        if self.case_cluster_sameas not in ("none", "shared"):
            raise ValueError("case_cluster_sameas must be none or shared")
        self.group_anchor_init = (
            str(getattr(params, "group_anchor_init", "False")).lower() == "true"
        )
        self.relation_gnn_layers = nn.ModuleList(
            [
                RelationGNNLayer(
                    self.args, self.hidden_dim, self.hidden_dim, self.attn_dim, act=act
                )
                for _ in range(self.args.n_relation_encoder_layer)
            ]
        )
        self.entity_gnn_layers = nn.ModuleList(
            [
                GNNLayer(
                    self.args, self.hidden_dim, self.hidden_dim, self.attn_dim, act=act
                )
                for _ in range(self.n_layer)
            ]
        )
        self.layer_norms_rel = nn.ModuleList(
            [
                nn.LayerNorm(self.hidden_dim)
                for _ in range(self.args.n_relation_encoder_layer)
            ]
        )
        self.layer_norms_ent = nn.ModuleList(
            [nn.LayerNorm(self.hidden_dim) for _ in range(self.n_layer)]
        )
        self.dropout = nn.Dropout(params.dropout)
        self.W_final = nn.Linear(self.hidden_dim * 2, 1, bias=False)
        self.loop_and_align_embeddings = nn.Embedding(2, self.hidden_dim)
        self.role_source_projection = nn.Linear(
            self.hidden_dim, self.hidden_dim, bias=False
        )
        self.role_target_projection = nn.Linear(
            self.hidden_dim, self.hidden_dim, bias=False
        )
        self.role_source_norm = nn.LayerNorm(self.hidden_dim)
        self.role_target_norm = nn.LayerNorm(self.hidden_dim)
        self.structural_channel_mlp = nn.Sequential(
            nn.Linear(3 * self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim, bias=False),
        )
        self.structural_channel_norm = nn.LayerNorm(self.hidden_dim)

    @staticmethod
    def _instantiate_group_profiles(relation_embeddings, profile):
        """Map a query-independent sparse role profile into hidden space."""
        batch_size, _, dim = relation_embeddings.shape
        factual_count = profile.size(1)
        factual = relation_embeddings[:, :factual_count, :]
        flattened = factual.permute(1, 0, 2).reshape(factual_count, batch_size * dim)
        if torch.are_deterministic_algorithms_enabled():
            states = torch.matmul(profile.to_dense(), flattened)
        else:
            states = torch.sparse.mm(profile, flattened)
        return states.view(-1, batch_size, dim).permute(1, 0, 2)

    def _encode_structural_groups(self, relation_embeddings, loader):
        """Instantiate all-entity role profiles and compose cross-KG channels."""
        index = loader.role_index
        source_groups = self.role_source_norm(
            self.role_source_projection(
                self._instantiate_group_profiles(
                    relation_embeddings, index.source_group_relation_profile
                )
            )
        )
        target_groups = self.role_target_norm(
            self.role_target_projection(
                self._instantiate_group_profiles(
                    relation_embeddings, index.target_group_relation_profile
                )
            )
        )
        source_patterns = source_groups.index_select(1, index.pattern_source_group)
        target_patterns = target_groups.index_select(1, index.pattern_target_group)
        channel_input = torch.cat(
            [
                source_patterns + target_patterns,
                torch.abs(source_patterns - target_patterns),
                source_patterns * target_patterns,
            ],
            dim=-1,
        )
        channels = self.structural_channel_norm(
            self.structural_channel_mlp(channel_input)
        )
        if self.case_cluster_sameas == "shared":
            relation_states = channels
        else:
            relation_states = None
        return {
            "source_groups": source_groups,
            "target_groups": target_groups,
            "edge_relations": relation_states,
        }

    def _initialize_group_anchors(
        self,
        hidden,
        query_side_nodes,
        other_side_nodes,
        query_count,
        group_states,
        loader,
        query_kg,
    ):
        """Initialize k-hop anchors with local and group-level role states."""
        if not self.group_anchor_init:
            return hidden
        if query_kg == "kg1":
            sides = (
                (
                    query_side_nodes,
                    query_count,
                    loader.role_index.source_entity_group,
                    group_states["source_groups"],
                ),
                (
                    other_side_nodes,
                    0,
                    loader.role_index.target_entity_group,
                    group_states["target_groups"],
                ),
            )
        else:
            sides = (
                (
                    query_side_nodes,
                    query_count,
                    loader.role_index.target_entity_group,
                    group_states["target_groups"],
                ),
                (
                    other_side_nodes,
                    0,
                    loader.role_index.source_entity_group,
                    group_states["source_groups"],
                ),
            )
        offset = 0
        for nodes, skip, entity_groups, shared_states in sides:
            current_offset = offset
            offset += nodes.size(0)
            if nodes.numel() == 0 or nodes.size(0) <= skip:
                continue
            positions = (
                torch.arange(nodes.size(0), device=nodes.device) + current_offset
            )[skip:]
            selected_nodes = nodes[skip:]
            groups = entity_groups.index_select(0, selected_nodes[:, 1])
            active = groups.ge(0)
            if not active.any():
                continue
            positions = positions[active]
            selected_nodes = selected_nodes[active]
            groups = groups[active]
            batches = selected_nodes[:, 0]
            states = shared_states[batches, groups]
            hidden = hidden.index_copy(0, positions, states)
        return hidden

    @staticmethod
    def _build_batched_entity_edges(triples, batch_size, entity_num):
        """Build the full-graph batch layout consumed by the EAFM entity GNN."""
        device = triples.device
        triple_count = triples.size(0)
        batch_ids = (
            torch.arange(batch_size, device=device)
            .view(-1, 1)
            .expand(-1, triple_count)
            .reshape(-1, 1)
        )
        triple_edges = triples.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 3)
        offset = (
            torch.arange(batch_size, device=device).view(-1, 1).expand(-1, triple_count)
            * entity_num
        )
        return torch.cat(
            [
                batch_ids,
                triple_edges,
                triple_edges[:, 0:1] + offset.reshape(-1, 1),
                triple_edges[:, 2:3] + offset.reshape(-1, 1),
            ],
            dim=-1,
        )

    @staticmethod
    def _drop_query_sameas_edges(edges, query_sources, query_targets):
        """Remove each training query's direct sameAs edge in both directions."""
        edge_batch = edges[:, 0]
        sources = query_sources.index_select(0, edge_batch)
        targets = query_targets.index_select(0, edge_batch)
        heads = edges[:, 1]
        tails = edges[:, 3]
        is_forward = heads.eq(sources) & tails.eq(targets)
        is_reverse = heads.eq(targets) & tails.eq(sources)
        return edges[~(is_forward | is_reverse)]

    def _run_entity_gnn(
        self,
        query_entities,
        hidden,
        edges,
        batch_size,
        relation_embeddings,
        loader,
        kg_name,
    ):
        """Propagate entity states through the shared message-passing layers."""
        aggregation_layout = _deterministic_index_layout(edges[:, 5])
        for layer, norm in zip(self.entity_gnn_layers, self.layer_norms_ent):
            residual = hidden
            hidden = layer(
                query_entities,
                hidden,
                edges,
                batch_size * loader.entity_num,
                relation_embeddings,
                None,
                loader,
                kg_name,
                aggregation_layout,
            )
            hidden = norm(hidden)
            hidden = residual + self.dropout(hidden)
            hidden = hidden.squeeze(0)
        return hidden

    def encode_relations(
        self, n, sub_neighbor_rels, edge_index, edge_type, loader, kg_name="kg1"
    ):
        """Encode query-conditioned relations from an [edges, 2] relation graph. Returns a [batch, relations, dim] tensor."""
        if type(edge_index) == np.ndarray:
            edge_index = torch.from_numpy(edge_index).to(self.args.device)
            edge_type = torch.from_numpy(edge_type).to(self.args.device)
        rel_embeddings = torch.zeros(n, loader.relation_num, self.hidden_dim).to(
            self.args.device
        )
        rel_embeddings[:, -2:, :] = self.loop_and_align_embeddings.weight
        batch_idx = sub_neighbor_rels[:, 0].long()
        rel_idx = sub_neighbor_rels[:, 1].long()
        ones_vec = torch.ones(
            len(sub_neighbor_rels),
            rel_embeddings.size(-1),
            device=rel_embeddings.device,
            dtype=rel_embeddings.dtype,
        )
        rel_embeddings[batch_idx, rel_idx] = ones_vec
        edge_index = edge_index.unsqueeze(0).expand(n, -1, -1)
        edge_type = edge_type.unsqueeze(0).expand(n, -1)
        relation_obj = (
            torch.arange(n, device=edge_index.device).unsqueeze(-1)
            * loader.relation_num
            + edge_index[:, :, 1]
        ).reshape(-1)
        aggregation_layout = _deterministic_index_layout(relation_obj)
        for i in range(self.args.n_relation_encoder_layer):
            rel_embeddings = self.relation_gnn_layers[i](
                n, rel_embeddings, edge_index, edge_type, aggregation_layout
            )
            rel_embeddings = self.layer_norms_rel[i](rel_embeddings)
            rel_embeddings = self.dropout(rel_embeddings)
        return rel_embeddings

    def encode_entities_with_alignment(
        self, subs, loader, objs=None, kg_name="kg1", mode="train"
    ):
        """Score every candidate entity for each query. Returns scores [batch, entities], canonical KG1 IDs, canonical KG2 IDs, and flattened pair features. Target IDs are required only for training-edge masking."""
        n = len(subs)
        q_sub = torch.from_numpy(subs).to(self.args.device).long()
        nodes = torch.cat(
            [torch.arange(n).unsqueeze(1).to(self.args.device), q_sub.unsqueeze(1)], 1
        )
        edge_index, edge_type = loader.get_relation_index(kg_name, mode=mode)
        _, relation_edges, _ = loader.get_neighbors(
            nodes.data.cpu().numpy(), subs, rels=None, training=False, kg_name=kg_name
        )
        sub_neighbor_rels = relation_edges[:, [0, 2]]
        rel_embeddings_full = self.encode_relations(
            n, sub_neighbor_rels, edge_index, edge_type, loader, kg_name
        )
        group_states = self._encode_structural_groups(rel_embeddings_full, loader)
        use_valid_anchor_mapping = (
            mode == "test"
            and self.group_anchor_init
            and (
                getattr(self.args, "test_anchor_source", "train_plus_valid").lower()
                != "train_only"
            )
            and (
                getattr(self.args, "entity_group_mode", "structural").lower()
                == "structural"
            )
        )
        source_nei_align, target_nei_align = loader.get_aligned_neighbors_in_kg(
            subs,
            nodes,
            int(self.args.K),
            include_valid_anchors=use_valid_anchor_mapping,
        )
        target_nei_align = torch.LongTensor(target_nei_align).to(self.args.device)
        source_nei_align = torch.LongTensor(source_nei_align).to(self.args.device)
        nodes = torch.cat([source_nei_align, target_nei_align])
        hidden_ = torch.ones(nodes.size(0), self.hidden_dim).to(self.args.device)
        hidden_ = self._initialize_group_anchors(
            hidden_,
            source_nei_align,
            target_nei_align,
            n,
            group_states,
            loader,
            kg_name,
        )
        hidden = torch.zeros(n, loader.entity_num, self.hidden_dim).to(self.args.device)
        hidden[nodes[:, 0], nodes[:, 1]] = hidden_
        hidden = hidden.view(-1, self.hidden_dim)
        triples_ = loader.graph
        subs_tensor = torch.from_numpy(subs).to(self.args.device)
        if mode == "train" and objs is None:
            raise ValueError(
                "training requires target entity IDs to mask direct alignment edges"
            )
        objs_tensor = (
            torch.from_numpy(objs).to(self.args.device) if objs is not None else None
        )
        triples = triples_
        edges = self._build_batched_entity_edges(triples, n, loader.entity_num)
        entity_edges = edges
        entity_relations = rel_embeddings_full
        if self.case_cluster_sameas != "none":
            sameas_relations = group_states["edge_relations"]
            sameas_triples = loader.get_cluster_sameas_triples(self.case_cluster_sameas)
            sameas_edges = self._build_batched_entity_edges(
                sameas_triples, n, loader.entity_num
            )
            if mode == "train":
                sameas_edges = self._drop_query_sameas_edges(
                    sameas_edges, subs_tensor, objs_tensor
                )
            entity_edges = torch.cat([edges, sameas_edges], dim=0)
            entity_relations = torch.cat([rel_embeddings_full, sameas_relations], dim=1)
        hidden = self._run_entity_gnn(
            q_sub, hidden, entity_edges, n, entity_relations, loader, kg_name
        )
        batch_id = torch.arange(n).to(self.args.device)
        subs_torch = torch.from_numpy(subs).to(self.args.device).long()
        hidden = hidden.reshape(-1, self.hidden_dim)
        subs_emb_nodes = hidden[batch_id * loader.entity_num + subs_torch]
        subs_emb_nodes = (
            subs_emb_nodes.unsqueeze(1)
            .expand(n, loader.entity_num, self.hidden_dim)
            .reshape(-1, self.hidden_dim)
        )
        hidden = torch.cat([torch.abs(subs_emb_nodes - hidden), hidden], dim=1)
        scores = self.W_final(hidden).squeeze(-1)
        scores_all = scores.reshape(n, -1)
        target_kg_entities = loader.kg2.entity_list
        source_kg = getattr(loader, "kg1")
        source_kg_entities = source_kg.entity_list
        return (scores_all, source_kg_entities, target_kg_entities, hidden)
