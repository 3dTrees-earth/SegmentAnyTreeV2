import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Union, Optional

from pointcept.models.builder import MODELS

# SATv2-opt switches (3Dtrees fork; set to 0 for the original code path)
_DEC_QCHUNK = int(os.environ.get("SATV2_OPT_DEC_QCHUNK", "50"))      # queries per attention-mask block
_SDPA_QCHUNK = int(os.environ.get("SATV2_OPT_DEC_SDPA_CHUNK", "0"))  # queries per SDPA call (memory-saving but slow:
# the memory-efficient kernel re-reads all keys for each block; measured 7.6x slower at 50 queries, so off by default)
_DEC_BATCH = os.environ.get("SATV2_OPT_DEC_BATCH", "1") == "1"           # SATv2-opt: decoder over many windows at once
_DEC_PAD_BUDGET = int(os.environ.get("SATV2_OPT_DEC_PAD_BUDGET", "40000000"))  # windows x tree voxels x queries per group
_TREE_ONLY = os.environ.get("SATV2_OPT_TREE_ONLY_MASKS", "1") == "1"  # return (Q, N_tree) masks + tree indices, no (Q, N) copy


def _attn_mask_from(q_mask: torch.Tensor, mask_feats: torch.Tensor) -> torch.Tensor:
    """attn_mask = sigmoid(q_mask @ mask_feats^T) < 0.5, rows that mask everything set to False.
    The (Q, N) logits are built a block of queries at a time (same per-row math)."""
    attn_mask = torch.empty((q_mask.shape[0], mask_feats.shape[0]), dtype=torch.bool, device=q_mask.device)
    mt = mask_feats.transpose(0, 1)
    for i in range(0, q_mask.shape[0], _DEC_QCHUNK):
        attn_mask[i:i + _DEC_QCHUNK] = torch.matmul(q_mask[i:i + _DEC_QCHUNK], mt).sigmoid() < 0.5
    attn_mask[attn_mask.all(-1)] = False
    return attn_mask.detach()


class _CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0, ffn_mult: int = 4):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.Dropout(dropout), 
            nn.ReLU(inplace=True),
            nn.Linear(ffn_mult * d_model, d_model),
            nn.Dropout(dropout)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    # SegmentAnyTreeV2: fused scaled-dot-product attention (no stored (heads, Q, N) attention maps).
    # Weight-compatible with nn.MultiheadAttention; disable with SATV25_SDPA=0 to use the archived path.
    USE_SDPA = os.environ.get("SATV25_SDPA", "1") == "1"

    @staticmethod
    def _sdpa(mha: nn.MultiheadAttention, q: torch.Tensor, kv: torch.Tensor,
              attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Same computation as mha(q, kv, kv, attn_mask) (batch_first, need_weights=False) via F.scaled_dot_product_attention.
        attn_mask: (Q, N) bool, True = ignore (nn.MultiheadAttention convention)."""
        B, Q, d = q.shape
        N = kv.shape[1]
        h = mha.num_heads
        w, b = mha.in_proj_weight, mha.in_proj_bias
        qp = F.linear(q, w[:d], b[:d] if b is not None else None)
        kp = F.linear(kv, w[d:2 * d], b[d:2 * d] if b is not None else None)
        vp = F.linear(kv, w[2 * d:], b[2 * d:] if b is not None else None)
        qp = qp.view(B, Q, h, d // h).transpose(1, 2)
        kp = kp.view(B, N, h, d // h).transpose(1, 2)
        vp = vp.view(B, N, h, d // h).transpose(1, 2)
        if _SDPA_QCHUNK > 0 and attn_mask is not None and Q > _SDPA_QCHUNK and N > 0 and not mha.training:
            # SATv2-opt: each query row attends independently; same SDPA call on a block of query rows
            out = torch.cat([F.scaled_dot_product_attention(
                qp[:, :, i:i + _SDPA_QCHUNK], kp, vp, attn_mask=(~attn_mask[i:i + _SDPA_QCHUNK]).view(1, 1, -1, N))
                for i in range(0, Q, _SDPA_QCHUNK)], dim=2)
            return mha.out_proj(out.transpose(1, 2).reshape(B, Q, d))
        mask = None
        if attn_mask is not None:
            mask = (~attn_mask).view(1, 1, Q, N)  # SDPA: True = attend
        out = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=mask,
                                             dropout_p=mha.dropout if mha.training else 0.0)
        out = out.transpose(1, 2).reshape(B, Q, d)
        return mha.out_proj(out)

    @staticmethod
    def _sdpa_b(mha: nn.MultiheadAttention, q: torch.Tensor, kv: torch.Tensor, attend: Optional[torch.Tensor]):
        """_sdpa for a batch of windows: q (B, Q, d), kv (B, N, d), attend (B, 1, Q, N) bool, True = attend."""
        B, Q, d = q.shape
        N = kv.shape[1]
        h = mha.num_heads
        w, b = mha.in_proj_weight, mha.in_proj_bias
        qp = F.linear(q, w[:d], b[:d] if b is not None else None).view(B, Q, h, d // h).transpose(1, 2)
        kp = F.linear(kv, w[d:2 * d], b[d:2 * d] if b is not None else None).view(B, N, h, d // h).transpose(1, 2)
        vp = F.linear(kv, w[2 * d:], b[2 * d:] if b is not None else None).view(B, N, h, d // h).transpose(1, 2)
        out = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=attend)
        return mha.out_proj(out.transpose(1, 2).reshape(B, Q, d))

    def forward_batched(self, q, mem, cross_attend, self_attend):
        """SATv2-opt: forward() for padded windows (cross_attend/self_attend: (B, 1, Q, N)/(B, 1, Q, Q), True = attend)."""
        q = self.norm1(q + self._sdpa_b(self.cross_attn, q, mem, cross_attend))
        q = self.norm2(q + self._sdpa_b(self.self_attn, q, q, self_attend))
        return self.norm3(q + self.ffn(q))

    def forward(self, q: torch.Tensor, mem: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        q:   (B, Q, d)  - queries
        mem: (B, N, d)  - encoded point features (memory)
        attn_mask: (Q, N) or None - boolean mask (True = ignore point)
        """
        if self.USE_SDPA:
            q2 = self._sdpa(self.cross_attn, q, mem, attn_mask)
            q = self.norm1(q + self.drop(q2))
            q2 = self._sdpa(self.self_attn, q, q, None)
            q = self.norm2(q + self.drop(q2))
            q2 = self.ffn(q)
            q = self.norm3(q + self.drop(q2))
            return q
        # CROSS-ATTN FIRST (queries attend to points)
        q2, _ = self.cross_attn(q, mem, mem, attn_mask=attn_mask)
        q = self.norm1(q + self.drop(q2))

        # SELF-ATTN SECOND (queries refine among themselves)
        q2, _ = self.self_attn(q, q, q)
        q = self.norm2(q + self.drop(q2))

        # FFN THIRD
        q2 = self.ffn(q)
        q = self.norm3(q + self.drop(q2))
        return q


@MODELS.register_module()
class QueryInstAndSemDecoder(nn.Module):
    """
    Dual-pathway version:
      - mem_attn: point features used as ATTENTION memory
      - mask_feats: point features used ONLY for mask scoring (dot-product with query mask embeddings)

    Semantic branch:
      - K = num_classes class queries -> masks (K, N)

    Instance branch (tree-only):
      - Q = num_queries instance queries -> inst_masks (Q, N) + inst_logits (Q, 2)
      - optional inst_scores (Q, 1)

    NOTE: This matches ForAINetv2-style separation:
      input_proj-like (self.in_proj / mem_encoder) for attention,
      x_mask-like (self.point_mask_proj) for mask scoring.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        num_classes: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        return_point_logits: bool = False,
        use_score_head: bool = False,
        train_score_head: bool = False,
        num_mem_layers: int = 0,
        mem_ffn_mult: int = 4,
        enable_instance: bool = True,
        enable_semantic: bool = True,  # Set False to skip semantic query branch (use seg_head instead)
        num_queries: int = 200,
        inst_num_layers: int = 2,
        inst_return_point_logits: bool = False,
        use_attn_mask: bool = False,        # kept (not used in semantic branch here)
        inst_use_attn_mask: bool = False,
        score_from_mask_pool: bool = False,   # SegmentAnyTreeV2 T1: score head sees [query ; mask-pooled point features]
        debug_pca: bool = True,
        debug_pca_every: int = 1,
        debug_pca_max_queries: int = 64,
        shared_mask_memory: bool = False,  # E06 ablation: True -> mask scoring reuses the attention memory projection
    ):
        super().__init__()
        self.num_classes = num_classes
        self.return_point_logits = bool(return_point_logits)
        self.enable_instance = bool(enable_instance)
        self.enable_semantic = bool(enable_semantic)
        self.inst_return_point_logits = bool(inst_return_point_logits)
        self.use_attn_mask = bool(use_attn_mask)
        self.inst_use_attn_mask = bool(inst_use_attn_mask)
        self.score_from_mask_pool = bool(score_from_mask_pool)
        self.shared_mask_memory = bool(shared_mask_memory)
        self._last_debug_epoch = None
        self.debug_pca = bool(debug_pca)
        self.debug_pca_every = int(debug_pca_every)
        self.debug_pca_max_queries = int(debug_pca_max_queries)
        self._last_pca_epoch = None

        # -------------------------
        # ATTENTION memory pathway
        # -------------------------
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, d_model), 
            nn.LayerNorm(d_model),   # ← has this
            nn.ReLU()                # ← has this
        )

        if num_mem_layers > 0:
            mem_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=mem_ffn_mult * d_model,
                dropout=dropout,
                batch_first=True,
            )
            self.mem_encoder = nn.TransformerEncoder(mem_layer, num_layers=num_mem_layers)
        else:
            self.mem_encoder = None

        # -------------------------
        # MASK scoring pathway  (NEW)
        # -------------------------
        self.point_mask_proj = nn.Sequential(
            nn.Linear(in_channels, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )

        # ---------------------------
        # Semantic branch (multi-class) - optional
        # ---------------------------
        if self.enable_semantic:
            self.queries = nn.Embedding(num_classes, d_model)
            self.blocks = nn.ModuleList([_CrossAttnBlock(d_model, num_heads, dropout=dropout) for _ in range(num_layers)])
            self.q_norm = nn.LayerNorm(d_model)
            self.mask_proj = nn.Linear(d_model, d_model)  # projects QUERIES for mask scoring
        else:
            self.queries = None
            self.blocks = None
            self.q_norm = None
            self.mask_proj = None

        # Score head config (instance only)
        self.use_score_head = bool(use_score_head)
        self.train_score_head = bool(train_score_head)

        # ------------------------
        # Instance branch (tree-only)
        # ------------------------
        if self.enable_instance:
            self.inst_queries = nn.Embedding(num_queries, d_model)
            self.inst_blocks = nn.ModuleList(
                [_CrossAttnBlock(d_model, num_heads, dropout=dropout) for _ in range(inst_num_layers)]
            )
            self.inst_q_norm = nn.LayerNorm(d_model)
            self.inst_mask_proj = nn.Linear(d_model, d_model)  # projects QUERIES for mask scoring
            self.inst_cls_head = nn.Linear(d_model, 2)         # [no_object, tree]

            if self.use_score_head:
                self.inst_score = nn.Sequential(
                    nn.Linear(2 * d_model if self.score_from_mask_pool else d_model, d_model),
                    nn.ReLU(inplace=True),
                    nn.Linear(d_model, 1),
                )
                if not self.train_score_head:
                    for p in self.inst_score.parameters():
                        p.requires_grad = False
            else:
                self.inst_score = None
        else:
            self.inst_queries = None
            self.inst_score = None

    @staticmethod
    def _split_by_offset(feat: torch.Tensor, offset: torch.Tensor) -> List[torch.Tensor]:
        sizes, prev = [], 0
        for v in offset.tolist():
            sizes.append(int(v - prev))
            prev = int(v)
        return list(torch.split(feat, sizes, dim=0))

    # ---------------------------
    # Semantic branch (single)
    # ---------------------------
    def _forward_single_semantic(self, mem_attn: torch.Tensor, mask_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        mem_attn: (1, N, d)  attention memory
        mask_feats: (N, d)   mask-scoring point features
        Returns:
          masks: (K, N)
          point_logits: (N, K) if enabled
        """
        q = self.queries.weight.unsqueeze(0)  # (1, K, d)
        for blk in self.blocks:
            q = blk(q, mem_attn)              # attention uses mem_attn

        q = self.q_norm(q.squeeze(0))         # (K, d)
        q_mask = self.mask_proj(q)            # (K, d) query-side mask embedding

        # mask logits use mask_feats (ForAINetv2-style separation)
        masks = torch.matmul(q_mask, mask_feats.transpose(0, 1))  # (K, N)

        out: Dict[str, torch.Tensor] = {"masks": masks}
        if self.return_point_logits:
            out["point_logits"] = masks.transpose(0, 1).contiguous()  # (N, K)
        return out

    # ---------------------------
    # Instance branch (single)
    # ---------------------------
    def _score_input(self, q_n: torch.Tensor, masks_tree: torch.Tensor, mask_feats: torch.Tensor) -> torch.Tensor:
        """SegmentAnyTreeV2 T1: concatenate the normalised query with its soft-mask-pooled point features."""
        if not self.score_from_mask_pool:
            return q_n
        w = torch.sigmoid(masks_tree.float())                      # (Q, N_tree)
        pooled = (w @ mask_feats.float()) / (w.sum(-1, keepdim=True) + 1.0)
        return torch.cat([q_n, pooled.to(q_n.dtype)], dim=-1)

    def _forward_single_instance(
        self,
        mem_attn: torch.Tensor,                    # (1, N_tree, d) or (1, N, d)
        mask_feats: torch.Tensor,                  # (N_tree, d) or (N, d)
        tree_mask_full: Optional[torch.Tensor] = None,  # (N,) boolean for remap
        isa_query_features: Optional[torch.Tensor] = None,  # (Q, d)
        debug_epoch: Optional[int] = None,
        sample_idx: int = 0,
    ):
        """
        Returns:
          out: dict with final instance outputs
          aux_outputs: List[dict] for intermediate layers
        """
        # Query initialization
        if isa_query_features is not None:
            q = isa_query_features.unsqueeze(0)  # (1, Q, d)
        else:
            assert self.inst_queries is not None, "Either learned queries or ISA features required"
            q = self.inst_queries.weight.unsqueeze(0)  # (1, Q, d)

        capture_pca = (
            self.debug_pca
            and (debug_epoch is not None)
            and (sample_idx == 0)
            and (self._last_pca_epoch != int(debug_epoch))
            and (int(debug_epoch) % self.debug_pca_every == 0)
        )
        q_snapshots = None
        if capture_pca:
            max_q = min(q.size(1), self.debug_pca_max_queries)
            q_snapshots = [q.squeeze(0)[:max_q].detach().float().cpu()]

        aux_outputs: List[Dict[str, torch.Tensor]] = []
        # attn_mask = None

        # compute initial attention mask
        if self.inst_use_attn_mask and not self.training and _DEC_QCHUNK > 0:
            attn_mask = _attn_mask_from(self.inst_mask_proj(self.inst_q_norm(q.squeeze(0))), mask_feats)
        elif self.inst_use_attn_mask:
            q_init = self.inst_q_norm(q.squeeze(0))
            q_mask_init = self.inst_mask_proj(q_init)
            init_masks = torch.matmul(q_mask_init, mask_feats.transpose(0, 1))
            attn_mask = (init_masks.sigmoid() < 0.5).bool()
            attn_mask[attn_mask.sum(-1) == attn_mask.shape[-1]] = False
            attn_mask = attn_mask.detach()

        for i, blk in enumerate(self.inst_blocks):
            # cross-attn uses mem_attn; optional attn_mask comes from previous mask prediction
            q = blk(q, mem_attn, attn_mask=attn_mask if self.inst_use_attn_mask else None)  # (1, Q, d)

            if q_snapshots is not None:
                q_snapshots.append(q.squeeze(0)[:max_q].detach().float().cpu())

            # intermediate supervision + build mask for next layer
            if i < len(self.inst_blocks) - 1 and not self.training and _DEC_QCHUNK > 0 and self.inst_use_attn_mask:
                # SATv2-opt inference: only the next layer's attention mask is needed from this layer
                attn_mask = _attn_mask_from(self.inst_mask_proj(self.inst_q_norm(q.squeeze(0))), mask_feats)
            elif i < len(self.inst_blocks) - 1:
                q_i = self.inst_q_norm(q.squeeze(0))      # (Q, d)
                q_mask_i = self.inst_mask_proj(q_i)       # (Q, d)

                # mask logits use mask_feats (NOT mem_attn)
                # Tree-space only; needed for next layer's attn_mask. Full-res
                # expansion + aux_entry are training-only (auxiliary loss).
                aux_masks_tree = torch.matmul(q_mask_i, mask_feats.transpose(0, 1))  # (Q, N_tree) or (Q, N)

                if self.inst_use_attn_mask:
                    attn_mask = (aux_masks_tree.sigmoid() < 0.5).bool()  # True = mask out
                    all_masked = attn_mask.sum(-1) == attn_mask.shape[-1]
                    if all_masked.any():
                        attn_mask[all_masked] = False
                    attn_mask = attn_mask.detach()

                if self.training:
                    aux_logits = self.inst_cls_head(q_i)       # (Q, 2)
                    # remap to full resolution if we used tree filtering
                    if tree_mask_full is not None:
                        N_full = int(tree_mask_full.size(0))
                        tree_indices = tree_mask_full.nonzero(as_tuple=False).squeeze(-1)
                        # Use -100 for non-tree points so sigmoid(-100)≈0 won't pass >=0.5 threshold
                        aux_masks_full = torch.full(
                            (q_i.size(0), N_full), fill_value=-100.0,
                            dtype=aux_masks_tree.dtype, device=aux_masks_tree.device
                        )
                        aux_masks_full[:, tree_indices] = aux_masks_tree
                        aux_masks = aux_masks_full
                    else:
                        aux_masks = aux_masks_tree

                    aux_entry = {"inst_masks": aux_masks, "inst_logits": aux_logits}
                    if self.use_score_head and (self.inst_score is not None):
                        aux_entry["inst_scores"] = self.inst_score(self._score_input(q_i, aux_masks_tree, mask_feats))  # (Q, 1)
                    aux_outputs.append(aux_entry)
                else:
                    del aux_masks_tree

        # final layer outputs
        q = self.inst_q_norm(q.squeeze(0))      # (Q, d)
        q_mask = self.inst_mask_proj(q)         # (Q, d)

        inst_masks_tree = torch.matmul(q_mask, mask_feats.transpose(0, 1))  # (Q, N_tree) or (Q, N)
        inst_logits = self.inst_cls_head(q)                                 # (Q, 2)

        if tree_mask_full is not None and _TREE_ONLY and not self.training:
            # SATv2-opt: keep the (Q, N_tree) logits; the caller treats non-tree voxels as -100 (never in a mask)
            inst_masks = inst_masks_tree
        elif tree_mask_full is not None:
            N_full = int(tree_mask_full.size(0))
            tree_indices = tree_mask_full.nonzero(as_tuple=False).squeeze(-1)
            # Use -100 for non-tree points so sigmoid(-100)≈0 won't pass >=0.5 threshold
            inst_masks_full = torch.full(
                (q.size(0), N_full), fill_value=-100.0,
                dtype=inst_masks_tree.dtype, device=inst_masks_tree.device
            )
            inst_masks_full[:, tree_indices] = inst_masks_tree
            inst_masks = inst_masks_full
        else:
            inst_masks = inst_masks_tree

        out = {"inst_masks": inst_masks, "inst_logits": inst_logits}
        if q_snapshots is not None:
            out["debug_inst_q_snapshots"] = q_snapshots
            mask_mean = inst_masks.sigmoid().mean(dim=1)
            out["debug_inst_mask_mean"] = mask_mean[:max_q].detach().float().cpu()
            self._last_pca_epoch = int(debug_epoch)

        if debug_epoch is not None and (self._last_debug_epoch != int(debug_epoch)) and sample_idx == 0:
            with torch.no_grad():
                self._last_debug_epoch = int(debug_epoch)
                inst_mean = inst_masks.mean().item()
                inst_std = inst_masks.std().item()
                q_mask_mean = q_mask.mean().item()
                q_mask_std = q_mask.std().item()
                print(
                    f"[DEC-DBG-EPOCH] epoch={int(debug_epoch)} "
                    f"inst_masks mean={inst_mean:.4f} std={inst_std:.4f} "
                    f"q_mask mean={q_mask_mean:.4f} std={q_mask_std:.4f}"
                )

        if self.use_score_head and (self.inst_score is not None):
            out["inst_scores"] = self.inst_score(self._score_input(q, inst_masks_tree, mask_feats))  # (Q, 1)

        if self.inst_return_point_logits:
            out["inst_point_logits"] = inst_masks.transpose(0, 1).contiguous()  # (N, Q)

        return out, aux_outputs

    def _forward_single(
        self,
        x_i: torch.Tensor,
        tree_mask_i: Optional[torch.Tensor] = None,
        isa_query_features_i: Optional[torch.Tensor] = None,
        debug_epoch: Optional[int] = None,
        sample_idx: int = 0,
    ):
        """
        x_i: (N, in_channels)
        """
        # --- attention memory stream ---
        mem_attn = self.in_proj(x_i).unsqueeze(0)  # (1, N, d)
        if self.mem_encoder is not None:
            mem_attn = self.mem_encoder(mem_attn)  # (1, N, d)

        # --- mask scoring stream (NEW) ---
        if self.shared_mask_memory:
            # E06 symmetric counterpart: one projection for attention memory and mask scoring
            mask_feats_full = mem_attn.squeeze(0)  # (N, d)
        else:
            mask_feats_full = self.point_mask_proj(x_i)  # (N, d)

        out: Dict[str, torch.Tensor] = {}
        aux_inst_outputs: List[Dict[str, torch.Tensor]] = []

        # semantic uses full resolution (optional - skip if enable_semantic=False)
        if self.enable_semantic:
            sem_out = self._forward_single_semantic(mem_attn, mask_feats_full)
            out.update(sem_out)

        # instance uses filtered tree points if provided
        if self.enable_instance:
            if tree_mask_i is not None:
                tree_indices = tree_mask_i.nonzero(as_tuple=False).squeeze(-1)
                mem_inst = mem_attn[:, tree_indices, :]             # (1, N_tree, d)
                mask_feats_inst = mask_feats_full[tree_indices, :]  # (N_tree, d)
                inst_out, aux_inst = self._forward_single_instance(
                    mem_inst, mask_feats_inst, tree_mask_i, isa_query_features_i, debug_epoch, sample_idx
                )
            else:
                inst_out, aux_inst = self._forward_single_instance(
                    mem_attn, mask_feats_full, None, isa_query_features_i, debug_epoch, sample_idx
                )
            out.update(inst_out)
            aux_inst_outputs = aux_inst

        return out, aux_inst_outputs

    def batched_inference_ok(self) -> bool:
        return (_DEC_BATCH and not self.training and self.enable_instance and not self.enable_semantic
                and self.mem_encoder is None and not self.shared_mask_memory and self.inst_use_attn_mask
                and not self.score_from_mask_pool and not self.inst_return_point_logits)

    def forward_batched_inference(self, x_list, tree_masks, isa_query_features):
        """SATv2-opt (SATV2_OPT_DEC_BATCH): the instance branch for many windows at once, for inference.

        Windows are grouped by their number of tree voxels; inside a group, tree voxels and queries are padded and
        the padding is masked as keys in the cross- and self-attention, so each window attends only to its own
        voxels and queries, as in _forward_single_instance. A window without tree voxels takes the single path.
        Returns the same lists as forward() (tree-only masks, as with SATV2_OPT_TREE_ONLY_MASKS)."""
        sizes = [x.shape[0] for x in x_list]
        X = torch.cat(x_list, 0)
        mem_all = torch.split(self.in_proj(X), sizes)
        mf_all = torch.split(self.point_mask_proj(X), sizes)
        B = len(x_list)
        res = [None] * B
        items = []
        for i in range(B):
            tidx = tree_masks[i].nonzero(as_tuple=False).squeeze(-1)
            q0 = isa_query_features[i] if isa_query_features is not None else None
            if q0 is None:
                q0 = self.inst_queries.weight
            if tidx.numel() == 0:
                out, _ = self._forward_single(x_list[i], tree_masks[i], isa_query_features[i]
                                              if isa_query_features is not None else None)
                res[i] = (out["inst_masks"], out["inst_logits"], out.get("inst_scores"))
                continue
            items.append((i, mem_all[i][tidx], mf_all[i][tidx], q0))
        items.sort(key=lambda t: t[1].shape[0])
        group = []
        for it in items + [None]:
            if it is not None and (not group or (len(group) + 1) * max(it[1].shape[0], group[-1][1].shape[0])
                                   * max(it[3].shape[0], group[-1][3].shape[0]) <= _DEC_PAD_BUDGET):
                group.append(it)
                continue
            if group:
                for (i, *_), out in zip(group, self._decode_group(group)):
                    res[i] = out
            group = [it] if it is not None else []
        return {"inst_masks": [r[0] for r in res], "inst_logits": [r[1] for r in res],
                "inst_scores": [r[2] for r in res] if self.use_score_head and self.inst_score is not None else None}

    def _decode_group(self, group):
        dev = group[0][1].device
        d = group[0][1].shape[1]
        B = len(group)
        Nmax = max(g[1].shape[0] for g in group)
        Qmax = max(g[3].shape[0] for g in group)
        dt = group[0][1].dtype
        MEM = torch.zeros((B, Nmax, d), dtype=dt, device=dev)
        MF = torch.zeros((B, Nmax, d), dtype=group[0][2].dtype, device=dev)
        kpad = torch.ones((B, Nmax), dtype=torch.bool, device=dev)
        Q = torch.zeros((B, Qmax, d), dtype=group[0][3].dtype, device=dev)
        qpad = torch.ones((B, Qmax), dtype=torch.bool, device=dev)
        for b, (_, mem, mf, q0) in enumerate(group):
            n, nq = mem.shape[0], q0.shape[0]
            MEM[b, :n], MF[b, :n], kpad[b, :n] = mem, mf, False
            Q[b, :nq], qpad[b, :nq] = q0, False
        MFt = MF.transpose(1, 2)
        chunk = _DEC_QCHUNK if _DEC_QCHUNK > 0 else Qmax

        def ignore_mask(qn):
            qm = self.inst_mask_proj(qn)
            am = torch.empty((B, Qmax, Nmax), dtype=torch.bool, device=dev)
            for j in range(0, Qmax, chunk):
                am[:, j:j + chunk] = torch.matmul(qm[:, j:j + chunk], MFt).sigmoid() < 0.5
            am |= kpad[:, None, :]
            full = am.all(-1)          # every real voxel masked: attend to all of them, as the single path does
            am = torch.where(full[..., None], kpad[:, None, :].expand(-1, Qmax, -1), am)
            return am

        self_attend = (~qpad)[:, None, None, :]
        q = Q
        am = ignore_mask(self.inst_q_norm(q))
        for li, blk in enumerate(self.inst_blocks):
            q = blk.forward_batched(q, MEM, (~am)[:, None], self_attend)
            if li < len(self.inst_blocks) - 1:
                am = ignore_mask(self.inst_q_norm(q))
        qn = self.inst_q_norm(q)
        qm = self.inst_mask_proj(qn)
        outs = []
        for b, (_, mem, mf, q0) in enumerate(group):
            n, nq = mem.shape[0], q0.shape[0]
            masks = torch.matmul(qm[b, :nq], mf.transpose(0, 1))
            logits = self.inst_cls_head(qn[b, :nq])
            score = self.inst_score(qn[b, :nq]) if (self.use_score_head and self.inst_score is not None) else None
            outs.append((masks, logits, score))
        return outs

    def forward(
        self,
        x: Union[List[torch.Tensor], torch.Tensor],
        offset: torch.Tensor = None,
        queries: List[torch.Tensor] = None,            # kept for compatibility; not used
        tree_masks: List[torch.Tensor] = None,         # List[(Ni,)] boolean masks for tree filtering
        isa_query_features: List[torch.Tensor] = None, # List[(Q, d)] ISA queries
        debug_epoch: Optional[int] = None,
    ) -> Dict[str, List[torch.Tensor]]:
        # normalize to list API
        if isinstance(x, list):
            x_list = x
        else:
            assert offset is not None, "Provide 'offset' when passing a single stacked (N, C) tensor."
            x_list = self._split_by_offset(x, offset)

        out_lists: Dict[str, List[torch.Tensor]] = {}
        
        # Semantic outputs (optional)
        if self.enable_semantic:
            out_lists["masks"] = []
            if self.return_point_logits:
                out_lists["point_logits"] = []

        if self.enable_instance:
            out_lists["inst_masks"] = []
            out_lists["inst_logits"] = []
            out_lists["aux_inst_outputs"] = []
            if self.use_score_head and (self.inst_score is not None):
                out_lists["inst_scores"] = []
            if self.inst_return_point_logits:
                out_lists["inst_point_logits"] = []
            if self.debug_pca:
                out_lists["debug_inst_q_snapshots"] = []
                out_lists["debug_inst_mask_mean"] = []

        for i, x_i in enumerate(x_list):
            tree_mask_i = tree_masks[i] if tree_masks is not None else None
            isa_query_i = isa_query_features[i] if isa_query_features is not None else None

            single, aux_inst = self._forward_single(
                x_i, tree_mask_i, isa_query_i, debug_epoch=debug_epoch, sample_idx=i
            )

            # semantic (optional)
            if self.enable_semantic:
                out_lists["masks"].append(single["masks"])
                if "point_logits" in single:
                    out_lists["point_logits"].append(single["point_logits"])

            # instance
            if self.enable_instance:
                out_lists["inst_masks"].append(single["inst_masks"])
                out_lists["inst_logits"].append(single["inst_logits"])
                out_lists["aux_inst_outputs"].append(aux_inst)
                if "inst_scores" in single:
                    out_lists["inst_scores"].append(single["inst_scores"])
                if self.inst_return_point_logits and ("inst_point_logits" in single):
                    out_lists["inst_point_logits"].append(single["inst_point_logits"])
                if self.debug_pca:
                    out_lists["debug_inst_q_snapshots"].append(single.get("debug_inst_q_snapshots", None))
                    out_lists["debug_inst_mask_mean"].append(single.get("debug_inst_mask_mean", None))

        return out_lists
