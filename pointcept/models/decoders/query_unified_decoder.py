# pointcept/models/modules/query_unified_decoder.py
# Unified semantic+instance query decoder (OneFormer3D-style) for Pointcept
# - Single shared query set (K semantic + Q instance)
# - Single shared stack of cross-attn blocks over point memory
# - Split only at the final heads:
#     * semantic: per-class masks (+ optional per-class scores)
#     * instance: per-query masks + objectness logits [no_object, tree]
#
# Public outputs (per-sample lists) match your current decoder:
#   "masks", ("scores"), ("point_logits"), "inst_masks", "inst_logits", ("inst_point_logits")
#
# Paste this file and use in config via: decoder=dict(type="QueryUnifiedDecoder", ...)

from typing import List, Dict, Union
import torch
import torch.nn as nn

from pointcept.models.builder import MODELS


class _CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.0, ffn_mult: int = 4):
        super().__init__()
        self.self_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.ReLU(inplace=True),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        """
        q:   (B, Q, d)  - queries
        mem: (B, N, d)  - encoded point features (memory)
        """
        q2, _ = self.self_attn(q, q, q)
        q = self.norm1(q + self.drop(q2))
        q2, _ = self.cross_attn(q, mem, mem)
        q = self.norm2(q + self.drop(q2))
        q2 = self.ffn(q)
        q = self.norm3(q + self.drop(q2))
        return q


@MODELS.register_module()
class QueryUnifiedDecoder(nn.Module):
    """
    Unified cross-attention query decoder (semantic + instance) for Pointcept.

    Inputs (choose one API):
      1) x_list: List[Tensor], each (Ni, in_channels)
      2) x + offset: x is (N, in_channels) stacked over batch; offset is cumulative CSR (B,)

    Returns (per-sample lists; logits, no activation):
      {
        # --- semantic (multi-class) ---
        "masks":        List[Tensor], each (K, Ni)    -- per-class mask logits
        "scores":       List[Tensor], each (K, 1)     -- OPTIONAL, if use_score_head=True
        "point_logits": List[Tensor], each (Ni, K)    -- OPTIONAL, if return_point_logits=True

        # --- instance (tree-only) ---
        "inst_masks":   List[Tensor], each (Q, Ni)    -- per-instance mask logits
        "inst_logits":  List[Tensor], each (Q, 2)     -- per-instance cls logits: [no_object, tree]
        # "inst_point_logits": List[Tensor], each (Ni, Q)  -- OPTIONAL if inst_return_point_logits=True
      }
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
        use_score_head: bool = True,
        train_score_head: bool = True,

        # optional point-memory encoder (shared)
        num_mem_layers: int = 0,
        mem_ffn_mult: int = 4,

        # instance branch flags
        enable_instance: bool = True,
        num_queries: int = 200,
        inst_return_point_logits: bool = False,
    ):
        super().__init__()
        self.num_classes = int(num_classes)          # K
        self.num_queries = int(num_queries)          # Q
        self.return_point_logits   = bool(return_point_logits)
        self.enable_instance       = bool(enable_instance)
        self.inst_return_point_logits = bool(inst_return_point_logits)

        # ---------- shared memory over points ----------
        self.in_proj = nn.Linear(in_channels, d_model)
        if num_mem_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=mem_ffn_mult * d_model,
                dropout=dropout,
                batch_first=True,
            )
            self.mem_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_mem_layers)
        else:
            self.mem_encoder = None

        # ---------- unified queries (K + Q) ----------
        total_q = self.num_classes + (self.num_queries if self.enable_instance else 0)
        self.unified_queries = nn.Embedding(total_q, d_model)

        # ---------- shared decoder blocks ----------
        self.shared_blocks = nn.ModuleList([
            _CrossAttnBlock(d_model, num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        self.shared_norm = nn.LayerNorm(d_model)

        # ---------- semantic head (first K queries) ----------
        self.sem_mask_proj = nn.Linear(d_model, d_model)
        self.use_score_head   = bool(use_score_head)
        self.train_score_head = bool(train_score_head)
        if self.use_score_head:
            self.sem_score = nn.Linear(d_model, 1)
            if not self.train_score_head:
                for p in self.sem_score.parameters():
                    p.requires_grad = False
        else:
            self.sem_score = None

        # ---------- instance heads (last Q queries) ----------
        if self.enable_instance:
            self.inst_mask_proj = nn.Linear(d_model, d_model)
            self.inst_cls_head  = nn.Linear(d_model, 2)   # [no_object, tree]

    # ---------------- utilities ----------------
    @staticmethod
    def _split_by_offset(feat: torch.Tensor, offset: torch.Tensor) -> List[torch.Tensor]:
        """Split a stacked (N, C) tensor into a list using cumulative CSR offsets (B,)."""
        sizes, prev = [], 0
        for v in offset.tolist():
            sizes.append(int(v - prev))
            prev = int(v)
        return list(torch.split(feat, sizes, dim=0))

    # --------------- single-sample forward ---------------
    def _forward_single(self, x_i: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        x_i: (Ni, in_channels)
        """
        # 1) shared memory
        mem = self.in_proj(x_i).unsqueeze(0)           # (1, N, d)
        if self.mem_encoder is not None:
            mem = self.mem_encoder(mem)                # (1, N, d)

        # 2) shared decoding on unified queries
        q = self.unified_queries.weight.unsqueeze(0)   # (1, K+Q, d)
        for blk in self.shared_blocks:
            q = blk(q, mem)
        q = self.shared_norm(q).squeeze(0)             # (K+Q, d)

        K = self.num_classes
        q_sem = q[:K, :]                                # (K, d)
        q_ins = q[K:, :] if self.enable_instance else None  # (Q, d)
        mem2 = mem.squeeze(0)                           # (N, d)

        out: Dict[str, torch.Tensor] = {}

        # 3) semantic masks (+ optional scores)
        q_sem_mask = self.sem_mask_proj(q_sem)          # (K, d)
        sem_masks  = torch.matmul(q_sem_mask, mem2.transpose(0, 1))  # (K, N)
        out["masks"] = sem_masks
        if self.use_score_head and (self.sem_score is not None):
            out["scores"] = self.sem_score(q_sem)       # (K, 1)
        if self.return_point_logits:
            out["point_logits"] = sem_masks.transpose(0, 1).contiguous()  # (N, K)

        # 4) instance masks + logits (tree-only)
        if self.enable_instance:
            q_ins_mask = self.inst_mask_proj(q_ins)     # (Q, d)
            inst_masks = torch.matmul(q_ins_mask, mem2.transpose(0, 1))  # (Q, N)
            inst_logits= self.inst_cls_head(q_ins)      # (Q, 2)  [no_object, tree]
            out["inst_masks"]  = inst_masks
            out["inst_logits"] = inst_logits
            if self.inst_return_point_logits:
                out["inst_point_logits"] = inst_masks.transpose(0, 1).contiguous()  # (N, Q)

        return out

    # --------------- batched forward (lists) ---------------
    def forward(
        self,
        x: Union[List[torch.Tensor], torch.Tensor],
        offset: torch.Tensor = None,
        queries: List[torch.Tensor] = None,  # kept for API compatibility; unused
    ) -> Dict[str, List[torch.Tensor]]:
        # normalize to list API
        if isinstance(x, list):
            x_list = x
        else:
            assert offset is not None, "Provide 'offset' when passing a single stacked (N, C) tensor."
            x_list = self._split_by_offset(x, offset)

        out_lists: Dict[str, List[torch.Tensor]] = {"masks": []}
        if self.use_score_head and (self.sem_score is not None):
            out_lists["scores"] = []
        if self.return_point_logits:
            out_lists["point_logits"] = []

        if self.enable_instance:
            out_lists["inst_masks"] = []
            out_lists["inst_logits"] = []
            if self.inst_return_point_logits:
                out_lists["inst_point_logits"] = []

        for x_i in x_list:
            single = self._forward_single(x_i)

            # semantic
            out_lists["masks"].append(single["masks"])
            if "scores" in single:
                out_lists["scores"].append(single["scores"])
            if "point_logits" in single:
                out_lists["point_logits"].append(single["point_logits"])

            # instance
            if self.enable_instance:
                out_lists["inst_masks"].append(single["inst_masks"])
                out_lists["inst_logits"].append(single["inst_logits"])
                if self.inst_return_point_logits and ("inst_point_logits" in single):
                    out_lists["inst_point_logits"].append(single["inst_point_logits"])

        return out_lists
