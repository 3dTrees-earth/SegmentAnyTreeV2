from typing import List, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
import torch_cluster

from pointcept.utils.farthest_point_sample import farthest_point_sample
from pointcept.models.losses.discriminative_loss import DiscriminativeLoss
import pointcept.utils.comm as comm

from pointcept.models.losses import build_criteria, LOSSES
from pointcept.models.utils.structure import Point
from pointcept.models.utils import offset2batch
from .builder import MODELS, build_model

import os as _os
_FPS_BATCH = _os.environ.get("SATV2_OPT_FPS_BATCH", "1") == "1"   # SATv2-opt: one FPS launch per step for a batch


@MODELS.register_module()
class DefaultSegmentor(nn.Module):
    def __init__(self, backbone=None, criteria=None):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)

    def forward(self, input_dict):
        if "condition" in input_dict.keys():
            # PPT (https://arxiv.org/abs/2308.09718)
            # currently, only support one batch one condition
            input_dict["condition"] = input_dict["condition"][0]
        seg_logits = self.backbone(input_dict)
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss)
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return dict(loss=loss, seg_logits=seg_logits)
        # test
        else:
            return dict(seg_logits=seg_logits)


@MODELS.register_module()
class DefaultSegmentorV2(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        freeze_backbone=False,
    ):
        super().__init__()
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, input_dict, return_point=False):
        point = Point(input_dict)
        point = self.backbone(point)
        # Backbone added after v1.5.0 return Point instead of feat and use DefaultSegmentorV2
        # TODO: remove this part after make all backbone return Point only.
        if isinstance(point, Point):
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feat = point.feat
        else:
            feat = point
        seg_logits = self.seg_head(feat)
        return_dict = dict()
        if return_point:
            # PCA evaluator parse feat and coord in point
            return_dict["point"] = point
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
            return_dict["seg_logits"] = seg_logits
        # test
        else:
            return_dict["seg_logits"] = seg_logits
        return return_dict


@MODELS.register_module()
class DINOEnhancedSegmentor(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        freeze_backbone=False,
    ):
        super().__init__()
        self.seg_head = (
            nn.Linear(backbone_out_channels, num_classes)
            if num_classes > 0
            else nn.Identity()
        )
        self.backbone = build_model(backbone) if backbone is not None else None
        self.criteria = build_criteria(criteria)
        self.freeze_backbone = freeze_backbone
        if self.backbone is not None and self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, input_dict, return_point=False):
        point = Point(input_dict)
        if self.backbone is not None:
            if self.freeze_backbone:
                with torch.no_grad():
                    point = self.backbone(point)
            else:
                point = self.backbone(point)
            point_list = [point]
            while "unpooling_parent" in point_list[-1].keys():
                point_list.append(point_list[-1].pop("unpooling_parent"))
            for i in reversed(range(1, len(point_list))):
                point = point_list[i]
                parent = point_list[i - 1]
                assert "pooling_inverse" in point.keys()
                inverse = point.pooling_inverse
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = point_list[0]
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent = point.pop("pooling_parent")
                inverse = point.pooling_inverse
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feat = [point.feat]
        else:
            feat = []
        dino_coord = input_dict["dino_coord"]
        dino_feat = input_dict["dino_feat"]
        dino_offset = input_dict["dino_offset"]
        idx = torch_cluster.knn(
            x=dino_coord,
            y=point.origin_coord,
            batch_x=offset2batch(dino_offset),
            batch_y=offset2batch(point.origin_offset),
            k=1,
        )[1]

        feat.append(dino_feat[idx])
        feat = torch.concatenate(feat, dim=-1)
        seg_logits = self.seg_head(feat)
        return_dict = dict()
        if return_point:
            # PCA evaluator parse feat and coord in point
            return_dict["point"] = point
        # train
        if self.training:
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
        # eval
        elif "segment" in input_dict.keys():
            loss = self.criteria(seg_logits, input_dict["segment"])
            return_dict["loss"] = loss
            return_dict["seg_logits"] = seg_logits
        # test
        else:
            return_dict["seg_logits"] = seg_logits
        return return_dict


@MODELS.register_module()
class DefaultClassifier(nn.Module):
    def __init__(
        self,
        backbone=None,
        criteria=None,
        num_classes=40,
        backbone_embed_dim=256,
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        self.criteria = build_criteria(criteria)
        self.num_classes = num_classes
        self.backbone_embed_dim = backbone_embed_dim
        self.cls_head = nn.Sequential(
            nn.Linear(backbone_embed_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, input_dict):
        point = Point(input_dict)
        point = self.backbone(point)
        # Backbone added after v1.5.0 return Point instead of feat
        # And after v1.5.0 feature aggregation for classification operated in classifier
        # TODO: remove this part after make all backbone return Point only.
        if isinstance(point, Point):
            point.feat = torch_scatter.segment_csr(
                src=point.feat,
                indptr=nn.functional.pad(point.offset, (1, 0)),
                reduce="mean",
            )
            feat = point.feat
        else:
            feat = point
        cls_logits = self.cls_head(feat)
        if self.training:
            loss = self.criteria(cls_logits, input_dict["category"])
            return dict(loss=loss)
        elif "category" in input_dict.keys():
            loss = self.criteria(cls_logits, input_dict["category"])
            return dict(loss=loss, cls_logits=cls_logits)
        else:
            return dict(cls_logits=cls_logits)



def _to_float(obj):
    """Recursively cast floating tensors to float32 (for fp32 loss computation under AMP)."""
    if torch.is_tensor(obj):
        return obj.float() if obj.is_floating_point() else obj
    if isinstance(obj, dict):
        return {k: _to_float(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_float(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_float(v) for v in obj)
    return obj


@MODELS.register_module()
class PTV3WithDecoder(nn.Module):
    """
    PTv3 backbone + linear semantic head + external query decoder:
      - Semantic branch (legacy): per-class query masks ("masks")
      - Instance branch (tree-only): inst_masks + inst_logits (Hungarian)

    TRAIN: return only scalars at top level
        {"loss", "seg_loss", "decoder_loss", "inst_loss"}
    EVAL (has GT): {"loss", "seg_logits"}
    TEST (no GT): {"seg_logits", ...preds for instances...}
    """

    def __init__(
        self,
        backbone,
        decoder,
        num_classes: int,
        backbone_out_channels: int = 64,
        criteria=None,                    # per-point CE/Lovasz, etc.
        decoder_semantic_criteria=None,   # e.g., SemanticMaskBCELoss (List ok)
        decoder_instance_criteria=None,   # InstanceSetCriterionTreeOnly (Hungarian)
        decoder_loss_weight: float = 1.0,
        freeze_backbone: bool = False,
        tree_semantic_ids: List[int] = None,  # semantic class IDs for trees (e.g., [1,2] for wood/leaf)
        # ISA (Instance-aware Sampling & Aggregation) parameters
        enable_isa: bool = False,
        isa_embed_channels: int = 5,
        isa_prepare_epoch: int = 700,
        query_point_num: int = 300,  # number of queries for FPS sampling
        verbose_debug: bool = False,  # gate all [*-DBG] prints; False = fast training
        # Review ablation switches; defaults reproduce the archived 01bf878 behaviour.
        semantic_tree_filter: bool = True,  # E03: False -> instance branch sees all points
        isa_fps_space: str = "embedding",   # E04: "coord" -> FPS on xyz instead of embeddings
        isa_disc_loss: bool = True,         # E04: False -> no discriminative embedding loss
        fp32_losses: bool = False,          # SegmentAnyTreeV2: run embedding head, criterion and disc loss in fp32 under AMP
    ):
        super().__init__()
        self.verbose_debug = bool(verbose_debug)
        # backbone & decoder
        self.backbone = build_model(backbone)
        self.decoder  = build_model(decoder)

        # Semantic head (FF3D-style: MLP + Linear projection)
        self.seg_head = nn.Sequential(
            nn.Linear(backbone_out_channels, backbone_out_channels),
            nn.BatchNorm1d(backbone_out_channels),
            nn.ReLU(inplace=True),
            nn.Linear(backbone_out_channels, num_classes)
        )
        
        # ISA: instance embedding head for discriminative loss & FPS sampling
        self.enable_isa = bool(enable_isa)
        self.isa_prepare_epoch = int(isa_prepare_epoch)
        self.query_point_num = int(query_point_num)
        # Read num_queries from decoder config (after decoder is built)
        # self.isa_num_queries = decoder.get('num_queries', 400) if isinstance(decoder, dict) else getattr(self.decoder, 'num_queries', 400)
        # Get decoder d_model for projection
        if self.enable_isa:
            # Embedding head for discriminative loss (5D instance embeddings)
            self.embed_head = nn.Sequential(
                nn.Linear(backbone_out_channels, backbone_out_channels),
                nn.ReLU(inplace=True),
                nn.Linear(backbone_out_channels, isa_embed_channels)
            )
            # No projection needed - decoder d_model matches backbone_out_channels (48D)
        else:
            self.embed_head = None

        # losses
        self.criteria = build_criteria(criteria) if criteria is not None else None
        self.decoder_sem_criteria = (
            build_criteria(decoder_semantic_criteria)
            if decoder_semantic_criteria is not None else None
        )
        # InstanceSetCriterionTreeOnly is a single module (not a list)
        self.decoder_inst_criterion = (
            LOSSES.build(decoder_instance_criteria)
            if decoder_instance_criteria is not None else None
        )
        # Propagate verbose_debug so criterion/matcher respect the same flag
        if self.decoder_inst_criterion is not None:
            self.decoder_inst_criterion.verbose_debug = self.verbose_debug
            if hasattr(self.decoder_inst_criterion, 'matcher'):
                self.decoder_inst_criterion.matcher.verbose_debug = self.verbose_debug

        self.decoder_loss_weight = float(decoder_loss_weight)

        # optional: freeze backbone params
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # cache for num classes (semantic)
        self.num_classes = int(num_classes)
        
        # tree filtering: which semantic classes are considered trees
        # default [1, 2] corresponds to wood/leaf in forest datasets (0=ground)
        self.tree_semantic_ids = tree_semantic_ids if tree_semantic_ids is not None else [1, 2]
        self.semantic_tree_filter = bool(semantic_tree_filter)
        if isa_fps_space not in ("embedding", "coord"):
            raise ValueError(f"isa_fps_space must be 'embedding' or 'coord', got {isa_fps_space!r}")
        self.isa_fps_space = isa_fps_space
        self.isa_disc_loss = bool(isa_disc_loss)
        self.fp32_losses = bool(fp32_losses)

    # ------------------------- helpers -------------------------

    @staticmethod
    def _offset_cum2sizes(offset_cum: torch.Tensor) -> List[int]:
        sizes, prev = [], 0
        for v in offset_cum.detach().cpu().tolist():
            sizes.append(int(v - prev)); prev = int(v)
        return sizes

    def _stitch_feats(self, point: Point) -> Tuple[torch.Tensor, Point]:
        """
        Walk back pooling chain to the original-res Point and concatenate features
        back to original resolution. Return (feat_NC, original_point_obj)
        """
        if isinstance(point, Point):
            while "pooling_parent" in point.keys():
                assert "pooling_inverse" in point.keys()
                parent  = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            return point.feat, point
        else:
            return point, None

    def _make_feats_list(self, feat: torch.Tensor, input_dict, point_obj: Point):
        """
        Split stacked (N, C) feature to a list of (ni, C) using cumulative offsets.
        """
        if (point_obj is not None) and hasattr(point_obj, "offset"):
            offset_cum = point_obj.offset
        else:
            offset_cum = input_dict["offset"]
        sizes = self._offset_cum2sizes(offset_cum)
        return list(torch.split(feat, sizes, dim=0)), offset_cum

    
    def _make_tree_masks_list(
        self, 
        seg_logits: torch.Tensor, 
        offset_cum: torch.Tensor,
        gt_segment: torch.Tensor = None
    ) -> List[torch.Tensor]:
        """
        Compute tree mask (boolean) from semantic labels and split by offset.
        
        Args:
            seg_logits: (N, K) semantic logits (used only if gt_segment is None)
            offset_cum: cumulative offsets
            gt_segment: (N,) ground truth semantic labels (used during training if available)
        Returns:
            List of (Ni,) boolean masks indicating tree points
        """
        # Use ground truth during training to avoid circular dependency
        # Use predictions during inference (same logic, just different source)
        if gt_segment is not None:
            sem_labels = gt_segment  # (N,) - training
        else:
            sem_labels = seg_logits.argmax(dim=-1)  # (N,) - inference
        
        if not self.semantic_tree_filter:
            # E03 ablation: no semantic-guided filtering, all points reach the instance branch
            tree_mask_global = torch.ones_like(sem_labels, dtype=torch.bool)
            sizes = self._offset_cum2sizes(offset_cum)
            return list(torch.split(tree_mask_global, sizes, dim=0))

        tree_mask_global = torch.zeros_like(sem_labels, dtype=torch.bool)
        for tree_id in self.tree_semantic_ids:
            tree_mask_global |= (sem_labels == tree_id)
        
        sizes = self._offset_cum2sizes(offset_cum)
        return list(torch.split(tree_mask_global, sizes, dim=0))

    @staticmethod
    def get_voxel_instance_labels(pts_instance_mask, voxel_superpoints):
        """
        Aggregate point-level instance labels to voxel-level via majority voting.
        
        Args:
            pts_instance_mask: (N_points,) - instance ID per point (-1 for background)
            voxel_superpoints: (N_points,) - voxel ID per point (from inverse mapping)
        
        Returns:
            voxel_instance_labels: (N_voxels,) - majority instance ID per voxel (ORIGINAL IDs)
        """
        # Get unique voxel indices and remap
        unique_voxels, voxel_inverse = torch.unique(voxel_superpoints, return_inverse=True, sorted=True)
        n_voxels = len(unique_voxels)
        
        # Get unique instance IDs (including -1 background)
        unique_instances = torch.unique(pts_instance_mask, sorted=True)
        n_instances = len(unique_instances)
        
        # Create mapping: instance_id -> sequential index
        inst_to_idx = {int(inst_id): idx for idx, inst_id in enumerate(unique_instances)}
        
        # Map points to sequential indices
        pts_inst_idx = torch.tensor(
            [inst_to_idx[int(x)] for x in pts_instance_mask],
            dtype=torch.long, device=pts_instance_mask.device
        )
        
        # One-hot encode: (N_points, n_instances)
        one_hot = F.one_hot(pts_inst_idx, num_classes=n_instances).float()
        
        # Scatter-add to count instance labels per voxel
        voxel_counts = torch.zeros(
            n_voxels, n_instances,
            dtype=one_hot.dtype, device=one_hot.device
        )
        voxel_counts.scatter_add_(0, voxel_inverse.unsqueeze(1).expand_as(one_hot), one_hot)
        
        # Majority vote: argmax along instance dimension
        voxel_labels_idx = torch.argmax(voxel_counts, dim=-1)
        
        # Map back to original instance IDs
        voxel_labels = unique_instances[voxel_labels_idx]
        
        return voxel_labels

    def _get_isa_queries(
        self,
        feats_list: List[torch.Tensor],
        embeddings_list: List[torch.Tensor],
        tree_masks_list: List[torch.Tensor],
        inst_list: List[Dict] = None,
        data_dict: Dict = None,
    ):
        """
        ISA query initialization via FPS in 5D embedding space.
        Optionally generates query_masks for one-to-many matching.
        
        Args:
            feats_list: List[(Ni, d)] - point features
            embeddings_list: List[(Ni, 5)] - instance embeddings
            tree_masks_list: List[(Ni,)] - boolean tree masks
            inst_list: List[Dict] - GT instance info (for query_masks generation)
            data_dict: Dict - contains inverse_list, instance, coord
        
        Returns:
            If inst_list is None: List[(Q_i, d)] - queries only
            If inst_list provided: Tuple(queries, query_masks)
        """
        from segmentanytreev2.fast_fps import fps  # SATv2-opt: torch_cluster.fps unless SATV2_OPT_FPS=1
        
        num_queries = self.query_point_num
        isa_queries = []
        query_masks = [] if inst_list is not None else None
        
        for i, (feats_i, embeds_i, mask_i) in enumerate(zip(feats_list, embeddings_list, tree_masks_list)):
            if mask_i is not None and mask_i.any():
                # Filter to tree points
                tree_feats = feats_i[mask_i]    # (M, d)
                tree_embeds = embeds_i[mask_i]  # (M, 5)
                tree_indices = torch.where(mask_i)[0]  # (M,) - voxel indices
                
                M = tree_indices.size(0)
                if M < 10:
                    isa_queries.append(None)
                    if query_masks is not None:
                        query_masks.append(None)
                    continue
                
                # # Get z coordinates and prefer points in 2-8m range
                coord_full = data_dict["coord"] if data_dict is not None and "coord" in data_dict else None
                # if coord_full is not None:
                #     coord_list, _ = self._make_feats_list(coord_full, data_dict, None)
                #     if i < len(coord_list):
                #         coord_i = coord_list[i]
                #         tree_coords = coord_i[mask_i]  # (M, 3)
                #         z_coords = tree_coords[:, 2]   # (M,) - z values
                        
                #         # Prefer z in [2, 8] range
                #         z_preferred_mask = (z_coords >= 3.0) & (z_coords <= 8.0)
                #         n_preferred = z_preferred_mask.sum().item()
                        
                #         # Use preferred points if enough available, else fall back to all
                #         if n_preferred >= num_queries:
                #             # Filter to preferred z-range before FPS
                #             tree_feats = tree_feats[z_preferred_mask]
                #             tree_embeds = tree_embeds[z_preferred_mask]
                #             tree_indices = tree_indices[z_preferred_mask]
                #             M = tree_indices.size(0)
                
                # FPS sampling
                if M < num_queries:
                    # Too few points: use all
                    sampled_feats = tree_feats
                    sampled_indices = tree_indices
                    sampled_coords = None
                    if coord_full is not None:
                        coord_list, _ = self._make_feats_list(coord_full, data_dict, None)
                        if i < len(coord_list):
                            coord_i = coord_list[i]
                            sampled_coords = coord_i[tree_indices]
                else:
                    # FPS in 5D embedding space (or xyz for the E04 spatial-coverage ablation)
                    batch_tensor = torch.zeros(M, dtype=torch.long, device=feats_i.device)
                    ratio = min(num_queries / M, 1.0)
                    if self.isa_fps_space == "coord":
                        coord_list_fps, _ = self._make_feats_list(data_dict["coord"], data_dict, None)
                        fps_src = coord_list_fps[i][tree_indices].float()
                    else:
                        fps_src = tree_embeds
                    fps_idx = fps(fps_src.float(), batch_tensor, ratio=ratio)
                    if fps_idx.numel() > num_queries:
                        fps_idx = fps_idx[:num_queries]  # enforce strict cap
                    sampled_feats = tree_feats[fps_idx]  # (Q, d)
                    sampled_indices = tree_indices[fps_idx]  # (Q,)
                
                # Store coords if available in data_dict
                sampled_coords = None
                if data_dict is not None and "coord" in data_dict:
                    coord_full = data_dict["coord"]
                    coord_list, _ = self._make_feats_list(coord_full, data_dict, None)
                    if i < len(coord_list):
                        coord_i = coord_list[i]
                        sampled_coords = coord_i[sampled_indices]  # (Q, 3)
                
                isa_queries.append((sampled_feats, sampled_coords))
                
                # Generate query_masks if training with GT
                if inst_list is not None:
                    # During training, use voxel-level instance labels directly
                    # Get voxel-level instance labels for sampled queries
                    queries_inslabel = inst_list[i][sampled_indices]  # (Q,) - instance IDs at voxel level
                    
                    # Build GT instance ID mapping (raw -> sequential)
                    unique_inst_ids = torch.unique(inst_list[i])
                    unique_inst_ids = unique_inst_ids[unique_inst_ids > 0]  # Filter valid (> 0, exclude background)
                    n_gts = len(unique_inst_ids)
                    
                    # DEBUG: print query stats (1% sampling)
                    import random
                    _dbg = self.verbose_debug and random.random() < 0.01
                    if _dbg:
                        print(f"[ISA-DBG] sample {i}: n_queries={len(sampled_indices)}, n_gts={n_gts}")
                        print(f"[ISA-DBG] unique_inst_ids={unique_inst_ids.tolist()}")
                        print(f"[ISA-DBG] queries_inslabel unique: {torch.unique(queries_inslabel).tolist()}")
                        invalid_q = (queries_inslabel <= 0).sum().item()
                        print(f"[ISA-DBG] queries_inslabel <= 0: {invalid_q}/{len(sampled_indices)}")
                    
                    # Create mapping: raw_id -> sequential_idx
                    inst_id_to_idx = {int(inst_id): idx for idx, inst_id in enumerate(unique_inst_ids)}
                    
                    # Build query_masks: (Q, M) boolean
                    n_queries = len(sampled_indices)
                    qmask = torch.zeros((n_queries, n_gts), dtype=torch.bool, device=feats_i.device)
                    
                    # Set True where query belongs to GT (remap to sequential idx)
                    n_matched = 0
                    for q_idx, raw_inst_id in enumerate(queries_inslabel):
                        raw_inst_id = int(raw_inst_id)
                        if raw_inst_id > 0 and raw_inst_id in inst_id_to_idx:  # Use > 0 to match filtering
                            gt_idx = inst_id_to_idx[raw_inst_id]
                            qmask[q_idx, gt_idx] = True
                            n_matched += 1
                    
                    if _dbg:
                        print(f"[ISA-DBG] qmask matched={n_matched}/{n_queries}, shape={qmask.shape}")
                    
                    query_masks.append(qmask)
            else:
                # No tree points: return None
                isa_queries.append((None, None))
                if query_masks is not None:
                    query_masks.append(None)
        
        # Unpack (feats, coords) tuples
        isa_feats = [q[0] if q else None for q in isa_queries]
        isa_coords = [q[1] if q else None for q in isa_queries]
        
        # Return queries only or (queries, query_masks)
        if inst_list is not None:
            return isa_feats, query_masks, isa_coords
        else:
            return isa_feats, isa_coords

    # -------- Build instance targets per sample from per-point instance ids
    @staticmethod
    def _build_instance_targets(
        sem_list: List[torch.Tensor], instid_list: List[torch.Tensor],
        ratio_inspoint = None
    ):
        """
        sem_list:    List[(ni,)]  semantic class per point (unused for labels here)
        instid_list: List[(ni,)]  instance id per point  (>=0 valid, <0 ignored)
        ratio_inspoint: List[Tensor(N,2)] or None
                       - visibility ratio per instance ID (from CylinderCropSubsampling)
                       - each tensor has columns [instance_id, ratio]

        Returns: List[{'labels': (M,), 'masks': (M, ni), 'gt_ids': (M,), 'ratio_inspoint': dict}]
                 labels are **tree-only**: all ones (1=tree)
                 gt_ids: original instance IDs for ratio_inspoint lookup
        """
        # Convert ratio_inspoint tensors to dicts
        def tensor_to_dict(t):
            if t is None or (hasattr(t, 'numel') and t.numel() == 0):
                return {}
            if isinstance(t, torch.Tensor):
                t = t.cpu().numpy()
            return {int(row[0]): float(row[1]) for row in t}
        
        if ratio_inspoint is None:
            ratio_list = [{}] * len(instid_list)
        elif isinstance(ratio_inspoint, list):
            ratio_list = [tensor_to_dict(t) for t in ratio_inspoint]
        else:
            ratio_list = [tensor_to_dict(ratio_inspoint)] * len(instid_list)
        
        targets = []
        for idx, (sem_i, iid_i) in enumerate(zip(sem_list, instid_list)):
            device = sem_i.device
            ratio_dict = ratio_list[idx] if idx < len(ratio_list) else {}
            ids = torch.unique(iid_i)
            ids = ids[ids > 0]  # Exclude background - must match query_masks filtering
            
            # DEBUG: print GT stats (1% sampling) — gated by verbose_debug in caller
            import random
            _dbg = False  # verbose_debug not accessible in @staticmethod; caller gates debug_epoch instead
            if _dbg:
                print(f"[BIT-DBG] sample {idx}: n_gts={len(ids)}, ids={ids.tolist()}")
            
            if ids.numel() == 0:
                targets.append({
                    "labels": torch.zeros(0, dtype=torch.long, device=device),
                    "masks":  torch.zeros(0, sem_i.numel(), dtype=torch.float32, device=device),
                    "gt_ids": torch.zeros(0, dtype=torch.long, device=device),
                    "ratio_inspoint": ratio_dict,
                })
                continue
            masks = torch.stack([(iid_i == t) for t in ids], dim=0).float()  # (M, ni)
            # tree-only labeling: every GT instance is a tree (label=1)
            labels = torch.ones(ids.numel(), dtype=torch.long, device=device)
            # Store original GT instance IDs for ratio_inspoint lookup
            targets.append({
                "labels": labels, 
                "masks": masks,
                "gt_ids": ids,  # (M,) original instance IDs
                "ratio_inspoint": ratio_dict,
            })
        return targets

    # --------------------------- prediction (SegmentAnyTreeV2) ---------------------------

    @torch.no_grad()
    def predict(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Inference entry point used by SegmentAnyTreeV2: returns raw GPU tensors for one sample.

        input_dict: coord, grid_coord, feat, offset (single sample). No GT needed.
        Returns seg_logits (N,K), mask_logits (Q,N), score_logits (Q,), cls_logits (Q,2).
        Mirrors the TEST branch of forward() without CPU transfers or thresholds.
        """
        point = Point(input_dict)
        point = self.backbone(point)
        feat, point_obj = self._stitch_feats(point)
        seg_logits = self.seg_head(feat)
        feats_list, offset_cum = self._make_feats_list(feat, input_dict, point_obj)
        tree_masks_list = self._make_tree_masks_list(seg_logits, offset_cum, None)
        isa_query_features = None
        if self.enable_isa and (self.embed_head is not None):
            embeddings = self.embed_head(feat)
            embeddings_list, _ = self._make_feats_list(embeddings, input_dict, point_obj)
            isa_query_features, _ = self._get_isa_queries(
                feats_list, embeddings_list, tree_masks_list, inst_list=None, data_dict=input_dict
            )
        dec_out = self.decoder(
            feats_list,
            tree_masks=tree_masks_list,
            isa_query_features=isa_query_features,
            debug_epoch=None,
        )
        out = {
            "seg_logits": seg_logits,
            "mask_logits": dec_out["inst_masks"][0],
            # SATv2-opt (SATV2_OPT_TREE_ONLY_MASKS): mask_logits are (Q, N_tree) over these voxel indices
            "tree_idx": tree_masks_list[0].nonzero(as_tuple=False).squeeze(-1)
            if dec_out["inst_masks"][0].shape[-1] != seg_logits.shape[0] else None,
            "cls_logits": dec_out["inst_logits"][0],
            "tree_mask": tree_masks_list[0],
        }
        if dec_out.get("inst_scores") is not None:
            out["score_logits"] = dec_out["inst_scores"][0].squeeze(-1)
        else:
            out["score_logits"] = torch.logit(dec_out["inst_logits"][0].softmax(-1)[:, 1].clamp(1e-6, 1 - 1e-6))
        return out

    def _isa_queries_batched(self, feats_list, embeddings_list, tree_masks_list):
        """SATv2-opt: _get_isa_queries for inference (no GT) with one batched FPS over all windows that need it.
        Same rules: no queries below 10 tree voxels, all tree voxels below query_point_num, else FPS in the
        embedding space with ratio query_point_num / M, capped at query_point_num."""
        from segmentanytreev2.fast_fps import fps_batched
        nq = self.query_point_num
        out = [None] * len(feats_list)
        todo, srcs, ratios = [], [], []
        for i, (f, e, m) in enumerate(zip(feats_list, embeddings_list, tree_masks_list)):
            if m is None:
                continue
            idx = torch.nonzero(m).squeeze(-1)
            M = idx.numel()
            if M < 10:
                continue
            if M < nq:
                out[i] = f[idx]
                continue
            todo.append((i, f[idx]))
            srcs.append(e[idx].float())
            ratios.append(min(nq / M, 1.0))
        for (i, tf), sel in zip(todo, fps_batched(srcs, ratios)):
            out[i] = tf[sel[:nq]]
        return out

    @torch.no_grad()
    def predict_batch(self, input_dict: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """SATv2-opt: model.predict for several windows in one pass (input offset has one entry per window).

        Backbone, heads and ISA run once on the stacked windows; PTv3 keeps windows apart (per-window attention
        patches, per-window serialization, batch index in the sparse convolutions) and the decoder loops over the
        windows. Returns one dict per window, as model.predict would for that window alone."""
        point = Point(input_dict)
        point = self.backbone(point)
        feat, point_obj = self._stitch_feats(point)
        seg_logits = self.seg_head(feat)
        feats_list, offset_cum = self._make_feats_list(feat, input_dict, point_obj)
        tree_masks_list = self._make_tree_masks_list(seg_logits, offset_cum, None)
        isa_query_features = None
        if self.enable_isa and (self.embed_head is not None):
            embeddings = self.embed_head(feat)
            embeddings_list, _ = self._make_feats_list(embeddings, input_dict, point_obj)
            if _FPS_BATCH and self.isa_fps_space == "embedding":
                isa_query_features = self._isa_queries_batched(feats_list, embeddings_list, tree_masks_list)
            else:
                isa_query_features, _ = self._get_isa_queries(
                    feats_list, embeddings_list, tree_masks_list, inst_list=None, data_dict=input_dict
                )
        if hasattr(self.decoder, "batched_inference_ok") and self.decoder.batched_inference_ok() and len(feats_list) > 1:
            dec_out = self.decoder.forward_batched_inference(feats_list, tree_masks_list, isa_query_features)
        else:
            dec_out = self.decoder(feats_list, tree_masks=tree_masks_list, isa_query_features=isa_query_features,
                                   debug_epoch=None)
        seg_list, _ = self._make_feats_list(seg_logits, input_dict, point_obj)
        outs = []
        for i in range(len(feats_list)):
            masks = dec_out["inst_masks"][i]
            o = {"seg_logits": seg_list[i], "mask_logits": masks, "cls_logits": dec_out["inst_logits"][i],
                 "tree_mask": tree_masks_list[i],
                 "tree_idx": tree_masks_list[i].nonzero(as_tuple=False).squeeze(-1)
                 if masks.shape[-1] != seg_list[i].shape[0] else None}
            if dec_out.get("inst_scores") is not None:
                o["score_logits"] = dec_out["inst_scores"][i].squeeze(-1)
            else:
                o["score_logits"] = torch.logit(dec_out["inst_logits"][i].softmax(-1)[:, 1].clamp(1e-6, 1 - 1e-6))
            outs.append(o)
        return outs

    # --------------------------- forward ---------------------------

    def forward(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # 1) Backbone (optionally frozen)
        point = Point(input_dict)
        if self.freeze_backbone:
            with torch.no_grad():
                point = self.backbone(point)
        else:
            point = self.backbone(point)

        # 2) Gather original-resolution features and logits
        feat, point_obj = self._stitch_feats(point)     # (N, C)
        seg_logits = self.seg_head(feat)                # (N, K)

        # 3) Compute tree masks for instance branch filtering
        feats_list, offset_cum = self._make_feats_list(feat, input_dict, point_obj)
        # Use ground truth labels during training, predictions during inference
        gt_segment = input_dict.get("segment", None) if self.training else None
        tree_masks_list = self._make_tree_masks_list(seg_logits, offset_cum, gt_segment)
        
        # 4) ISA: Compute embeddings and sample queries (two-stage pattern)
        isa_query_features = None
        query_masks_list = None
        embeddings_list = None
        current_epoch = input_dict.get("epoch", 0)
        if self.enable_isa and (self.embed_head is not None):
            # Compute embeddings (always, for discriminative loss during training)
            if self.fp32_losses:
                with torch.autocast(device_type="cuda", enabled=False):
                    embeddings = self.embed_head(feat.float())  # (N, 5)
            else:
                embeddings = self.embed_head(feat)  # (N, 5)
            embeddings_list, _ = self._make_feats_list(embeddings, input_dict, point_obj)
            
            # Two-stage: switch to ISA queries after prepare_epoch
            # At inference, always use ISA if enabled
            use_isa_queries = (not self.training) or (current_epoch >= self.isa_prepare_epoch)
            
            if use_isa_queries:
                # Build inst_list if training with GT
                inst_list = None
                if self.training and "instance" in input_dict:
                    sizes = self._offset_cum2sizes(input_dict["offset"])
                    inst_flat = input_dict["instance"].long()
                    inst_list = list(torch.split(inst_flat, sizes, dim=0))
                
                # FPS sampling in 5D embedding space + query_masks generation
                if inst_list is not None:
                    isa_query_features, query_masks_list, isa_anchor_coords = self._get_isa_queries(
                        feats_list, embeddings_list, tree_masks_list,
                        inst_list=inst_list, data_dict=input_dict
                    )
                else:
                    isa_query_features, isa_anchor_coords = self._get_isa_queries(
                        feats_list, embeddings_list, tree_masks_list, inst_list=None, data_dict=input_dict
                    )
        
        # 5) Decoder runs per-sample lists (semantic on all points, instance on trees only)
        dec_out = self.decoder(
            feats_list, 
            tree_masks=tree_masks_list,
            isa_query_features=isa_query_features,  # None during training (epoch < 700)
            debug_epoch=current_epoch if self.verbose_debug else None,
        )        
        if self.training:
            debug_snaps = dec_out.get("debug_inst_q_snapshots", None)
            debug_mask_mean = dec_out.get("debug_inst_mask_mean", None)
        # Add ISA anchor coords to output if available
        if self.enable_isa and isa_query_features is not None and isa_anchor_coords is not None:
            dec_out['isa_anchor_coords'] = isa_anchor_coords
        # semantic branch (legacy)
        query_masks: List[torch.Tensor] = dec_out.get("masks", None)   # List[(K, ni)]

        # instance branch (tree-only)
        inst_masks_list:  List[torch.Tensor] = dec_out.get("inst_masks", None)   # List[(Q, ni)]
        inst_logits_list: List[torch.Tensor] = dec_out.get("inst_logits", None)  # List[(Q, 2)]
        inst_scores_list: List[torch.Tensor] = dec_out.get("inst_scores", None)  # List[(Q, 1)] optional

        # for evaluator convenience (semantic logits at N×K)
        masks_cat = None
        if query_masks is not None:
            masks_cat = torch.cat(query_masks, dim=1).transpose(0, 1)  # (N, K)

        has_gt = ("segment" in input_dict)

        # ---------------- TRAIN or EVAL (with GT) ----------------
        if self.training or has_gt:
            total = torch.zeros((), device=seg_logits.device)
            out: Dict[str, torch.Tensor] = {}
            
            # 4) Per-point semantic head loss (CE/Lovasz…)
            if self.criteria is not None:
                seg_loss, seg_loss_dict = self.criteria(seg_logits, input_dict["segment"], return_dict=True)
                out["seg_loss"] = seg_loss
                total = total + seg_loss
                # Expose individual semantic losses (e.g., CrossEntropyLoss, LovaszLoss)
                for k, v in seg_loss_dict.items():
                    out[f"seg_{k}"] = v

            # 5) Targets split per sample
            sizes = self._offset_cum2sizes(input_dict["offset"])
            seg_flat = input_dict["segment"].long()
            assert seg_flat.numel() == sum(sizes), \
                f"segment len {seg_flat.numel()} != sum(offsets) {sum(sizes)}"
            seg_list = list(torch.split(seg_flat, sizes, dim=0))  # List[(ni,)]

            if self.verbose_debug and self.training and hasattr(self, "trainer"):
                debug_epochs = {
                    max(self.isa_prepare_epoch - 1, 0),
                    self.isa_prepare_epoch,
                    self.isa_prepare_epoch + 1,
                }
                last_epoch = getattr(self, "_debug_label_stats_epoch", None)
                if (current_epoch in debug_epochs) and (last_epoch != current_epoch):
                    self._debug_label_stats_epoch = current_epoch
                    msg_parts = [f"[LABEL-DBG] epoch={current_epoch}"]
                    for idx, seg_i in enumerate(seg_list):
                        uniq = torch.unique(seg_i).tolist()
                        msg_parts.append(f"s{idx}: uniq_seg={uniq}")
                    if tree_masks_list is not None:
                        for idx, m in enumerate(tree_masks_list):
                            msg_parts.append(f"s{idx}: tree_pts={int(m.sum())}/{int(m.numel())}")
                    if "instance" in input_dict:
                        inst_flat = input_dict["instance"].long()
                        inst_list_dbg = list(torch.split(inst_flat, sizes, dim=0))
                        for idx, inst_i in enumerate(inst_list_dbg):
                            inst_pos = inst_i[inst_i > 0]
                            n_inst = int(torch.unique(inst_pos).numel()) if inst_pos.numel() > 0 else 0
                            msg_parts.append(f"s{idx}: inst_count={n_inst}")
                    self.trainer.logger.info(" ".join(msg_parts))

            # Instance targets (if we have decoder instance outputs and GT instance)
            inst_targets = None
            inst_list = None
            if (inst_masks_list is not None) and (inst_logits_list is not None) and ("instance" in input_dict):
                inst_flat = input_dict["instance"].long()
                assert inst_flat.numel() == sum(sizes), \
                    f"instance len {inst_flat.numel()} != sum(offsets) {sum(sizes)}"
                inst_list = list(torch.split(inst_flat, sizes, dim=0))  # List[(ni,)]
                # Get ratio_inspoint from data pipeline (computed in CylinderCropSubsampling)
                ratio_inspoint = input_dict.get("ratio_inspoint", None)
                # DEBUG: confirm ratio_inspoint presence during cylinder runs
                if hasattr(self, "_ratio_dbg_counter"):
                    self._ratio_dbg_counter += 1
                else:
                    self._ratio_dbg_counter = 0
                if self.verbose_debug and self._ratio_dbg_counter % 200 == 0:
                    is_none = ratio_inspoint is None
                    has_numel = hasattr(ratio_inspoint, "numel")
                    numel = int(ratio_inspoint.numel()) if has_numel else None
                    print(f"[RATIO-DBG] ratio_inspoint is None={is_none}, numel={numel}")
                inst_targets = self._build_instance_targets(seg_list, inst_list, ratio_inspoint)

            # 6a) Semantic decoder losses - REMOVED (use seg_head for semantic, decoder for instance only)
            enable_decoder_losses = (not self.training) or (current_epoch >= self.isa_prepare_epoch)

            # 6b) Instance set criterion (Hungarian, tree-only)
            if enable_decoder_losses and (self.decoder_inst_criterion is not None) and \
               (inst_targets is not None) and \
               (inst_masks_list is not None) and (inst_logits_list is not None):
                crit_in = {"inst_masks": inst_masks_list, "inst_logits": inst_logits_list}
                if inst_scores_list is not None:
                    crit_in["inst_scores"] = inst_scores_list

                # Pass data_dict for conditional training + query_masks support
                data_dict_for_criterion = input_dict.copy()
                if query_masks_list is not None:
                    data_dict_for_criterion["query_masks_list"] = query_masks_list

                if self.fp32_losses:
                    crit_in = _to_float(crit_in)
                    if "aux_inst_outputs" in dec_out:
                        crit_in["aux_inst_outputs"] = _to_float(dec_out["aux_inst_outputs"])
                    with torch.autocast(device_type="cuda", enabled=False):
                        inst_loss_dict = self.decoder_inst_criterion(
                            crit_in, inst_targets, data_dict=data_dict_for_criterion
                        )
                else:
                    inst_loss_dict = self.decoder_inst_criterion(
                        crit_in, inst_targets, data_dict=data_dict_for_criterion
                    )
                inst_loss = sum(inst_loss_dict.values())
                out["inst_loss"] = inst_loss
                total = total + self.decoder_loss_weight * inst_loss

                # Expose individual instance loss components for wandb logging
                for k, v in inst_loss_dict.items():
                    out[f"inst_{k}"] = v.detach() if hasattr(v, 'detach') else v
            
            # 6c) Discriminative loss on instance embeddings (ISA embedding training)
            if self.enable_isa and self.isa_disc_loss and (embeddings_list is not None) and (inst_list is not None):

                
                clamp_after_epoch = int(self.isa_prepare_epoch * 0.5)
                disc_loss_fn = DiscriminativeLoss(
                    delta_var=0.5,   # pull points toward cluster centers
                    delta_dist=2.5,  # push cluster centers apart
                    alpha=1.0,       # variance loss weight
                    beta=1.0,        # distance loss weight
                    gamma=0.001,     # regularization weight (prevent drift)
                    clamp_max=10.0,
                    clamp_after_epoch=clamp_after_epoch,
                )
                
                disc_losses = []
                disc_components_accum = {"var_loss": [], "dist_loss": [], "reg_loss": []}
                for embed_i, instid_i in zip(embeddings_list, inst_list):
                    # Filter to valid instances (ignore background -1)
                    valid_mask = instid_i > 0
                    if valid_mask.sum() > 1:  # need at least 2 points
                        disc_loss = disc_loss_fn(
                            embed_i[valid_mask],    # (M, 5) embeddings
                            instid_i[valid_mask],   # (M,) instance IDs
                            epoch=input_dict.get("epoch", None),
                        )
                        disc_losses.append(disc_loss)
                        # Collect components
                        comps = disc_loss_fn.get_last_components()
                        for k, v in comps.items():
                            disc_components_accum[k].append(v)
                
                if disc_losses:
                    disc_loss_total = torch.stack(disc_losses).mean()
                    out["disc_loss"] = disc_loss_total
                    total = total + 1.0 * disc_loss_total  # weight=1.0 (FF3D standard)
                    # Expose individual discriminative loss components
                    for k, v_list in disc_components_accum.items():
                        if v_list:
                            out[f"disc_{k}"] = torch.stack(v_list).mean()

            out["loss"] = total

            if input_dict.get("return_embeddings", False):
                out["embeddings_list"] = embeddings_list
                out["instance_list"] = inst_list
                out["tree_masks_list"] = tree_masks_list

            if self.training:
                # TOP-LEVEL SCALARS ONLY
                return out
            else:
                # eval with GT: expose semantic logits for evaluator
                # out["seg_logits"] = masks_cat if masks_cat is not None else seg_logits
                out["seg_logits"] = seg_logits
                
                
                # Also include instance predictions so evaluators can compute
                # AP/PRF without needing a second forward pass. Reuse the
                # test-time logic but keep tensors on CPU as evaluators expect.
                if (inst_logits_list is not None) and (inst_masks_list is not None):
                    pred_logits = inst_logits_list[0]
                    pred_masks  = inst_masks_list[0]
                    scores      = inst_scores_list[0].sigmoid().squeeze(-1) if inst_scores_list else pred_logits.softmax(-1)[:, 1]
                    keep        = scores > 0.05

                    if keep.sum().item() == 0:
                        out.update({
                            "pred_classes": torch.zeros(0, dtype=torch.long).cpu(),
                            "pred_scores": torch.zeros(0, dtype=scores.dtype).cpu(),
                            "pred_masks": torch.zeros(0, pred_masks.size(1), dtype=torch.float32).cpu(),
                            "pred_masks_prob": torch.zeros(0, pred_masks.size(1), dtype=torch.float32).cpu(),
                        })
                        return out

                    soft_masks = pred_masks[keep].sigmoid().contiguous()
                    bin_masks  = (soft_masks > 0.5).float().contiguous()

                    # DEBUG: eval-time mask stats
                    import random
                    if self.verbose_debug and random.random() < 0.2:
                        print(f"[EVAL-MASK-DBG] shape: keep={keep.sum().item()}/{len(keep)}, mask_shape={soft_masks.shape}")
                        print(f"[EVAL-MASK-DBG] raw logits: mean={pred_masks[keep].mean().item():.3f}, min={pred_masks[keep].min().item():.3f}, max={pred_masks[keep].max().item():.3f}")
                        print(f"[EVAL-MASK-DBG] soft_masks: mean={soft_masks.mean().item():.3f}, near_0={((soft_masks < 0.01).float().mean().item())*100:.1f}%, near_1={((soft_masks > 0.99).float().mean().item())*100:.1f}%")
                        # Also show % of points above 0.5 threshold
                        pct_above_05 = (soft_masks > 0.5).float().mean().item() * 100
                        print(f"[EVAL-MASK-DBG] bin_masks: mean={bin_masks.mean().item():.4f} (sum per query: {bin_masks.sum(dim=1).mean().item():.1f} pts, pct>0.5: {pct_above_05:.1f}%)")

                    pred_cls = torch.ones(soft_masks.size(0), dtype=torch.long, device=soft_masks.device)

                    out.update({
                        "pred_classes": pred_cls.to("cpu"),
                        "pred_scores":  scores[keep].to("cpu"),
                        "pred_masks":   bin_masks.to("cpu"),
                        "pred_masks_prob": soft_masks.to("cpu"),
                    })
                return out

        # ---------------- TEST (no GT) ----------------
        # Always use seg_head output (not decoder masks) for semantic segmentation
        out = {"seg_logits": seg_logits}

        if input_dict.get("return_embeddings", False):
            out["embeddings_list"] = embeddings_list
            out["instance_list"] = None
            out["tree_masks_list"] = tree_masks_list

        if (inst_logits_list is not None) and (inst_masks_list is not None):
            pred_logits = inst_logits_list[0]                      # (Q, 2)
            pred_masks  = inst_masks_list[0]                       # (Q, N_vox)
            scores      = inst_scores_list[0].sigmoid().squeeze(-1) if inst_scores_list else pred_logits.softmax(-1)[:, 1]  # objectness scores
            keep        = scores > 0.05

            soft_masks = pred_masks[keep].sigmoid().contiguous()   # (P, N_vox)
            bin_masks  = (soft_masks > 0.5).float().contiguous()

            # class tensor: all ones (tree)
            pred_cls = torch.ones(soft_masks.size(0), dtype=torch.long, device=soft_masks.device)

            out.update({
                "pred_classes": pred_cls.to("cpu"),
                "pred_scores":  scores[keep].to("cpu"),
                "pred_masks":   bin_masks.to("cpu"),          # for AP evaluator
                "pred_masks_prob": soft_masks.to("cpu")       # for assignment/vis
            })
        
        # Add ISA anchor coords to output if available
        if self.enable_isa and 'isa_anchor_coords' in dec_out:
            out['isa_anchor_coords'] = dec_out['isa_anchor_coords']
        
        return out
