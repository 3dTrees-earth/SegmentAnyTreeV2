import torch, torch.nn as nn
import torch.nn.functional as F
import warnings
import os
import time
import random
from typing import List, Dict
from scipy.optimize import linear_sum_assignment

from .builder import LOSSES

try:
    from torchvision.ops.focal_loss import sigmoid_focal_loss
    _FOCAL_LOSS_SRC = "torchvision.ops.focal_loss.sigmoid_focal_loss"
except Exception:
    _FOCAL_LOSS_SRC = "local.sigmoid_focal_loss"
    def sigmoid_focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction="mean"):
        p = torch.sigmoid(inputs)
        ce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p*targets + (1-p)*(1-targets)
        loss = ce * ((1-p_t) ** gamma)
        if alpha >= 0:
            alpha_t = alpha*targets + (1-alpha)*(1-targets)
            loss = alpha_t * loss
        if reduction == "mean": return loss.mean()
        if reduction == "sum":  return loss.sum()
        return loss


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """Dice loss with +1 smoothing (FF3D-style).
    
    Args:
        inputs: (N, P) raw logits
        targets: (N, P) binary masks
    Returns:
        (N,) per-sample dice loss values
    """
    inputs = inputs.sigmoid()
    num = 2 * (inputs * targets).sum(dim=1)
    den = inputs.sum(dim=1) + targets.sum(dim=1)
    # +1 smoothing prevents instability when both masks are empty/sparse
    return 1 - (num + 1) / (den + 1)


def get_iou_with_crop(inputs: torch.Tensor, targets: torch.Tensor, ratio: torch.Tensor):
    """Crop-aware IoU: inflates GT mask size by 1/ratio to penalize partial instances.
    
    FF3D-style: For boundary-cropped instances, the model learns to output lower
    confidence scores proportional to the visible fraction of the instance.
    
    Args:
        inputs: (N, P) raw logits (pre-sigmoid)
        targets: (N, P) binary GT masks 
        ratio: (N,) visibility ratio per instance (0-1, where 1 = fully visible)
    
    Returns:
        (N,) IoU values, penalized for partial visibility
    """
    inputs = inputs.sigmoid()
    binarized = (inputs >= 0.5).float()
    targets = (targets > 0.5).float()
    intersection = (binarized * targets).sum(dim=-1)
    # Key: divide target count by ratio to get "full instance size"
    # This makes union larger for partial instances, reducing IoU
    union = targets.sum(dim=-1) / ratio.clamp(min=1e-6) + binarized.sum(dim=-1) - intersection
    return intersection / (union + 1e-6)


def get_soft_iou_with_crop(inputs: torch.Tensor, targets: torch.Tensor, ratio: torch.Tensor):
    """Soft crop-aware IoU using probabilities (no binarization).

    Args:
        inputs: (N, P) raw logits (pre-sigmoid)
        targets: (N, P) binary GT masks
        ratio: (N,) visibility ratio per instance (0-1, where 1 = fully visible)

    Returns:
        (N,) IoU values with soft predictions, penalized for partial visibility
    """
    probs = inputs.sigmoid()
    targets = (targets > 0.5).float()
    intersection = (probs * targets).sum(dim=-1)
    # Key: divide target count by ratio to get "full instance size"
    union = targets.sum(dim=-1) / ratio.clamp(min=1e-6) + probs.sum(dim=-1) - intersection
    return intersection / (union + 1e-6)


def get_iou(inputs: torch.Tensor, targets: torch.Tensor):
    """Binarized IoU (FF3D-style).
    
    Args:
        inputs: (N, P) raw logits (pre-sigmoid)
        targets: (N, P) binary GT masks
    
    Returns:
        (N,) IoU values
    """
    inputs = inputs.sigmoid()
    binarized = (inputs >= 0.5).float()
    targets = (targets > 0.5).float()
    intersection = (binarized * targets).sum(dim=-1)
    union = targets.sum(dim=-1) + binarized.sum(dim=-1) - intersection
    return intersection / (union + 1e-6)


def get_soft_iou(inputs: torch.Tensor, targets: torch.Tensor):
    """Soft IoU using probabilities (no binarization).

    Args:
        inputs: (N, P) raw logits (pre-sigmoid)
        targets: (N, P) binary GT masks

    Returns:
        (N,) IoU values
    """
    probs = inputs.sigmoid()
    targets = (targets > 0.5).float()
    intersection = (probs * targets).sum(dim=-1)
    union = targets.sum(dim=-1) + probs.sum(dim=-1) - intersection
    return intersection / (union + 1e-6)


@LOSSES.register_module()
class HungarianMatcher(nn.Module):
    """
    Tree-only matcher.
    Classification cost = negative tree probability, replicated for each GT instance.
    """
    def __init__(self, cost_cls=1.0, cost_dice=2.0, cost_focal=2.0):
        super().__init__()
        self.cost_cls, self.cost_dice, self.cost_focal = cost_cls, cost_dice, cost_focal

    @torch.no_grad()
    def forward(self, pred_logits: torch.Tensor, pred_masks: torch.Tensor,
                tgt_labels: torch.Tensor, tgt_masks: torch.Tensor, query_masks=None):
        """
        pred_logits: (Q, 2)  [no_object, tree]
        pred_masks:  (Q, N)
        tgt_labels:  (M,)    (ignored except for size; assumed all = 1/tree)
        tgt_masks:   (M, N) in {0,1}
        returns matched indices (q_idx, m_idx)
        """
        Q = pred_logits.shape[0]
        M = tgt_masks.shape[0]
        if M == 0:
            device = pred_logits.device
            return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

        # classification cost (higher P(tree) ⇒ lower cost)
        tree_prob = pred_logits.softmax(-1)[:, 1]                 # (Q,)
        cls_cost  = -tree_prob.unsqueeze(1).expand(Q, M)          # (Q, M)

        # mask costs
        pm = pred_masks.unsqueeze(1)                               # (Q,1,N)
        tm = tgt_masks.unsqueeze(0).float()                        # (1,M,N)

        dice_c  = []
        focal_c = []
        for j in range(M):
            dice_c.append(dice_loss(pm[:,0,:], tm[:,j,:]).unsqueeze(1))
            focal_c.append(sigmoid_focal_loss(pm[:,0,:], tm[:,j,:].expand_as(pm[:,0,:]), reduction="none").mean(dim=1, keepdim=True))
        dice_c  = torch.cat(dice_c,  dim=1)                        # (Q, M)
        focal_c = torch.cat(focal_c, dim=1)                        # (Q, M)

        C = self.cost_cls*cls_cost + self.cost_dice*dice_c + self.cost_focal*focal_c
        # Sanitize cost matrix: SciPy's linear_sum_assignment raises
        # ValueError if the matrix contains NaN or Inf. Replace any
        # invalid entries with a large finite cost and warn so the
        # caller can investigate the root cause (e.g. NaNs in preds).

        #TODO: change that - once it happens the model does not come back
        if not torch.isfinite(C).all():
            invalid_mask = ~torch.isfinite(C)
            finite_vals = C[torch.isfinite(C)]
            if finite_vals.numel() > 0:
                # pick a large cost slightly above the current finite max
                large_cost = float(finite_vals.max().item()) + 1e3
            else:
                # fallback if everything is invalid
                large_cost = 1e6
            warnings.warn(
                f"HungarianMatcher: cost matrix contains NaN/Inf; "
                f"replacing {int(invalid_mask.sum().item())} invalid entries with {large_cost}",
                RuntimeWarning,
            )
            # Save the original (possibly invalid) cost matrix and related
            # tensors for offline inspection. This helps debug where NaNs
            # or Infs are coming from (predictions, targets, or loss).
            try:
                save_dir = os.environ.get('POINTCEPT_PROBLEM_DIR', '/tmp/pointcept_invalids')
                os.makedirs(save_dir, exist_ok=True)
                ts = int(time.time() * 1000)
                rand = random.getrandbits(32)
                fname = f'hungarian_invalid_{ts}_{os.getpid()}_{rand}.pt'
                save_path = os.path.join(save_dir, fname)
                # original cost (may contain NaN/Inf)
                orig_C = C.detach().cpu().clone()
                # prepare a dict of tensors to save; move to CPU to avoid device issues
                save_dict = {
                    'orig_cost': orig_C,
                    'cls_cost': cls_cost.detach().cpu() if 'cls_cost' in locals() else None,
                    'dice_cost': dice_c.detach().cpu() if isinstance(dice_c, torch.Tensor) else None,
                    'focal_cost': focal_c.detach().cpu() if isinstance(focal_c, torch.Tensor) else None,
                    'pred_logits': pred_logits.detach().cpu() if 'pred_logits' in locals() else None,
                    'pred_masks': pred_masks.detach().cpu() if 'pred_masks' in locals() else None,
                    'tgt_masks': tgt_masks.detach().cpu() if 'tgt_masks' in locals() else None,
                    'invalid_mask': invalid_mask.detach().cpu(),
                }
                # Use torch.save for portability
                torch.save(save_dict, save_path)
                warnings.warn(f"HungarianMatcher: saved invalid-cost debug dump to {save_path}", RuntimeWarning)
            except Exception:
                # Never let debugging I/O raise during matching
                warnings.warn("HungarianMatcher: failed to save invalid-cost debug dump", RuntimeWarning)

            C = C.clone()
            C[invalid_mask] = large_cost
            # Additionally write a simple human-readable .txt summary
            try:
                txt_name = fname.replace('.pt', '.txt')
                txt_path = os.path.join(save_dir, txt_name)
                with open(txt_path, 'w') as f:
                    f.write(f"Hungarian invalid-cost debug dump\n")
                    f.write(f"timestamp_ms: {ts}\n")
                    f.write(f"pid: {os.getpid()}\n")
                    f.write(f"file: {save_path}\n")
                    f.write(f"num_invalid_entries: {int(invalid_mask.sum().item())}\n")
                    f.write(f"large_cost_used: {large_cost}\n\n")

                    def safe_stats(tensor, name):
                        if tensor is None:
                            f.write(f"{name}: None\n")
                            return
                        try:
                            t = tensor
                            f.write(f"{name} shape: {tuple(t.shape)}\n")
                            f.write(f"{name} finite_count: {int(torch.isfinite(t).sum().item())} / {t.numel()}\n")
                            if t.numel() <= 100:
                                f.write(f"{name} values:\n{t}\n")
                            else:
                                flat = t.view(-1)
                                # show a few examples
                                idxs = torch.where(~torch.isfinite(flat))[0][:10]
                                f.write(f"{name} sample_invalid_indices (flat): {idxs.tolist()}\n")
                                finite = flat[torch.isfinite(flat)]
                                if finite.numel() > 0:
                                    f.write(f"{name} finite_min/max/mean: {finite.min().item()}/{finite.max().item()}/{finite.mean().item()}\n")
                        except Exception as e:
                            f.write(f"{name}: failed to summarize: {e}\n")

                    safe_stats(orig_C, 'orig_cost')
                    safe_stats(save_dict.get('cls_cost'), 'cls_cost')
                    safe_stats(save_dict.get('dice_cost'), 'dice_cost')
                    safe_stats(save_dict.get('focal_cost'), 'focal_cost')
                    safe_stats(save_dict.get('pred_logits'), 'pred_logits')
                    safe_stats(save_dict.get('pred_masks'), 'pred_masks')
                    safe_stats(save_dict.get('tgt_masks'), 'tgt_masks')
                warnings.warn(f"HungarianMatcher: wrote human-readable debug summary to {txt_path}", RuntimeWarning)
            except Exception:
                warnings.warn("HungarianMatcher: failed to write human-readable debug summary", RuntimeWarning)

        # Convert to numpy array for SciPy
        r, c = linear_sum_assignment(C.detach().cpu().numpy())
        device = pred_logits.device
        return torch.as_tensor(r, dtype=torch.long, device=device), torch.as_tensor(c, dtype=torch.long, device=device)


@LOSSES.register_module()
class One2ManyMatcher(nn.Module):
    """
    One-to-many matcher using precomputed query_masks.
    No cost computation - direct lookup from query-to-GT mapping.
    
    Key difference from Hungarian:
    - Hungarian: Solves assignment problem via costs (one-to-one)
    - One2Many: Uses precomputed assignments (many queries → one GT)
    """
    def __init__(self):
        super().__init__()
        self.verbose_debug = False

    @torch.no_grad()
    def forward(self, pred_logits, pred_masks, tgt_labels, tgt_masks, query_masks=None):
        """
        Args:
            pred_logits: (Q, 2) - predicted [no_object, tree] logits
            pred_masks: (Q, N) - predicted instance masks
            tgt_labels: (M,) - GT labels (ignored, assumed all trees)
            tgt_masks: (M, N) - GT instance masks
            query_masks: (Q, M) - boolean matrix, True where query q matches GT m
        
        Returns:
            query_ids: (K,) - matched query indices only
            gt_ids: (K,) - corresponding GT indices (no -1 values)
        """
        Q = pred_logits.shape[0]
        M = tgt_masks.shape[0]
        device = pred_logits.device
        
        # DEBUG: Print shapes
        import random
        debug_print = self.verbose_debug and random.random() < 0.01
        if debug_print:
            print(f"[O2M-DBG] Q={Q}, M={M}, query_masks={'None' if query_masks is None else query_masks.shape}")
        
        # If no GTs or no query_masks provided, return empty matching
        if M == 0 or query_masks is None:
            if debug_print:
                print(f"[O2M-DBG] EMPTY: M=0 or query_masks=None")
            return (torch.empty(0, dtype=torch.long, device=device),
                    torch.empty(0, dtype=torch.long, device=device))
        
        # Find queries with at least one GT match
        matched_queries = torch.any(query_masks, dim=1)  # (Q,) bool
        n_matched = matched_queries.sum().item()
        
        if debug_print:
            print(f"[O2M-DBG] matched_queries={n_matched}/{Q}")
        
        if not matched_queries.any():
            if debug_print:
                print(f"[O2M-DBG] NO MATCHES - returning empty")
            return (torch.empty(0, dtype=torch.long, device=device),
                    torch.empty(0, dtype=torch.long, device=device))
        
        # Get indices of matched queries ONLY
        query_ids = torch.where(matched_queries)[0]  # (K,) matched query indices
        
        # For each matched query, get the GT index
        gt_ids = torch.argmax(query_masks[matched_queries].float(), dim=1)  # (K,)
        
        if debug_print:
            print(f"[O2M-DBG] Returning {len(query_ids)} matches, gt_ids unique: {torch.unique(gt_ids).tolist()}")
            # Log the per-query GT assignment for debugging (sampled ~1% of batches)
            print(f"[O2M-DBG] query_ids: {query_ids.tolist()}")
            print(f"[O2M-DBG] gt_ids: {gt_ids.tolist()}")
        
        return query_ids, gt_ids


@LOSSES.register_module()
class InstanceSetCriterion(nn.Module):
    """
    Expects model outputs of the NEW keys (lists per batch):
      outputs["inst_logits"]: List[(Q, 2)]   # [no_object, tree]
      outputs["inst_masks"]:  List[(Q, N)]
      outputs["aux_inst_outputs"]: List[List[dict]]  # auxiliary outputs from intermediate layers
    And targets: List[{'labels': (M,), 'masks': (M, N)}] with labels==1 for all M (trees).
    """
    def __init__(
        self,
        matcher,
        loss_weights=None,
        aux_loss_weight=0.5,
        score_pos_weight: float = 2.5,
        score_unmatched_iou_scale: float = 0.25,
        score_unmatched_iou_floor: float = 0.05,
        score_pos_threshold: float = 1e-6,
        require_query_masks: bool = True,
        checkpoint_losses: bool = False,  # SegmentAnyTreeV2: recompute per-layer loss intermediates in backward (saves (Q,N) tensors)
        score_target: str = "soft_iou",   # SegmentAnyTreeV2 T1: 'binary_iou' regresses the IoU of the binarised mask
        score_impurity_weight: float = 0.0,  # SegmentAnyTreeV2 A1: target = IoU_best - w * (mask fraction on other GT trees)
    ):
        super().__init__()
        # Review ablation switch. The archived recipe (True) skips the instance loss when no ISA query masks
        # exist; False lets matchers that do not use seed masks (HungarianMatcher) train learned queries.
        self.require_query_masks = bool(require_query_masks)
        self.checkpoint_losses = bool(checkpoint_losses)
        assert score_target in ('soft_iou', 'binary_iou')
        self.score_target = score_target
        self.score_impurity_weight = float(score_impurity_weight)
        # If matcher is a dict, instantiate it using the LOSSES registry
        self.matcher = LOSSES.build(matcher) if isinstance(matcher, dict) else matcher
        self.loss_w = loss_weights or {"loss_cls":1.0, "loss_dice":2.0, "loss_focal":2.0}
        self.aux_loss_weight = aux_loss_weight  # weight for intermediate layers
        self.score_pos_weight = float(score_pos_weight)
        self.score_unmatched_iou_scale = float(score_unmatched_iou_scale)
        self.score_unmatched_iou_floor = float(score_unmatched_iou_floor)
        self.score_pos_threshold = float(score_pos_threshold)
        self.verbose_debug = False

    def _compute_loss_single(self, pred_logits, pred_masks, pred_scores, tgt, query_masks=None, debug_epoch=None):
        if self.checkpoint_losses and torch.is_grad_enabled() and pred_masks.requires_grad:
            from torch.utils.checkpoint import checkpoint
            masks = tgt["masks"]
            labels = tgt["labels"]
            scores_in = pred_scores if pred_scores is not None else pred_logits.new_zeros(0)

            def fn(pl, pm, ps, m, lab):
                t = {"labels": lab, "masks": m}
                return self._compute_loss_single_impl(pl, pm, ps if ps.numel() else None, t, query_masks=query_masks, debug_epoch=debug_epoch)
            return checkpoint(fn, pred_logits, pred_masks, scores_in, masks, labels, use_reentrant=False)
        return self._compute_loss_single_impl(pred_logits, pred_masks, pred_scores, tgt, query_masks=query_masks, debug_epoch=debug_epoch)

    def _compute_loss_single_impl(self, pred_logits, pred_masks, pred_scores, tgt, query_masks=None, debug_epoch=None):
        """Helper to compute loss for one sample (reusable for main + aux).
        
        FF3D-style: Compute dice/focal loss for ALL queries:
        - Matched queries get their GT mask as target
        - Unmatched queries get zeros as target (learn to predict empty)
        """
        labels = tgt["labels"]
        masks = tgt["masks"].float()
        Q = pred_logits.size(0)
        N = pred_masks.size(1)
        device = pred_logits.device
        
        q_ind, m_ind = self.matcher(pred_logits, pred_masks, labels, masks, query_masks=query_masks)

        if self.verbose_debug and debug_epoch is not None:
            debug_epochs = {debug_epoch - 1, debug_epoch, debug_epoch + 1}
            last_epoch = getattr(self, "_debug_dice_stats_epoch", None)
            if debug_epoch in debug_epochs and last_epoch != debug_epoch:
                self._debug_dice_stats_epoch = debug_epoch
                with torch.no_grad():
                    m_count = int(masks.shape[0])
                    nonempty = int((masks.sum(dim=1) > 0).sum().item()) if m_count > 0 else 0
                    total_pts = int(masks.sum().item()) if m_count > 0 else 0
                    avg_frac = float(masks.mean().item()) if m_count > 0 else 0.0
                    print(
                        f"[DICE-DBG] epoch={debug_epoch} Q={Q} M={m_count} "
                        f"nonempty_gt={nonempty} gt_pts={total_pts} gt_frac={avg_frac:.6f} "
                        f"matched={len(q_ind)}"
                    )
        
        # DEBUG: Print matching results
        import random
        debug_print = self.verbose_debug and random.random() < 0.01
        if debug_print:
            print(f"[LOSS-DBG] Q={Q}, N={N}, M={masks.shape[0]}, matched={len(q_ind)}")
            if len(m_ind) > 0:
                print(f"[LOSS-DBG] m_ind range: [{m_ind.min().item()}, {m_ind.max().item()}]")
            print(f"[LOSS-DBG] pred_masks requires_grad={pred_masks.requires_grad}, is_leaf={pred_masks.is_leaf}")
        
        # Classification loss
        tgt_full = torch.zeros((Q,), dtype=torch.long, device=device)
        if len(q_ind) > 0:
            tgt_full[q_ind] = 1
        loss_cls = F.cross_entropy(pred_logits, tgt_full)
        
        # FF3D-style: Compute mask losses for ALL queries
        # Build target masks: zeros for negatives, GT for positives
        tgt_masks_all = torch.zeros((Q, N), device=device)
        if len(q_ind) > 0:
            tgt_masks_all[q_ind] = masks[m_ind]
        
        # Dice loss on all queries
        dice_vals = dice_loss(pred_masks, tgt_masks_all)
        loss_dice = dice_vals.mean()
        
        # DEBUG: Check gradient flow and mask predictions
        import random
        if self.verbose_debug and random.random() < 0.01:
            with torch.no_grad():
                sig_pred = pred_masks.sigmoid()
                # Check predictions for matched vs unmatched queries
                if len(q_ind) > 0:
                    matched_preds = sig_pred[q_ind]
                    matched_tgts = tgt_masks_all[q_ind]
                    matched_logits = pred_masks[q_ind]  # raw logits
                    print(f"[GRD-DBG] matched pred sigmoid: mean={matched_preds.mean().item():.3f}, std={matched_preds.std().item():.4f}")
                    print(f"[GRD-DBG] matched pred LOGITS: mean={matched_logits.mean().item():.3f}, min={matched_logits.min().item():.3f}, max={matched_logits.max().item():.3f}")
                    # Logits at GT=1 points vs GT=0 points
                    gt1_mask = matched_tgts > 0.5  # (Q, N) bool where GT=1
                    gt0_mask = ~gt1_mask
                    if gt1_mask.any():
                        logits_at_gt1 = matched_logits[gt1_mask]
                        print(f"[GRD-DBG] logits @ GT=1 pts: mean={logits_at_gt1.mean().item():.3f}, min={logits_at_gt1.min().item():.3f}, max={logits_at_gt1.max().item():.3f}")
                    if gt0_mask.any():
                        logits_at_gt0 = matched_logits[gt0_mask]
                        print(f"[GRD-DBG] logits @ GT=0 pts: mean={logits_at_gt0.mean().item():.3f}, min={logits_at_gt0.min().item():.3f}, max={logits_at_gt0.max().item():.3f}")
                    print(f"[GRD-DBG] matched tgt: mean={matched_tgts.mean().item():.3f}, nonzero={matched_tgts.sum().item():.0f}")
                    # Per-query dice
                    per_q_dice = dice_vals[q_ind]
                    print(f"[GRD-DBG] matched dice: min={per_q_dice.min().item():.3f}, max={per_q_dice.max().item():.3f}, mean={per_q_dice.mean().item():.3f}")
                    
                    # NEW: Per-query mask coverage analysis
                    binarized = (matched_preds >= 0.5).float()  # (M, N) after sigmoid
                    for qi in range(len(q_ind)):
                        pred_1s = binarized[qi].sum().item()
                        tgt_1s = matched_tgts[qi].sum().item()
                        inter = (binarized[qi] * matched_tgts[qi]).sum().item()
                        union = pred_1s + tgt_1s - inter
                        iou_qi = inter / max(union, 1.0)
                        print(f"[PER-Q-DBG] Q{qi}: pred_1s={pred_1s:.0f} tgt_1s={tgt_1s:.0f} inter={inter:.0f} union={union:.0f} IoU={iou_qi:.4f}")
                    
                    # NEW: Inter-query overlap analysis (do queries predict same or different points?)
                    if len(q_ind) > 1:
                        inter_ious = []
                        for i in range(len(q_ind)):
                            for j in range(i+1, len(q_ind)):
                                inter_ij = (binarized[i] * binarized[j]).sum().item()
                                union_ij = binarized[i].sum().item() + binarized[j].sum().item() - inter_ij
                                iou_ij = inter_ij / max(union_ij, 1.0)
                                inter_ious.append(iou_ij)
                        mean_inter_iou = sum(inter_ious) / len(inter_ious)
                        print(f"[INTER-Q-DBG] Mean inter-query IoU: {mean_inter_iou:.4f} (if ~1.0, all queries predict same mask; if ~0.0, distinct masks)")
                        
                # Check if predictions are saturated (near 0 or 1)
                near_zero = (sig_pred < 0.01).float().mean().item()
                near_one = (sig_pred > 0.99).float().mean().item()
                pct_above_05 = (sig_pred >= 0.5).float().mean().item()
                print(f"[GRD-DBG] pred near 0: {near_zero*100:.1f}%, near 1: {near_one*100:.1f}%, pct>=0.5: {pct_above_05*100:.1f}%")
        
        # Focal loss on all queries
        loss_focal = sigmoid_focal_loss(pred_masks, tgt_masks_all, reduction="mean")
        
        # DEBUG: Check focal loss computation in detail
        import random
        if self.verbose_debug and random.random() < 0.01:
            with torch.no_grad():
                # Manual focal loss computation for verification
                p = pred_masks.sigmoid()
                ce = F.binary_cross_entropy_with_logits(pred_masks, tgt_masks_all, reduction="none")
                p_t = p * tgt_masks_all + (1 - p) * (1 - tgt_masks_all)
                alpha = 0.25
                gamma = 2.0
                focal_raw = ce * ((1 - p_t) ** gamma)
                alpha_t = alpha * tgt_masks_all + (1 - alpha) * (1 - tgt_masks_all)
                focal_final = (alpha_t * focal_raw).mean()
                print(f"[FOCAL-DBG] computed focal={focal_final.item():.4f}, reported={loss_focal.item():.4f}")
                print(f"[FOCAL-DBG] p mean={p.mean().item():.3f}, ce mean={ce.mean().item():.4f}")
                print(f"[FOCAL-DBG] (1-p_t)^gamma mean={((1-p_t)**gamma).mean().item():.4f}")
                # Check for matched queries only
                if len(q_ind) > 0:
                    focal_matched = (alpha_t[q_ind] * focal_raw[q_ind]).mean()
                    print(f"[FOCAL-DBG] focal for MATCHED queries only: {focal_matched.item():.4f}")
                    # Check if predictions changed between iterations
                    pred_range = pred_masks.max().item() - pred_masks.min().item()
                    print(f"[FOCAL-DBG] pred_masks range: [{pred_masks.min().item():.2f}, {pred_masks.max().item():.2f}], spread={pred_range:.2f}")
        
        # Score loss (hybrid target):
        # - matched queries: IoU to assigned GT
        # - unmatched queries: scaled best IoU to any GT (with floor)
        # Then optimize weighted regression so negatives do not dominate.
        if hasattr(self, '_score_dbg_counter'):
            self._score_dbg_counter += 1
        else:
            self._score_dbg_counter = 0
        if self.verbose_debug and self._score_dbg_counter % 4 == 0:  # Every 4 batches (debug)
            print(
                f"[SCORE-TGT-DBG] enter score block: pred_scores_none={pred_scores is None} "
                f"matched={len(q_ind)}"
            )

        loss_score = torch.tensor(0.0, device=device)
        if pred_scores is not None:
            # All queries participate
            pred_score_all = pred_scores.squeeze(-1).sigmoid()  # (Q,) probability space
            tgt_score_all = torch.zeros_like(pred_score_all)
            all_ious = None

            # Paper (Eq. 6): target = best IoU over all GTs, or 0 if no GT overlaps.
            with torch.no_grad():
                M = masks.shape[0]
                if M > 0:
                    # SegmentAnyTreeV2: one (Q,N)x(N,M) product instead of M separate (Q,N) passes; same soft/binary IoU.
                    p = pred_masks.detach().float().sigmoid()
                    if self.score_target == 'binary_iou':
                        p = (p >= 0.5).float()
                    g = (masks > 0.5).float()                     # (M, N)
                    inter = p @ g.t()                             # (Q, M)
                    union = g.sum(-1)[None, :] + p.sum(-1)[:, None] - inter
                    all_ious = inter / (union + 1e-6)
                    tgt_score_all = all_ious.max(dim=1).values.clamp(0.0, 1.0)
                    if self.score_impurity_weight > 0:
                        # Absorber penalty: a mask covering tree A plus neighbour B keeps a high IoU with A; subtract
                        # w x (mask mass on GT trees other than its best match) / (mask mass). GT masks are disjoint.
                        inter_best = inter.gather(1, all_ious.argmax(dim=1, keepdim=True)).squeeze(1)
                        other = (inter.sum(dim=1) - inter_best) / (p.sum(dim=-1) + 1e-6)
                        tgt_score_all = (tgt_score_all - self.score_impurity_weight * other).clamp(0.0, 1.0)

            # Track per-batch score stds and low-variance fraction
            if hasattr(self, "_score_std_total"):
                self._score_std_total += 1
            else:
                self._score_std_total = 1
            if hasattr(self, "_score_std_low"):
                pass
            else:
                self._score_std_low = 0
            std_eps = 1e-4
            with torch.no_grad():
                pred_std = pred_score_all.std()
                tgt_std = tgt_score_all.std()
                if pred_std.item() < std_eps or tgt_std.item() < std_eps:
                    self._score_std_low += 1
            
            # DEBUG: Log score target and prediction stats
            if self.verbose_debug and self._score_dbg_counter % 4 == 0:  # Every 4 batches (debug)
                n_total = len(pred_score_all)
                n_matched = len(q_ind)
                n_neg = n_total - n_matched
                print(
                    f"[SCORE-TGT-DBG] ALL preds: min={pred_score_all.min():.4f} "
                    f"max={pred_score_all.max():.4f} mean={pred_score_all.mean():.4f}"
                )
                print(
                    f"[SCORE-TGT-DBG] ALL tgts:  min={tgt_score_all.min():.4f} "
                    f"max={tgt_score_all.max():.4f} mean={tgt_score_all.mean():.4f}"
                )
                with torch.no_grad():
                    low_frac = self._score_std_low / max(self._score_std_total, 1)
                    print(
                        f"[SCORE-TGT-DBG] stds: pred={pred_std.item():.6f} tgt={tgt_std.item():.6f} "
                        f"low_var_frac={low_frac:.3f} eps={std_eps}"
                    )
                if n_matched > 0:
                    tgt_matched = tgt_score_all[q_ind]
                    pred_matched = pred_score_all[q_ind]
                    print(f"[SCORE-TGT-DBG] queries: {n_total} (matched={n_matched}, neg={n_neg})")
                    print(f"[SCORE-TGT-DBG] MATCHED targets: min={tgt_matched.min():.4f} max={tgt_matched.max():.4f} mean={tgt_matched.mean():.4f}")
                    print(f"[SCORE-TGT-DBG] MATCHED preds:   min={pred_matched.min():.4f} max={pred_matched.max():.4f} mean={pred_matched.mean():.4f}")
                    # IoU histogram for matched queries (detect collapse near 0)
                    if n_matched > 0:
                        bins = torch.tensor([0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], device=tgt_matched.device)
                        hist = torch.histc(tgt_matched.clamp(0.0, 1.0), bins=bins.numel() - 1, min=0.0, max=1.0)
                        hist = hist.to(dtype=torch.long).cpu().tolist()
                        print(f"[SCORE-TGT-DBG] IoU hist bins={bins.cpu().tolist()} counts={hist}")
                    if n_matched > 1:
                        # Pearson correlation (calibration + linear correlation)
                        pred_centered = pred_matched - pred_matched.mean()
                        tgt_centered = tgt_matched - tgt_matched.mean()
                        denom = pred_centered.std() * tgt_centered.std()
                        if denom > 0:
                            corr = (pred_centered * tgt_centered).mean() / denom
                            print(f"[SCORE-TGT-DBG] MATCHED corr: {corr.item():.4f}")
                        else:
                            print("[SCORE-TGT-DBG] MATCHED corr: n/a (zero std)")
                        # Spearman rank correlation (ranking quality)
                        pred_rank = torch.argsort(torch.argsort(pred_matched))
                        tgt_rank = torch.argsort(torch.argsort(tgt_matched))
                        pred_rank = pred_rank.float() - pred_rank.float().mean()
                        tgt_rank = tgt_rank.float() - tgt_rank.float().mean()
                        rank_denom = pred_rank.std() * tgt_rank.std()
                        if rank_denom > 0:
                            rank_corr = (pred_rank * tgt_rank).mean() / rank_denom
                            print(f"[SCORE-TGT-DBG] MATCHED spearman: {rank_corr.item():.4f}")
                        else:
                            print("[SCORE-TGT-DBG] MATCHED spearman: n/a (zero std)")
                else:
                    print(f"[SCORE-TGT-DBG] queries: {n_total} (matched=0, neg={n_neg})")
            
            # Plain MSE (paper Eq. 6)
            loss_score = ((pred_score_all - tgt_score_all) ** 2).mean()
        
        return loss_cls, loss_dice, loss_focal, loss_score

    def forward(self, outputs: Dict[str, List[torch.Tensor]], targets: List[Dict[str, torch.Tensor]], data_dict=None):
        B = len(targets)
        
        # Extract query_masks if available
        query_masks_list = None
        debug_epoch = None
        if data_dict is not None:
            query_masks_list = data_dict.get("query_masks_list", None)
            debug_epoch = data_dict.get("epoch", None)
        
        # If no query_masks, skip instance loss (Phase 1: epoch < isa_prepare_epoch)
        if query_masks_list is None and not self.require_query_masks:
            query_masks_list = [None] * B
        if query_masks_list is None:
            if hasattr(self, "_skip_inst_dbg_counter"):
                self._skip_inst_dbg_counter += 1
            else:
                self._skip_inst_dbg_counter = 0

            if self.verbose_debug and self._skip_inst_dbg_counter % 4 == 0:
                print(
                    f"[SCORE-TGT-DBG] skip instance loss: query_masks_list=None epoch={debug_epoch}"
                )
            device = outputs["inst_logits"][0].device if len(outputs["inst_logits"]) > 0 else "cpu"
            return {
                "loss_cls": torch.tensor(0.0, device=device),
                "loss_dice": torch.tensor(0.0, device=device),
                "loss_focal": torch.tensor(0.0, device=device),
                "loss_score": torch.tensor(0.0, device=device),
            }
        
        has_scores = "inst_scores" in outputs and outputs["inst_scores"] is not None
        has_aux = "aux_inst_outputs" in outputs and outputs["aux_inst_outputs"] is not None
        
        # Main losses
        L_cls = L_dice = L_focal = L_score = 0.0
        inst_logits_iter = outputs["inst_logits"]
        inst_masks_iter = outputs["inst_masks"]
        inst_scores_iter = outputs["inst_scores"] if has_scores else [None] * B

        for i, (pred_logits, pred_masks, pred_scores, tgt) in enumerate(zip(
            inst_logits_iter, inst_masks_iter, inst_scores_iter, targets
        )):
            qmask = query_masks_list[i] if i < len(query_masks_list) else None
            cls, dice, focal, score = self._compute_loss_single(
                pred_logits,
                pred_masks,
                pred_scores,
                tgt,
                query_masks=qmask,
                debug_epoch=debug_epoch,
            )
            L_cls += cls
            L_dice += dice
            L_focal += focal
            L_score += score
        
        norm = max(B, 1)
        losses = {
            "loss_cls": self.loss_w["loss_cls"] * (L_cls / norm),
            "loss_dice": self.loss_w["loss_dice"] * (L_dice / norm),
            "loss_focal": self.loss_w["loss_focal"] * (L_focal / norm),
        }
        if has_scores and "loss_score" in self.loss_w:
            losses["loss_score"] = self.loss_w["loss_score"] * (L_score / norm)
        
        # Auxiliary losses (intermediate decoder layers)
        # iter_matcher behavior:
        #   False (default): reuse same query_masks for all layers (consistent assignment)
        #   True: re-run matching per layer (not implemented - would need fallback matcher)
        if has_aux:
            aux_outputs_per_sample = outputs["aux_inst_outputs"]  # List[List[dict]]
            num_aux_layers = len(aux_outputs_per_sample[0]) if aux_outputs_per_sample else 0
            
            for layer_idx in range(num_aux_layers):
                L_aux_cls = L_aux_dice = L_aux_focal = L_aux_score = 0.0
                
                for sample_idx, tgt in enumerate(targets):
                    aux_layer = aux_outputs_per_sample[sample_idx][layer_idx]
                    aux_logits = aux_layer["inst_logits"]
                    aux_masks = aux_layer["inst_masks"]
                    
                    # Pass query_masks to auxiliary layers (FF3D iter_matcher=False style)
                    qmask = query_masks_list[sample_idx] if query_masks_list and sample_idx < len(query_masks_list) else None
                    aux_scores = aux_layer.get("inst_scores", None)
                    cls, dice, focal, score = self._compute_loss_single(
                        aux_logits,
                        aux_masks,
                        aux_scores,
                        tgt,
                        query_masks=qmask,
                        debug_epoch=debug_epoch,
                    )
                    L_aux_cls += cls
                    L_aux_dice += dice
                    L_aux_focal += focal
                    L_aux_score += score
                
                # Add weighted auxiliary losses
                losses[f"loss_cls_aux_{layer_idx}"] = self.aux_loss_weight * self.loss_w["loss_cls"] * (L_aux_cls / norm)
                losses[f"loss_dice_aux_{layer_idx}"] = self.aux_loss_weight * self.loss_w["loss_dice"] * (L_aux_dice / norm)
                losses[f"loss_focal_aux_{layer_idx}"] = self.aux_loss_weight * self.loss_w["loss_focal"] * (L_aux_focal / norm)
                if "loss_score" in self.loss_w:
                    losses[f"loss_score_aux_{layer_idx}"] = self.aux_loss_weight * self.loss_w["loss_score"] * (L_aux_score / norm)
        
        return losses

