"""
Evaluate Hook (memory-friendly)

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Edits: memory usage improvements, mask stripping, inference_mode.
"""


import numpy as np
import wandb
import torch
import torch.distributed as dist
import pointops
from uuid import uuid4

# Memory logging
import os
import shutil
import csv
import psutil

import pointcept.utils.comm as comm
from pointcept.utils.misc import intersection_and_union_gpu

from .default import HookBase
from .builder import HOOKS


@HOOKS.register_module()
class ClsEvaluator(HookBase):
    def after_epoch(self):
        if self.trainer.cfg.evaluate and ((self.trainer.epoch + 1) % self.trainer.cfg.eval_epoch == 0):
            self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()
        for i, input_dict in enumerate(self.trainer.val_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.trainer.model(input_dict)
            output = output_dict["cls_logits"]
            loss = output_dict["loss"]
            pred = output.max(1)[1]
            label = input_dict["category"]
            intersection, union, target = intersection_and_union_gpu(
                pred,
                label,
                self.trainer.cfg.data.num_classes,
                self.trainer.cfg.data.ignore_index,
            )
            if comm.get_world_size() > 1:
                dist.all_reduce(intersection), dist.all_reduce(union), dist.all_reduce(
                    target
                )
            intersection, union, target = (
                intersection.cpu().numpy(),
                union.cpu().numpy(),
                target.cpu().numpy(),
            )
            # Here there is no need to sync since sync happened in dist.all_reduce
            self.trainer.storage.put_scalar("val_intersection", intersection)
            self.trainer.storage.put_scalar("val_union", union)
            self.trainer.storage.put_scalar("val_target", target)
            self.trainer.storage.put_scalar("val_loss", loss.item())
            self.trainer.logger.info(
                "Test: [{iter}/{max_iter}] "
                "Loss {loss:.4f} ".format(
                    iter=i + 1, max_iter=len(self.trainer.val_loader), loss=loss.item()
                )
            )
        loss_avg = self.trainer.storage.history("val_loss").avg
        intersection = self.trainer.storage.history("val_intersection").total
        union = self.trainer.storage.history("val_union").total
        target = self.trainer.storage.history("val_target").total
        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        m_iou = np.mean(iou_class)
        m_acc = np.mean(acc_class)
        all_acc = sum(intersection) / (sum(target) + 1e-10)
        self.trainer.logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                m_iou, m_acc, all_acc
            )
        )
        for i in range(self.trainer.cfg.data.num_classes):
            self.trainer.logger.info(
                "Class_{idx}-{name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                    idx=i,
                    name=self.trainer.cfg.data.names[i],
                    iou=iou_class[i],
                    accuracy=acc_class[i],
                )
            )
        current_epoch = self.trainer.epoch + 1
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg, current_epoch)
            self.trainer.writer.add_scalar("val/mIoU", m_iou, current_epoch)
            self.trainer.writer.add_scalar("val/mAcc", m_acc, current_epoch)
            self.trainer.writer.add_scalar("val/allAcc", all_acc, current_epoch)
            if self.trainer.cfg.enable_wandb:
                wandb.log(
                    {
                        "Epoch": current_epoch,
                        "val/loss": loss_avg,
                        "val/mIoU": m_iou,
                        "val/mAcc": m_acc,
                        "val/allAcc": all_acc,
                    },
                    step=wandb.run.step,
                )
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = all_acc
        self.trainer.comm_info["current_metric_name"] = "allAcc"

    def after_train(self):
        self.trainer.logger.info(f"Best {'allAcc'}: {self.trainer.best_metric_value:.4f}")


@HOOKS.register_module()
class SemSegEvaluator(HookBase):
    def __init__(self, write_cls_iou=False):
        self.write_cls_iou = write_cls_iou

    def before_train(self):
        if self.trainer.writer is not None and self.trainer.cfg.enable_wandb:
            wandb.define_metric("val/*", step_metric="Epoch")

    def after_epoch(self):
        if self.trainer.cfg.evaluate and ((self.trainer.epoch + 1) % self.trainer.cfg.eval_epoch == 0):
            self.eval()

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()
        with torch.inference_mode():
            for i, input_dict in enumerate(self.trainer.val_loader):
                for k, v in list(input_dict.items()):
                    if isinstance(v, torch.Tensor):
                        input_dict[k] = v.cuda(non_blocking=True)

                output_dict = self.trainer.model(input_dict)
                output = output_dict["seg_logits"]
                loss = output_dict["loss"]

                pred = output.max(1)[1]
                segment = input_dict["segment"]
                if "inverse" in input_dict:
                    assert "origin_segment" in input_dict
                    pred = pred[input_dict["inverse"]]
                    segment = input_dict["origin_segment"]

                intersection, union, target = intersection_and_union_gpu(
                    pred, segment, self.trainer.cfg.data.num_classes, self.trainer.cfg.data.ignore_index
                )
                if comm.get_world_size() > 1:
                    dist.all_reduce(intersection); dist.all_reduce(union); dist.all_reduce(target)

                intersection = intersection.cpu().numpy()
                union = union.cpu().numpy()
                target = target.cpu().numpy()

                self.trainer.storage.put_scalar("val_intersection", intersection)
                self.trainer.storage.put_scalar("val_union", union)
                self.trainer.storage.put_scalar("val_target", target)
                self.trainer.storage.put_scalar("val_loss", loss.item())

                info = f"Interp. Test: [{i + 1}/{len(self.trainer.val_loader)}] " if "origin_coord" in input_dict else \
                       f"Test: [{i + 1}/{len(self.trainer.val_loader)}] "
                self.trainer.logger.info(info + f"Loss {loss.item():.4f}")

                # free big tensors early
                for k in ("seg_logits",):
                    if k in output_dict:
                        del output_dict[k]
                for k, v in list(input_dict.items()):
                    if isinstance(v, torch.Tensor):
                        del input_dict[k]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        loss_avg = self.trainer.storage.history("val_loss").avg
        intersection = self.trainer.storage.history("val_intersection").total
        union = self.trainer.storage.history("val_union").total
        target = self.trainer.storage.history("val_target").total

        iou_class = intersection / (union + 1e-10)
        acc_class = intersection / (target + 1e-10)
        m_iou = np.mean(iou_class)
        m_acc = np.mean(acc_class)
        all_acc = sum(intersection) / (sum(target) + 1e-10)

        self.trainer.logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(m_iou, m_acc, all_acc)
        )
        for i in range(self.trainer.cfg.data.num_classes):
            self.trainer.logger.info(
                "Class_{idx}-{name} Result: iou/accuracy {iou:.4f}/{acc:.4f}".format(
                    idx=i, name=self.trainer.cfg.data.names[i], iou=iou_class[i], acc=acc_class[i]
                )
            )

        current_epoch = self.trainer.epoch + 1
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg, current_epoch)
            self.trainer.writer.add_scalar("val/mIoU", m_iou, current_epoch)
            self.trainer.writer.add_scalar("val/mAcc", m_acc, current_epoch)
            self.trainer.writer.add_scalar("val/allAcc", all_acc, current_epoch)
            if self.trainer.cfg.enable_wandb:
                wandb.log(
                    {
                        "Epoch": current_epoch,
                        "val/loss": loss_avg,
                        "val/mIoU": m_iou,
                        "val/mAcc": m_acc,
                        "val/allAcc": all_acc,
                    },
                    step=wandb.run.step,
                )
            if self.write_cls_iou:
                for i in range(self.trainer.cfg.data.num_classes):
                    self.trainer.writer.add_scalar(
                        f"val/cls_{i}-{self.trainer.cfg.data.names[i]} IoU", iou_class[i], current_epoch
                    )
                if self.trainer.cfg.enable_wandb:
                    for i in range(self.trainer.cfg.data.num_classes):
                        wandb.log(
                            {"Epoch": current_epoch,
                             f"val/cls_{i}-{self.trainer.cfg.data.names[i]} IoU": iou_class[i]},
                            step=wandb.run.step,
                        )
        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = m_iou
        self.trainer.comm_info["current_metric_name"] = "mIoU"

    def after_train(self):
        self.trainer.logger.info(f"Best {'mIoU'}: {self.trainer.best_metric_value:.4f}")


@HOOKS.register_module()
class InsSegEvaluator(HookBase):
    """
    Memory-friendly instance segmentation evaluator:
    - Uses masks only for intersections/NMS, then strips them.
    - Stores compact match records (no mask arrays) to avoid RAM growth.
    - Metrics/behavior unchanged.
    """
    def __init__(self, segment_ignore_index=(-1,), instance_ignore_index=-1):
        # Original evaluator attributes (restored)
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

        self.valid_class_names = None
        self.overlaps = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
        self.min_region_sizes = 100
        self.distance_threshes = float("inf")
        self.distance_confs = -float("inf")

        self.single_class_mode = True
        self.single_class_name = "tree"

        self.enable_mask_nms = True
        self.mask_nms_iou_thr = 0.5

        # Memory logging state (new)
        self._memlog_path = None  # will be set in before_train to save_path
        self._memlog_header_written = False
        self._memlog_fields = [
            'epoch','rank','tag','batch','rss_MB','vms_MB','used_MB','available_MB','percent',
            'cuda_alloc_MB','cuda_reserved_MB','cuda_max_alloc_MB','cuda_max_reserved_MB'
        ]
        self._mask_debug_cleared_epoch = None
    def _log_memory(self, tag, extra=None):
        """Log host memory usage to CSV with tag and optional extra info.
        Only rank0 writes header; all ranks append rows with a rank column.
        """
        if self._memlog_path is None:
            # Fallback (should have been set in before_train)
            self._memlog_path = os.path.join(os.getcwd(), "insseg_memlog.csv")
        try:
            process = psutil.Process(os.getpid())
            mem = psutil.virtual_memory()
            rss = process.memory_info().rss / (1024 ** 2)  # MB
            vms = process.memory_info().vms / (1024 ** 2)  # MB
            used = mem.used / (1024 ** 2)  # MB
            available = mem.available / (1024 ** 2)  # MB
            percent = mem.percent
            epoch = getattr(self.trainer, 'epoch', -1)
            rank = 0
            try:
                rank = comm.get_rank()
            except Exception:
                pass
            batch = -1
            if extra and 'batch' in extra:
                batch = extra['batch']
            # Optional GPU memory stats (per-rank)
            cuda_alloc = cuda_reserved = cuda_max_alloc = cuda_max_reserved = 0.0
            if torch.cuda.is_available() and os.getenv("POINTCEPT_MEMLOG_GPU", "1") == "1":
                try:
                    cuda_alloc = torch.cuda.memory_allocated() / (1024 ** 2)
                    cuda_reserved = torch.cuda.memory_reserved() / (1024 ** 2)
                    cuda_max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    cuda_max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
                except Exception:
                    pass
            row = {
                'epoch': epoch,
                'rank': rank,
                'tag': tag,
                'batch': batch,
                'rss_MB': rss,
                'vms_MB': vms,
                'used_MB': used,
                'available_MB': available,
                'percent': percent,
                'cuda_alloc_MB': cuda_alloc,
                'cuda_reserved_MB': cuda_reserved,
                'cuda_max_alloc_MB': cuda_max_alloc,
                'cuda_max_reserved_MB': cuda_max_reserved,
            }
            # open & write
            write_header = (not os.path.exists(self._memlog_path)) and (rank == 0)
            with open(self._memlog_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self._memlog_fields)
                if write_header and not self._memlog_header_written:
                    writer.writeheader()
                    self._memlog_header_written = True
                writer.writerow(row)
        except Exception as e:
            if hasattr(self, 'trainer') and getattr(self.trainer, 'logger', None):
                self.trainer.logger.warning(f"[InsSegEvaluator] memory log failed: {e}")

    def before_train(self):
        # establish log path relative to experiment save path (rank0 directory copy)
        try:
            save_path = getattr(self.trainer.cfg, 'save_path', os.getcwd())
            self._memlog_path = os.path.join(save_path, 'insseg_memlog.csv')
        except Exception:
            self._memlog_path = os.path.join(os.getcwd(), 'insseg_memlog.csv')
        # write header once if file absent and rank0
        if comm.is_main_process() and (not os.path.exists(self._memlog_path)):
            with open(self._memlog_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self._memlog_fields)
                writer.writeheader()
            self._memlog_header_written = True
        self._log_memory('before_train_start')
        if self.single_class_mode:
            self.valid_class_names = [self.single_class_name]
            self.trainer.logger.info(
                f"[InsSegEvaluator] Single-class mode enabled: {self.valid_class_names}"
            )
            env_mrs = os.getenv("POINTCEPT_MIN_REGION_SIZE")
            if env_mrs is not None:
                try:
                    self.min_region_sizes = int(env_mrs)
                    self.trainer.logger.info(
                        f"[InsSegEvaluator] min_region_sizes set via env: {self.min_region_sizes}"
                    )
                except ValueError:
                    pass
        else:
            self.valid_class_names = [
                self.trainer.cfg.data.names[i]
                for i in range(self.trainer.cfg.data.num_classes)
                if i not in self.segment_ignore_index
            ]
            self.trainer.logger.info(
                f"[InsSegEvaluator] Multi-class mode enabled. Classes: {self.valid_class_names}"
            )

    def after_epoch(self):
        # Log memory at start of after_epoch
        self._log_memory('after_epoch_start')
        if self.trainer.cfg.evaluate and ((self.trainer.epoch + 1) % self.trainer.cfg.eval_epoch == 0):
            self.eval()
        # Log memory at end of after_epoch
        self._log_memory('after_epoch_end')

    # ---- helpers ----------------------------------------------------------
    def _strip_masks_inplace(self, pred_instances: dict):
        """Remove mask arrays from prediction dicts (RAM saver)."""
        for _, lst in pred_instances.items():
            for p in lst:
                p.pop("mask", None)
                p.pop("mask_scores", None)

    def _strip_and_filter_gt_matched_pred(self, gt_instances: dict, pred_instances: dict):
        """
        After NMS: keep only matched_pred entries whose uuid survived,
        and ensure no stray 'mask' keys remain.
        """
        kept = {p.get("uuid") for lst in pred_instances.values() for p in lst}
        for gts in gt_instances.values():
            for gt in gts:
                new_mp = []
                for p in gt.get("matched_pred", []):
                    if p.get("uuid") in kept:
                        p.pop("mask", None)
                        new_mp.append(p)
                gt["matched_pred"] = new_mp
    # ----------------------------------------------------------------------

    def associate_instances(self, pred, segment, instance, keep_masks=False):
        segment = segment.cpu().numpy()
        instance = instance.cpu().numpy()
        void_mask = np.in1d(segment, self.segment_ignore_index)

        assert pred.get("pred_scores") is not None and pred.get("pred_masks") is not None, \
            "Prediction dict must contain pred_scores and pred_masks"

        # Debug: summarize mask confidence scores to diagnose filtering.
        if getattr(getattr(self, 'trainer', None), 'cfg', None) and getattr(self.trainer.cfg, 'verbose_debug', False):
            try:
                scores_tensor = pred.get("pred_scores")
                scores_np = (
                    scores_tensor.detach().float().cpu().numpy()
                    if isinstance(scores_tensor, torch.Tensor)
                    else np.asarray(scores_tensor, dtype=np.float32)
                )
                if scores_np.size > 0:
                    self.trainer.logger.info(
                        "[SCORE-DBG] pred_scores stats: min={:.4f} max={:.4f} mean={:.4f} n={}".format(
                            float(scores_np.min()),
                            float(scores_np.max()),
                            float(scores_np.mean()),
                            int(scores_np.size),
                        )
                    )
                    for idx, score in enumerate(scores_np.tolist()):
                        self.trainer.logger.info(
                            "[SCORE-DBG] pred_score[{}]={:.4f}".format(idx, float(score))
                        )
            except Exception as e:
                self.trainer.logger.warning(f"[SCORE-DBG] pred_scores stats failed: {e}")

        P = pred["pred_masks"].shape[0]
        assert pred["pred_masks"].shape[1] == segment.shape[0] == instance.shape[0]

        if self.single_class_mode:
            # ---- GT (single-class) ----
            gt_instances = {self.single_class_name: []}
            inst_ids, _, counts = np.unique(instance, return_index=True, return_counts=True)
            for inst_id, cnt in zip(inst_ids, counts):
                if inst_id == self.instance_ignore_index:
                    continue
                gt_instances[self.single_class_name].append(
                    dict(
                        instance_id=int(inst_id),
                        segment_id=1,
                        dist_conf=0.0,
                        med_dist=-1.0,
                        vert_count=int(cnt),
                        matched_pred=[],
                    )
                )

            # ---- Preds (single-class) ----
            pred_instances = {self.single_class_name: []}
            for i in range(P):
                pm = pred["pred_masks"][i]
                if isinstance(pm, torch.Tensor):
                    pm = pm.detach().cpu().numpy()
                pm_scores = pm.astype(np.float32, copy=False)
                mask_bool = (pm != 0)

                vert_count = int(np.count_nonzero(mask_bool))
                if vert_count < self.min_region_sizes:
                    continue

                score_i = pred["pred_scores"][i]
                score_i = float(score_i.detach().cpu().item()) if isinstance(score_i, torch.Tensor) else float(score_i)

                p_inst = dict(
                    uuid=uuid4(),
                    instance_id=i,
                    segment_id=1,
                    confidence=score_i,
                    mask=mask_bool,  # TEMP until NMS; will be stripped
                    mask_scores=pm_scores,
                    vert_count=vert_count,
                    void_intersection=int(np.count_nonzero(void_mask & mask_bool)),
                    matched_gt=[],
                )

                # Link with compact dicts (no mask field)
                for gt in gt_instances[self.single_class_name]:
                    inter = int(np.count_nonzero((instance == gt["instance_id"]) & mask_bool))
                    if inter > 0:
                        p_copy = {
                            "uuid": p_inst["uuid"],
                            "instance_id": p_inst["instance_id"],
                            "segment_id": p_inst["segment_id"],
                            "confidence": p_inst["confidence"],
                            "vert_count": p_inst["vert_count"],
                            "intersection": inter,
                        }
                        g_copy = {
                            "instance_id": gt["instance_id"],
                            "segment_id": gt["segment_id"],
                            "vert_count": gt["vert_count"],
                            "intersection": inter,
                        }
                        p_inst["matched_gt"].append(g_copy)
                        gt["matched_pred"].append(p_copy)

                pred_instances[self.single_class_name].append(p_inst)

            # Optional NMS (uses masks), then strip + filter
            if self.enable_mask_nms:
                try:
                    pred_instances[self.single_class_name] = self._mask_nms_auto(
                        pred_instances[self.single_class_name], iou_thr=self.mask_nms_iou_thr
                    )
                except Exception as e:
                    self.trainer.logger.warning(f"[InsSegEvaluator] mask NMS failed: {e}")

            if not keep_masks:
                self._strip_masks_inplace(pred_instances)
            self._strip_and_filter_gt_matched_pred(gt_instances, pred_instances)
            return gt_instances, pred_instances

        # ---- Multi-class path ----
        assert (
            pred["pred_classes"].shape[0]
            == pred["pred_scores"].shape[0]
            == pred["pred_masks"].shape[0]
        )
        gt_instances = {
            self.trainer.cfg.data.names[i]: []
            for i in range(self.trainer.cfg.data.num_classes)
            if i not in self.segment_ignore_index
        }
        inst_ids, idx, counts = np.unique(instance, return_index=True, return_counts=True)
        segment_ids = segment[idx]
        for i in range(len(inst_ids)):
            if inst_ids[i] == self.instance_ignore_index:
                continue
            if segment_ids[i] in self.segment_ignore_index:
                continue
            gt_inst = dict(
                instance_id=inst_ids[i],
                segment_id=segment_ids[i],
                dist_conf=0.0,
                med_dist=-1.0,
                vert_count=counts[i],
                matched_pred=[],
            )
            gt_instances[self.trainer.cfg.data.names[segment_ids[i]]].append(gt_inst)

        pred_instances = {
            self.trainer.cfg.data.names[i]: []
            for i in range(self.trainer.cfg.data.num_classes)
            if i not in self.segment_ignore_index
        }
        instance_id = 0
        for i in range(len(pred["pred_classes"])):
            if pred["pred_classes"][i] in self.segment_ignore_index:
                continue
            pm = pred["pred_masks"][i]
            if isinstance(pm, torch.Tensor):
                pm = pm.detach().cpu().numpy()
            pm_scores = pm.astype(np.float32, copy=False)
            mask_np = (pm != 0)

            score_i = pred["pred_scores"][i]
            score_i = float(score_i.detach().cpu().item()) if isinstance(score_i, torch.Tensor) else float(score_i)

            p_inst = dict(
                uuid=uuid4(),
                instance_id=instance_id,
                segment_id=pred["pred_classes"][i],
                confidence=score_i,
                mask=mask_np,  # TEMP; will be stripped
                mask_scores=pm_scores,
                vert_count=int(np.count_nonzero(mask_np)),
                void_intersection=int(np.count_nonzero(np.logical_and(void_mask, mask_np))),
                matched_gt=[],
            )
            if p_inst["vert_count"] < self.min_region_sizes:
                continue

            segment_name = self.trainer.cfg.data.names[p_inst["segment_id"]]
            matched_gt = []
            for gt_inst in gt_instances[segment_name]:
                inter = int(np.count_nonzero((instance == gt_inst["instance_id"]) & mask_np))
                if inter > 0:
                    p_copy = {
                        "uuid": p_inst["uuid"],
                        "instance_id": p_inst["instance_id"],
                        "segment_id": p_inst["segment_id"],
                        "confidence": p_inst["confidence"],
                        "vert_count": p_inst["vert_count"],
                        "intersection": inter,
                    }
                    g_copy = {
                        "instance_id": gt_inst["instance_id"],
                        "segment_id": gt_inst["segment_id"],
                        "vert_count": gt_inst["vert_count"],
                        "intersection": inter,
                    }
                    matched_gt.append(g_copy)
                    gt_inst["matched_pred"].append(p_copy)

            p_inst["matched_gt"] = matched_gt
            pred_instances[segment_name].append(p_inst)
            instance_id += 1

        # strip masks; also sanitize GT (defensive)
        if not keep_masks:
            self._strip_masks_inplace(pred_instances)
        self._strip_and_filter_gt_matched_pred(gt_instances, pred_instances)
        return gt_instances, pred_instances

    # Lightweight auto device selection mask NMS
    def _mask_nms_auto(self, instances, iou_thr=0.5):
        import os, time, torch
        if not instances:
            return instances
        force_cpu = os.getenv("POINTCEPT_FORCE_CPU_NMS", "0") == "1"
        use_gpu = torch.cuda.is_available() and not force_cpu

        t0 = time.perf_counter()
        try:
            if use_gpu:
                masks = torch.stack([
                    torch.as_tensor(p["mask"], dtype=torch.float32, device="cuda") for p in instances
                ], dim=0)
                scores = torch.tensor([float(p["confidence"]) for p in instances], device="cuda")
                areas = masks.sum(dim=1)
                order = torch.argsort(scores, descending=True)
                kept = []
                suppressed = torch.zeros(len(instances), dtype=torch.bool, device="cuda")
                while order.numel() > 0:
                    i = order[0].item()
                    kept.append(i)
                    suppressed[i] = True
                    if order.numel() == 1:
                        break
                    rest = order[1:]
                    inter = (masks[rest] * masks[i]).sum(dim=1)
                    union = (areas[i] + areas[rest] - inter).clamp_min(1.0)
                    iou = inter / union
                    over = iou > iou_thr
                    suppressed[rest[over]] = True
                    order = order[~suppressed[order]]
                out = [instances[i] for i in kept]
            else:
                order = np.argsort([-float(p["confidence"]) for p in instances])
                used = np.zeros(len(instances), dtype=bool)
                areas = [int(np.count_nonzero(p["mask"])) for p in instances]
                kept = []
                for idx in order:
                    if used[idx]:
                        continue
                    kept.append(idx)
                    mi = instances[idx]["mask"]
                    ai = areas[idx]
                    used[idx] = True
                    for jdx in order:
                        if used[jdx]:
                            continue
                        mj = instances[jdx]["mask"]
                        inter = int(np.count_nonzero(mi & mj))
                        if inter == 0:
                            continue
                        iou = inter / max(ai + areas[jdx] - inter, 1)
                        if iou > iou_thr:
                            used[jdx] = True
                out = [instances[i] for i in kept]
        except Exception as e:
            self.trainer.logger.warning(f"[InsSegEvaluator] _mask_nms_auto error: {e}; returning original instances")
            out = instances

        dt = (time.perf_counter() - t0) * 1000.0
        dev = "cuda" if use_gpu else "cpu"
        self.trainer.logger.info(
            f"[InsSegEvaluator] mask NMS device={dev} kept {len(out)}/{len(instances)} instances in {dt:.2f} ms"
        )
        return out

    # ---------------- metrics (unchanged logic below) ----------------------

    def evaluate_matches(self, scenes):
        overlaps = self.overlaps
        min_region_sizes = [self.min_region_sizes]
        dist_threshes = [self.distance_threshes]
        dist_confs = [self.distance_confs]

        ap_table = np.zeros((len(dist_threshes), len(self.valid_class_names), len(overlaps)), float)
        for di, (min_region_size, distance_thresh, distance_conf) in enumerate(
            zip(min_region_sizes, dist_threshes, dist_confs)
        ):
            for oi, overlap_th in enumerate(overlaps):
                pred_visited = {}
                for scene in scenes:
                    for label_name in self.valid_class_names:
                        for p in scene["pred"].get(label_name, []):
                            u = p.get("uuid", None)
                            if u is not None and u not in pred_visited:
                                pred_visited[u] = False
                for li, label_name in enumerate(self.valid_class_names):
                    y_true = np.empty(0); y_score = np.empty(0)
                    hard_false_negatives = 0
                    has_gt = False; has_pred = False

                    for scene in scenes:
                        pred_instances = scene["pred"].get(label_name, [])
                        gt_instances = scene["gt"].get(label_name, [])
                        gt_instances = [
                            gt for gt in gt_instances
                            if gt["vert_count"] >= min_region_size
                            and gt["med_dist"] <= distance_thresh
                            and gt["dist_conf"] >= distance_conf
                        ]
                        has_gt |= bool(gt_instances)
                        has_pred |= bool(pred_instances)

                        cur_true = np.ones(len(gt_instances))
                        cur_score = np.ones(len(gt_instances)) * (-float("inf"))
                        cur_match = np.zeros(len(gt_instances), dtype=bool)

                        for gti, gt in enumerate(gt_instances):
                            found_match = False
                            for pred in gt["matched_pred"]:
                                if pred_visited.get(pred.get("uuid"), True):
                                    continue
                                overlap = float(pred["intersection"]) / (
                                    gt["vert_count"] + pred["vert_count"] - pred["intersection"]
                                )
                                if overlap > overlap_th:
                                    confidence = pred["confidence"]
                                    if cur_match[gti]:
                                        max_score = max(cur_score[gti], confidence)
                                        min_score = min(cur_score[gti], confidence)
                                        cur_score[gti] = max_score
                                        cur_true = np.append(cur_true, 0)
                                        cur_score = np.append(cur_score, min_score)
                                        cur_match = np.append(cur_match, True)
                                    else:
                                        found_match = True
                                        cur_match[gti] = True
                                        cur_score[gti] = confidence
                                        u = pred.get("uuid")
                                        if u is not None:
                                            pred_visited[u] = True
                            if not found_match:
                                hard_false_negatives += 1

                        cur_true = cur_true[cur_match]
                        cur_score = cur_score[cur_match]

                        for pred in pred_instances:
                            found_gt = False
                            for gt in pred["matched_gt"]:
                                overlap = float(gt["intersection"]) / (
                                    gt["vert_count"] + pred["vert_count"] - gt["intersection"]
                                )
                                if overlap > overlap_th:
                                    found_gt = True
                                    break
                            if not found_gt:
                                num_ignore = pred["void_intersection"]
                                for gt in pred["matched_gt"]:
                                    med_dist = gt.get("med_dist", -1.0)
                                    dist_conf = gt.get("dist_conf", 0.0)
                                    if gt["segment_id"] in self.segment_ignore_index:
                                        num_ignore += gt["intersection"]
                                    if (
                                        gt["vert_count"] < min_region_size
                                        or med_dist > distance_thresh
                                        or dist_conf < distance_conf
                                    ):
                                        num_ignore += gt["intersection"]
                                proportion_ignore = float(num_ignore) / pred["vert_count"]
                                if proportion_ignore <= overlap_th:
                                    cur_true = np.append(cur_true, 0)
                                    cur_score = np.append(cur_score, pred["confidence"])

                        y_true = np.append(y_true, cur_true)
                        y_score = np.append(y_score, cur_score)

                    if has_gt and has_pred:
                        score_arg_sort = np.argsort(y_score)
                        y_score_sorted = y_score[score_arg_sort]
                        y_true_sorted = y_true[score_arg_sort]
                        y_true_sorted_cumsum = np.cumsum(y_true_sorted)

                        thresholds, unique_indices = np.unique(y_score_sorted, return_index=True)
                        num_prec_recall = len(unique_indices) + 1

                        num_true_examples = y_true_sorted_cumsum[-1] if len(y_true_sorted_cumsum) > 0 else 0
                        precision = np.zeros(num_prec_recall)
                        recall = np.zeros(num_prec_recall)

                        y_true_sorted_cumsum = np.append(y_true_sorted_cumsum, 0)
                        for idx_res, idx_scores in enumerate(unique_indices):
                            cumsum = y_true_sorted_cumsum[idx_scores - 1]
                            tp = num_true_examples - cumsum
                            fp = len(y_score_sorted) - idx_scores - tp
                            fn = cumsum + hard_false_negatives
                            p = float(tp) / (tp + fp + 1e-10)
                            r = float(tp) / (tp + fn + 1e-10)
                            precision[idx_res] = p
                            recall[idx_res] = r

                        precision[-1] = 1.0
                        recall[-1] = 0.0

                        recall_for_conv = np.copy(recall)
                        recall_for_conv = np.append(recall_for_conv[0], recall_for_conv)
                        recall_for_conv = np.append(recall_for_conv, 0.0)

                        stepWidths = np.convolve(recall_for_conv, [-0.5, 0, 0.5], "valid")
                        ap_current = np.dot(precision, stepWidths)

                    elif has_gt:
                        ap_current = 0.0
                    else:
                        ap_current = float("nan")

                    ap_table[di, li, oi] = ap_current

        d_inf = 0
        o50 = np.where(np.isclose(self.overlaps, 0.5))
        o25 = np.where(np.isclose(self.overlaps, 0.25))
        oAllBut25 = np.where(np.logical_not(np.isclose(self.overlaps, 0.25)))

        ap_scores = dict()
        ap_scores["all_ap"] = np.nanmean(ap_table[d_inf, :, oAllBut25])
        ap_scores["all_ap_50%"] = np.nanmean(ap_table[d_inf, :, o50])
        ap_scores["all_ap_25%"] = np.nanmean(ap_table[d_inf, :, o25])
        ap_scores["classes"] = {}
        for li, label_name in enumerate(self.valid_class_names):
            ap_scores["classes"][label_name] = {
                "ap": np.average(ap_table[d_inf, li, oAllBut25]),
                "ap50%": np.average(ap_table[d_inf, li, o50]),
                "ap25%": np.average(ap_table[d_inf, li, o25]),
            }
        return ap_scores

    def prf_coverage(self, scenes, iou_thr=0.5, return_both=True):
        cls_names = self.valid_class_names
        K = len(cls_names)

        tp = np.zeros(K, dtype=np.int64)
        fp = np.zeros(K, dtype=np.int64)
        fn = np.zeros(K, dtype=np.int64)

        cov_sum_tp = np.zeros(K, dtype=np.float64)
        cov_cnt_tp = np.zeros(K, dtype=np.int64)

        cov_sum_ff3d = np.zeros(K, dtype=np.float64)
        gt_cnt_ff3d  = np.zeros(K, dtype=np.int64)

        name2idx = {n: i for i, n in enumerate(cls_names)}

        for scene in scenes:
            pred = scene["pred"]
            gt   = scene["gt"]

            for cname in cls_names:
                ci = name2idx[cname]
                gt_list   = gt[cname]
                pred_list = pred[cname]

                gt_id2idx = {g["instance_id"]: i for i, g in enumerate(gt_list)}
                best_iou_per_gt = np.zeros(len(gt_list), dtype=np.float64)

                for p in pred_list:
                    p_count = float(p["vert_count"])
                    for mg in p.get("matched_gt", []):
                        gti = gt_id2idx.get(mg["instance_id"], None)
                        if gti is None:
                            continue
                        inter = float(mg["intersection"])
                        union = gt_list[gti]["vert_count"] + p_count - inter
                        iou   = inter / max(union, 1.0)
                        if iou > best_iou_per_gt[gti]:
                            best_iou_per_gt[gti] = iou

                if len(best_iou_per_gt) > 0:
                    cov_sum_ff3d[ci] += best_iou_per_gt.sum()
                    gt_cnt_ff3d[ci]  += len(best_iou_per_gt)

                gt_matched = np.zeros(len(gt_list), dtype=bool)

                for p in pred_list:
                    best_iou = 0.0
                    best_gti = -1
                    for mg in p.get("matched_gt", []):
                        gti = gt_id2idx.get(mg["instance_id"], None)
                        if gti is None:
                            continue
                        inter = float(mg["intersection"])
                        union = gt_list[gti]["vert_count"] + p["vert_count"] - inter
                        iou = inter / max(union, 1.0)
                        if iou > best_iou:
                            best_iou = iou
                            best_gti = gti

                    if best_iou >= iou_thr and best_gti >= 0:
                        if not gt_matched[best_gti]:
                            tp[ci] += 1
                            gt_matched[best_gti] = True
                            cov_sum_tp[ci] += best_iou
                            cov_cnt_tp[ci] += 1
                        else:
                            fp[ci] += 1
                    else:
                        fp[ci] += 1

                fn[ci] += int((~gt_matched).sum())

        precision = np.divide(tp, (tp + fp) + 1e-10)
        recall    = np.divide(tp, (tp + fn) + 1e-10)
        f1        = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0.0)

        coverage_tp    = np.divide(cov_sum_tp,  cov_cnt_tp + 1e-10)
        coverage_ff3d  = np.divide(cov_sum_ff3d, gt_cnt_ff3d + 1e-10)

        tp_all, fp_all, fn_all = tp.sum(), fp.sum(), fn.sum()
        p_all  = tp_all / (tp_all + fp_all + 1e-10)
        r_all  = tp_all / (tp_all + fn_all + 1e-10)
        f1_all = 2 * p_all * r_all / (p_all + r_all + 1e-10)

        cov_all_tp   = (cov_sum_tp.sum()   / (cov_cnt_tp.sum()   + 1e-10)) if cov_cnt_tp.sum()  > 0 else 0.0
        cov_all_ff3d = (cov_sum_ff3d.sum() / (gt_cnt_ff3d.sum()  + 1e-10)) if gt_cnt_ff3d.sum() > 0 else 0.0

        if return_both:
            return dict(
                per_class=dict(zip(cls_names, zip(precision, recall, f1, coverage_ff3d, coverage_tp))),
                overall=dict(P=p_all, R=r_all, F1=f1_all, Cov_ff3d=cov_all_ff3d, Cov_tp=cov_all_tp),
            )
        else:
            return dict(
                per_class=dict(zip(cls_names, zip(precision, recall, f1, coverage_ff3d))),
                overall=(p_all, r_all, f1_all, cov_all_ff3d),
            )

        if return_both:
            return dict(
                per_class=dict(zip(cls_names, zip(precision, recall, f1, coverage_ff3d, coverage_tp))),
                overall=dict(P=p_all, R=r_all, F1=f1_all, Cov_ff3d=cov_all_ff3d, Cov_tp=cov_all_tp),
            )
        else:
            return dict(
                per_class=dict(zip(cls_names, zip(precision, recall, f1, coverage_ff3d))),
                overall=(p_all, r_all, f1_all, cov_all_ff3d),
            )

    def eval(self):
        self.trainer.logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        self.trainer.model.eval()

        scenes = []
        with torch.inference_mode():
            for i, input_dict in enumerate(self.trainer.val_loader):
                assert len(input_dict["offset"]) == 1  # support bs=1 per GPU
                for k, v in list(input_dict.items()):
                    if isinstance(v, torch.Tensor):
                        input_dict[k] = v.cuda(non_blocking=True)

                output_dict = self.trainer.model(input_dict)
                loss = output_dict["loss"]

                segment = input_dict["segment"]
                instance = input_dict["instance"]
                if "origin_coord" in input_dict:
                    idx, _ = pointops.knn_query(
                        1,
                        input_dict["coord"].float(),
                        input_dict["offset"].int(),
                        input_dict["origin_coord"].float(),
                        input_dict["origin_offset"].int(),
                    )
                    idx = idx.cpu().flatten().long()
                    output_dict["pred_masks"] = output_dict["pred_masks"][:, idx]
                    segment = input_dict["origin_segment"]
                    instance = input_dict["origin_instance"]

                keep_masks = bool(getattr(self.trainer.cfg, "debug_dump_masks", False))
                gt_instances, pred_instance = self.associate_instances(
                    output_dict, segment, instance, keep_masks=keep_masks
                )

                # Optional: dump per-instance masks + GT as XYZ txt (precision 10)
                if keep_masks:
                    if comm.is_main_process():
                        try:
                            epoch_tag = f"epoch_{self.trainer.epoch + 1:04d}"
                            sample_tag = f"sample_{i:04d}"
                            epoch_root = os.path.join(self.trainer.cfg.save_path, "result", "mask_debug", epoch_tag)
                            if self._mask_debug_cleared_epoch != epoch_tag:
                                if os.path.isdir(epoch_root):
                                    shutil.rmtree(epoch_root)
                                self._mask_debug_cleared_epoch = epoch_tag
                            dump_root = os.path.join(self.trainer.cfg.save_path, "result", "mask_debug", epoch_tag, sample_tag)
                            pred_before_dir = os.path.join(dump_root, "pred_before_nms")
                            pred_after_dir = os.path.join(dump_root, "pred_after_nms")
                            gt_dir = os.path.join(dump_root, "gt")
                            os.makedirs(pred_before_dir, exist_ok=True)
                            os.makedirs(pred_after_dir, exist_ok=True)
                            os.makedirs(gt_dir, exist_ok=True)

                            if "origin_coord" in input_dict:
                                coords = input_dict["origin_coord"].detach().cpu().numpy()
                            else:
                                coords = input_dict["coord"].detach().cpu().numpy()

                            matched_only = bool(getattr(self.trainer.cfg, "debug_dump_matched_only", False))
                            matched_ids = None
                            if matched_only:
                                matched_ids = set()
                                for _, plist in pred_instance.items():
                                    for p in plist:
                                        if p.get("matched_gt"):
                                            matched_ids.add(int(p.get("instance_id")))
                                if not matched_ids:
                                    self.trainer.logger.info("mask debug: no matched queries to dump")

                            pm = output_dict.get("pred_masks")
                            ps = output_dict.get("pred_scores")
                            if pm is not None:
                                pm_np = pm.detach().cpu().numpy()
                                if ps is not None:
                                    ps_np = ps.detach().cpu().numpy()
                                else:
                                    ps_np = np.zeros((pm_np.shape[0],), dtype=np.float32)
                                for inst_idx in range(pm_np.shape[0]):
                                    if matched_ids is not None and inst_idx not in matched_ids:
                                        continue
                                    score = float(ps_np[inst_idx]) if inst_idx < ps_np.shape[0] else 0.0
                                    mask_scores = pm_np[inst_idx].reshape(-1, 1)
                                    pred_pts = np.concatenate([coords, mask_scores], axis=1)
                                    pred_path = os.path.join(pred_before_dir, f"pred_{inst_idx:03d}_conf_{score:.4f}.txt")
                                    np.savetxt(pred_path, pred_pts, fmt="%.10f %.10f %.10f %.10f")

                            inst_np = instance.detach().cpu().numpy()
                            gt_ids = np.unique(inst_np)
                            for gid in gt_ids:
                                if gid == self.instance_ignore_index:
                                    continue
                                gt_mask = inst_np == gid
                                if not np.any(gt_mask):
                                    continue
                                gt_pts = coords[gt_mask]
                                gt_path = os.path.join(gt_dir, f"gt_{int(gid)}.txt")
                                np.savetxt(gt_path, gt_pts, fmt="%.10f %.10f %.10f")

                            self.trainer.logger.info(f"wrote mask debug dumps (before NMS): {dump_root}")
                        except Exception as e:
                            self.trainer.logger.warning(f"mask debug dump failed: {e}")
                    if comm.get_world_size() > 1:
                        comm.synchronize()

                # Optional: dump masks after NMS (kept instances)
                if keep_masks:
                    if comm.is_main_process():
                        try:
                            epoch_tag = f"epoch_{self.trainer.epoch + 1:04d}"
                            sample_tag = f"sample_{i:04d}"
                            dump_root = os.path.join(self.trainer.cfg.save_path, "result", "mask_debug", epoch_tag, sample_tag)
                            pred_after_dir = os.path.join(dump_root, "pred_after_nms")
                            os.makedirs(pred_after_dir, exist_ok=True)

                            if "origin_coord" in input_dict:
                                coords = input_dict["origin_coord"].detach().cpu().numpy()
                            else:
                                coords = input_dict["coord"].detach().cpu().numpy()

                            matched_only = bool(getattr(self.trainer.cfg, "debug_dump_matched_only", False))
                            for cname, plist in pred_instance.items():
                                for inst_idx, p in enumerate(plist):
                                    if matched_only and not p.get("matched_gt"):
                                        continue
                                    ms = p.get("mask_scores")
                                    if ms is None:
                                        mk = p.get("mask")
                                        if mk is None:
                                            continue
                                        ms = mk.astype(np.float32)
                                    mask_scores = ms.reshape(-1, 1)
                                    pred_pts = np.concatenate([coords, mask_scores], axis=1)
                                    score = float(p.get("confidence", 0.0))
                                    pred_path = os.path.join(
                                        pred_after_dir,
                                        f"{cname}_pred_{inst_idx:03d}_conf_{score:.4f}.txt",
                                    )
                                    np.savetxt(pred_path, pred_pts, fmt="%.10f %.10f %.10f %.10f")
                            self.trainer.logger.info(f"wrote mask debug dumps (after NMS): {dump_root}")
                        except Exception as e:
                            self.trainer.logger.warning(f"mask debug dump (after NMS) failed: {e}")
                    if comm.get_world_size() > 1:
                        comm.synchronize()

                # pred_instance already has masks stripped; safe to store
                scenes.append(dict(gt=gt_instances, pred=pred_instance))

                self.trainer.storage.put_scalar("val_loss", loss.item())
                self.trainer.logger.info(
                    f"Test: [{i + 1}/{len(self.trainer.val_loader)}] Loss {loss.item():.4f}"
                )

                # proactive cleanup of per-batch tensors
                for k in ("pred_masks", "pred_scores", "pred_classes", "point_logits", "mask_logits"):
                    if k in output_dict:
                        del output_dict[k]
                for k, v in list(input_dict.items()):
                    if isinstance(v, torch.Tensor):
                        del input_dict[k]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        loss_avg = self.trainer.storage.history("val_loss").avg
        comm.synchronize()
        scenes_sync = comm.gather(scenes, dst=0)
        scenes = [scene for scenes_ in scenes_sync for scene in scenes_]

        ap_scores = self.evaluate_matches(scenes)
        all_ap    = ap_scores["all_ap"]
        all_ap_50 = ap_scores["all_ap_50%"]
        all_ap_25 = ap_scores["all_ap_25%"]

        self.trainer.logger.info(
            "Val result: mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f}.".format(all_ap, all_ap_50, all_ap_25)
        )
        for i, label_name in enumerate(self.valid_class_names):
            ap   = ap_scores["classes"][label_name]["ap"]
            ap50 = ap_scores["classes"][label_name]["ap50%"]
            ap25 = ap_scores["classes"][label_name]["ap25%"]
            self.trainer.logger.info(
                "Class_{idx}-{name} Result: AP/AP50/AP25 {AP:.4f}/{AP50:.4f}/{AP25:.4f}".format(
                    idx=i, name=label_name, AP=ap, AP50=ap50, AP25=ap25
                )
            )

        current_epoch = self.trainer.epoch + 1
        if self.trainer.writer is not None:
            self.trainer.writer.add_scalar("val/loss", loss_avg, current_epoch)
            self.trainer.writer.add_scalar("val/mAP", all_ap, current_epoch)
            self.trainer.writer.add_scalar("val/AP50", all_ap_50, current_epoch)
            self.trainer.writer.add_scalar("val/AP25", all_ap_25, current_epoch)

            # instance-level PRF + coverage
            try:
                prf = self.prf_coverage(scenes, iou_thr=0.5, return_both=True)
                overall = prf.get("overall", {})
                per_class = prf.get("per_class", {})

                # Log P/R/F1 to console
                if overall:
                    self.trainer.logger.info(
                        "Instance metrics (IoU@0.5): P/R/F1 {:.4f}/{:.4f}/{:.4f}".format(
                            overall.get("P", 0.0), overall.get("R", 0.0), overall.get("F1", 0.0)
                        )
                    )
                    self.trainer.logger.info(
                        "Instance coverage: CovFF3D/CovTP {:.4f}/{:.4f}".format(
                            overall.get("Cov_ff3d", 0.0), overall.get("Cov_tp", 0.0)
                        )
                    )
                for cname, vals in per_class.items():
                    self.trainer.logger.info(
                        f"Class-{cname}: P/R/F1 {vals[0]:.4f}/{vals[1]:.4f}/{vals[2]:.4f}"
                    )
                    self.trainer.logger.info(
                        f"Class-{cname}: CovFF3D/CovTP {vals[3]:.4f}/{vals[4]:.4f}"
                    )

                if overall:
                    if not (self.single_class_mode and len(self.valid_class_names) == 1):
                        self.trainer.writer.add_scalar("val/inst_P",  float(overall.get("P", 0.0)),  current_epoch)
                        self.trainer.writer.add_scalar("val/inst_R",  float(overall.get("R", 0.0)),  current_epoch)
                        self.trainer.writer.add_scalar("val/inst_F1", float(overall.get("F1", 0.0)), current_epoch)
                    self.trainer.writer.add_scalar("val/inst_CovFF3D", float(overall.get("Cov_ff3d", 0.0)), current_epoch)
                    self.trainer.writer.add_scalar("val/inst_Cov_tp",  float(overall.get("Cov_tp", 0.0)),  current_epoch)

                for cname, vals in per_class.items():
                    p_val, r_val, f1_val = float(vals[0]), float(vals[1]), float(vals[2])
                    self.trainer.writer.add_scalar(f"val/inst_P/{cname}",  p_val,  current_epoch)
                    self.trainer.writer.add_scalar(f"val/inst_R/{cname}",  r_val,  current_epoch)
                    self.trainer.writer.add_scalar(f"val/inst_F1/{cname}", f1_val, current_epoch)
            except Exception as _e:
                self.trainer.logger.warning(f"prf_coverage computation failed: {_e}")

            if self.trainer.cfg.enable_wandb:
                wandb.log(
                    {"Epoch": current_epoch, "val/loss": loss_avg, "val/mAP": all_ap, "val/AP50": all_ap_50, "val/AP25": all_ap_25},
                    step=wandb.run.step,
                )
                try:
                    if 'prf' in locals():
                        wd = {"Epoch": current_epoch}
                        if per_class:
                            for cname, vals in per_class.items():
                                wd[f"val/inst_P/{cname}"] = float(vals[0])
                                wd[f"val/inst_R/{cname}"] = float(vals[1])
                                wd[f"val/inst_F1/{cname}"] = float(vals[2])
                        if overall:
                            if not (self.single_class_mode and len(self.valid_class_names) == 1):
                                wd.update({
                                    "val/inst_P":  float(overall.get("P", 0.0)),
                                    "val/inst_R":  float(overall.get("R", 0.0)),
                                    "val/inst_F1": float(overall.get("F1", 0.0)),
                                })
                            wd.update({
                                "val/inst_CovFF3D": float(overall.get("Cov_ff3d", 0.0)),
                                "val/inst_Cov_tp":  float(overall.get("Cov_tp", 0.0)),
                            })
                        wandb.log(wd, step=wandb.run.step)
                except Exception as _e:
                    self.trainer.logger.warning(f"wandb prf log failed: {_e}")

        self.trainer.logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
        self.trainer.comm_info["current_metric_value"] = all_ap_50
        self.trainer.comm_info["current_metric_name"] = "AP50"
