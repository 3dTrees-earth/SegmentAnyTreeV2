"""
Tester

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import json
from uuid import uuid4
import os
import numpy as np  # ensure global numpy available for later fallback paths
import time
from collections import OrderedDict
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.data

from .defaults import create_ddp_model
import pointcept.utils.comm as comm
from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.utils.logger import get_root_logger
from pointcept.utils.registry import Registry
from pointcept.utils.misc import (
    AverageMeter,
    intersection_and_union,
    intersection_and_union_gpu,
    make_dirs,
)

try:
    import pointops
except:
    pointops = None

from typing import Dict, List, Optional

TESTERS = Registry("testers")


class TesterBase:
    def __init__(self, cfg, model=None, test_loader=None, verbose=False) -> None:
        torch.multiprocessing.set_sharing_strategy("file_system")
        self.logger = get_root_logger(
            log_file=os.path.join(cfg.save_path, "test.log"),
            file_mode="a" if cfg.resume else "w",
        )
        self.logger.info("=> Loading config ...")
        self.cfg = cfg
        self.verbose = verbose
        if self.verbose and model is None:
            # if model is not none, trigger tester with trainer, no need to print config
            self.logger.info(f"Save path: {cfg.save_path}")
            self.logger.info(f"Config:\n{cfg.pretty_text}")
        if model is None:
            self.logger.info("=> Building model ...")
            self.model = self.build_model()
        else:
            self.model = model
        if test_loader is None:
            self.logger.info("=> Building test dataset & dataloader ...")
            self.test_loader = self.build_test_loader()
        else:
            self.test_loader = test_loader

    def build_model(self):
        model = build_model(self.cfg.model)
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"Num params: {n_parameters}")
        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )
        if os.path.isfile(self.cfg.weight):
            self.logger.info(f"Loading weight at: {self.cfg.weight}")
            checkpoint = torch.load(self.cfg.weight, weights_only=False)
            weight = OrderedDict()
            for key, value in checkpoint["state_dict"].items():
                if key.startswith("module."):
                    if comm.get_world_size() == 1:
                        key = key[7:]  # module.xxx.xxx -> xxx.xxx
                else:
                    if comm.get_world_size() > 1:
                        key = "module." + key  # xxx.xxx -> module.xxx.xxx
                weight[key] = value
            model.load_state_dict(weight, strict=True)
            self.logger.info(
                "=> Loaded weight '{}' (epoch {})".format(
                    self.cfg.weight, checkpoint["epoch"]
                )
            )
        else:
            raise RuntimeError("=> No checkpoint found at '{}'".format(self.cfg.weight))
        return model

    def build_test_loader(self):
        test_dataset = build_dataset(self.cfg.data.test)
        if comm.get_world_size() > 1:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
        else:
            test_sampler = None
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.cfg.batch_size_test_per_gpu,
            shuffle=False,
            num_workers=self.cfg.batch_size_test_per_gpu,
            pin_memory=True,
            sampler=test_sampler,
            collate_fn=self.__class__.collate_fn,
        )
        return test_loader

    def test(self):
        raise NotImplementedError

    @staticmethod
    def collate_fn(batch):
        raise collate_fn(batch)


@TESTERS.register_module()
class SemSegTester(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        # create submit folder only on main process
        if (
            self.cfg.data.test.type == "ScanNetDataset"
            or self.cfg.data.test.type == "ScanNet200Dataset"
            or self.cfg.data.test.type == "ScanNetPPDataset"
        ) and comm.is_main_process():
            make_dirs(os.path.join(save_path, "submit"))
        elif (
            self.cfg.data.test.type == "SemanticKITTIDataset" and comm.is_main_process()
        ):
            make_dirs(os.path.join(save_path, "submit"))
        elif self.cfg.data.test.type == "NuScenesDataset" and comm.is_main_process():
            import json

            make_dirs(os.path.join(save_path, "submit", "lidarseg", "test"))
            make_dirs(os.path.join(save_path, "submit", "test"))
            submission = dict(
                meta=dict(
                    use_camera=False,
                    use_lidar=True,
                    use_radar=False,
                    use_map=False,
                    use_external=False,
                )
            )
            with open(
                os.path.join(save_path, "submit", "test", "submission.json"), "w"
            ) as f:
                json.dump(submission, f, indent=4)
        # # Save report of any removed OOB points (one line per cylinder scene)
        # try:
        #     if removed_report:
        #         report_path = os.path.join(self.cfg.save_path, "result", "removed_points_report.txt")
        #         with open(report_path, "a") as rf:
        #             for name, cnt in removed_report:
        #                 rf.write(f"{data_name},{name},{cnt}\n")
        # except Exception:
        #     pass

        comm.synchronize()
        record = {}
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                pred = torch.zeros((segment.size, self.cfg.data.num_classes)).cuda()
                for i in range(len(fragment_list)):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be

                    logger.info(
                        "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                            idx + 1,
                            len(self.test_loader),
                            data_name=data_name,
                            batch_idx=i,
                            batch_num=len(fragment_list),
                        )
                    )
                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    pred = pred.max(1)[1].data.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                # np.save(pred_save_path, pred)

            # ---------- NEW: write TXT(s) regardless of cache ----------
            Nv = int(segment.size)

            # rebuild voxel-level coords from fragment_list
            voxel_xyz = np.empty((Nv, 3), dtype=np.float32)
            filled = np.zeros(Nv, dtype=bool)
            for i in range(len(fragment_list)):
                frag_dict = collate_fn(fragment_list[i:i+1])
                idx_part = frag_dict["index"].cpu().numpy() if isinstance(frag_dict["index"], torch.Tensor) else frag_dict["index"]
                coord    = frag_dict["coord"].cpu().numpy()  if isinstance(frag_dict["coord"],  torch.Tensor) else frag_dict["coord"]
                voxel_xyz[idx_part] = coord
                filled[idx_part] = True

            if not filled.all():
                logger.warning(f"{data_name}: {np.count_nonzero(~filled)} voxel coords not filled")

            # save voxel-level xyz + label
            try:
                np.savetxt(
                    os.path.join(save_path, f"{data_name}_pred_voxel_xyz.txt"),
                    np.concatenate([voxel_xyz, pred.reshape(-1, 1)], axis=1),
                    fmt="%.6f %.6f %.6f %d",
                )
                logger.info(f"wrote {data_name}_pred_voxel_xyz.txt")
            except Exception as e:
                logger.warning(f"failed to write voxel txt for {data_name}: {e}")

            # optional full-res dump if mapping exists
            if ("inverse" in data_dict) and ("origin_coord" in data_dict) and ("origin_segment" in data_dict):
                pred_full = pred[data_dict["inverse"]]
                origin_coord = data_dict["origin_coord"].cpu().numpy()
                if origin_coord.shape[0] == pred_full.shape[0]:
                    try:
                        np.savetxt(
                            os.path.join(save_path, f"{data_name}_pred_xyz.txt"),
                            np.concatenate([origin_coord, pred_full.reshape(-1, 1)], axis=1),
                            fmt="%.6f %.6f %.6f %d",
                        )
                        logger.info(f"wrote {data_name}_pred_xyz.txt")
                    except Exception as e:
                        logger.warning(f"failed to write full-res txt for {data_name}: {e}")
                    # (optional) use full-res for metrics
                    pred = pred_full
                    segment = data_dict["origin_segment"]
                else:
                    logger.warning(
                        f"skip full-res txt for {data_name}: shape mismatch "
                        f"{origin_coord.shape[0]} != {pred_full.shape[0]}"
                    )
            # ---------- END NEW ----------


            if (
                self.cfg.data.test.type == "ScanNetDataset"
                or self.cfg.data.test.type == "ScanNet200Dataset"
            ):
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    self.test_loader.dataset.class2id[pred].reshape([-1, 1]),
                    fmt="%d",
                )
            elif self.cfg.data.test.type == "ScanNetPPDataset":
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    pred.astype(np.int32),
                    delimiter=",",
                    fmt="%d",
                )
                pred = pred[:, 0]  # for mIoU, TODO: support top3 mIoU
            elif self.cfg.data.test.type == "SemanticKITTIDataset":
                # 00_000000 -> 00, 000000
                sequence_name, frame_name = data_name.split("_")
                os.makedirs(
                    os.path.join(
                        save_path, "submit", "sequences", sequence_name, "predictions"
                    ),
                    exist_ok=True,
                )
                submit = pred.astype(np.uint32)
                submit = np.vectorize(
                    self.test_loader.dataset.learning_map_inv.__getitem__
                )(submit).astype(np.uint32)
                submit.tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "sequences",
                        sequence_name,
                        "predictions",
                        f"{frame_name}.label",
                    )
                )
            elif self.cfg.data.test.type == "NuScenesDataset":
                np.array(pred + 1).astype(np.uint8).tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "lidarseg",
                        "test",
                        "{}_lidarseg.bin".format(data_name),
                    )
                )

            intersection, union, target = intersection_and_union(
                pred, segment, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = np.mean(iou_class[mask])
            acc = sum(intersection) / (sum(target) + 1e-10)

            m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = np.mean(iou_class)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class DINOSemSegTester(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        # create submit folder only on main process
        if (
            self.cfg.data.test.type == "ScanNetDataset"
            or self.cfg.data.test.type == "ScanNet200Dataset"
            or self.cfg.data.test.type == "ScanNetPPDataset"
        ) and comm.is_main_process():
            make_dirs(os.path.join(save_path, "submit"))
        elif (
            self.cfg.data.test.type == "SemanticKITTIDataset" and comm.is_main_process()
        ):
            make_dirs(os.path.join(save_path, "submit"))
        elif self.cfg.data.test.type == "NuScenesDataset" and comm.is_main_process():
            import json

            make_dirs(os.path.join(save_path, "submit", "lidarseg", "test"))
            make_dirs(os.path.join(save_path, "submit", "test"))
            submission = dict(
                meta=dict(
                    use_camera=False,
                    use_lidar=True,
                    use_radar=False,
                    use_map=False,
                    use_external=False,
                )
            )
            with open(
                os.path.join(save_path, "submit", "test", "submission.json"), "w"
            ) as f:
                json.dump(submission, f, indent=4)
        comm.synchronize()
        record = {}
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            dino_coord = data_dict.pop("dino_coord").cuda(non_blocking=True)
            dino_feat = data_dict.pop("dino_feat").cuda(non_blocking=True)
            dino_offset = data_dict.pop("dino_offset").cuda(non_blocking=True)
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                pred = torch.zeros((segment.size, self.cfg.data.num_classes)).cuda()
                for i in range(len(fragment_list)):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    input_dict["dino_coord"] = dino_coord
                    input_dict["dino_feat"] = dino_feat
                    input_dict["dino_offset"] = dino_offset
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be

                    logger.info(
                        "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                            idx + 1,
                            len(self.test_loader),
                            data_name=data_name,
                            batch_idx=i,
                            batch_num=len(fragment_list),
                        )
                    )
                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    pred = pred.max(1)[1].data.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)
            if (
                self.cfg.data.test.type == "ScanNetDataset"
                or self.cfg.data.test.type == "ScanNet200Dataset"
            ):
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    self.test_loader.dataset.class2id[pred].reshape([-1, 1]),
                    fmt="%d",
                )
            elif self.cfg.data.test.type == "ScanNetPPDataset":
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    pred.astype(np.int32),
                    delimiter=",",
                    fmt="%d",
                )
                pred = pred[:, 0]  # for mIoU, TODO: support top3 mIoU
            elif self.cfg.data.test.type == "SemanticKITTIDataset":
                # 00_000000 -> 00, 000000
                sequence_name, frame_name = data_name.split("_")
                os.makedirs(
                    os.path.join(
                        save_path, "submit", "sequences", sequence_name, "predictions"
                    ),
                    exist_ok=True,
                )
                submit = pred.astype(np.uint32)
                submit = np.vectorize(
                    self.test_loader.dataset.learning_map_inv.__getitem__
                )(submit).astype(np.uint32)
                submit.tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "sequences",
                        sequence_name,
                        "predictions",
                        f"{frame_name}.label",
                    )
                )
            elif self.cfg.data.test.type == "NuScenesDataset":
                np.array(pred + 1).astype(np.uint8).tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "lidarseg",
                        "test",
                        "{}_lidarseg.bin".format(data_name),
                    )
                )

            intersection, union, target = intersection_and_union(
                pred, segment, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = np.mean(iou_class[mask])
            acc = sum(intersection) / (sum(target) + 1e-10)

            m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "Test: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = np.mean(iou_class)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class ClsTester(TesterBase):
    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        for i, input_dict in enumerate(self.test_loader):
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            end = time.time()
            with torch.no_grad():
                output_dict = self.model(input_dict)
            output = output_dict["cls_logits"]
            pred = output.max(1)[1]
            label = input_dict["category"]
            intersection, union, target = intersection_and_union_gpu(
                pred, label, self.cfg.data.num_classes, self.cfg.data.ignore_index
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
            intersection_meter.update(intersection), union_meter.update(
                union
            ), target_meter.update(target)

            accuracy = sum(intersection_meter.val) / (sum(target_meter.val) + 1e-10)
            batch_time.update(time.time() - end)

            logger.info(
                "Test: [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {accuracy:.4f} ".format(
                    i + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    accuracy=accuracy,
                )
            )

        iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
        accuracy_class = intersection_meter.sum / (target_meter.sum + 1e-10)
        mIoU = np.mean(iou_class)
        mAcc = np.mean(accuracy_class)
        allAcc = sum(intersection_meter.sum) / (sum(target_meter.sum) + 1e-10)
        logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                mIoU, mAcc, allAcc
            )
        )

        for i in range(self.cfg.data.num_classes):
            logger.info(
                "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                    idx=i,
                    name=self.cfg.data.names[i],
                    iou=iou_class[i],
                    accuracy=accuracy_class[i],
                )
            )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


@TESTERS.register_module()
class ClsVotingTester(TesterBase):
    def __init__(
        self,
        num_repeat=100,
        metric="allAcc",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_repeat = num_repeat
        self.metric = metric
        self.best_idx = 0
        self.best_record = None
        self.best_metric = 0

    def test(self):
        for i in range(self.num_repeat):
            logger = get_root_logger()
            logger.info(f">>>>>>>>>>>>>>>> Start Evaluation {i + 1} >>>>>>>>>>>>>>>>")
            record = self.test_once()
            if comm.is_main_process():
                if record[self.metric] > self.best_metric:
                    self.best_record = record
                    self.best_idx = i
                    self.best_metric = record[self.metric]
                info = f"Current best record is Evaluation {i + 1}: "
                for m in self.best_record.keys():
                    info += f"{m}: {self.best_record[m]:.4f} "
                logger.info(info)

    def test_once(self):
        logger = get_root_logger()
        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        target_meter = AverageMeter()
        record = {}
        self.model.eval()

        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            voting_list = data_dict.pop("voting_list")
            category = data_dict.pop("category")
            data_name = data_dict.pop("name")
            # pred = torch.zeros([1, self.cfg.data.num_classes]).cuda()
            # for i in range(len(voting_list)):
            #     input_dict = voting_list[i]
            #     for key in input_dict.keys():
            #         if isinstance(input_dict[key], torch.Tensor):
            #             input_dict[key] = input_dict[key].cuda(non_blocking=True)
            #     with torch.no_grad():
            #         pred += F.softmax(self.model(input_dict)["cls_logits"], -1)
            input_dict = collate_fn(voting_list)
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                pred = F.softmax(self.model(input_dict)["cls_logits"], -1).sum(
                    0, keepdim=True
                )
            pred = pred.max(1)[1].cpu().numpy()
            intersection, union, target = intersection_and_union(
                pred, category, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            target_meter.update(target)
            record[data_name] = dict(intersection=intersection, target=target)
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))
            batch_time.update(time.time() - end)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) ".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)
            accuracy_class = intersection / (target + 1e-10)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info("Val result: mAcc/allAcc {:.4f}/{:.4f}".format(mAcc, allAcc))
            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        accuracy=accuracy_class[i],
                    )
                )
            return dict(mAcc=mAcc, allAcc=allAcc)

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class PartSegTester(TesterBase):
    def test(self):
        test_dataset = self.test_loader.dataset
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()

        num_categories = len(self.test_loader.dataset.categories)
        iou_category, iou_count = np.zeros(num_categories), np.zeros(num_categories)
        self.model.eval()

        save_path = os.path.join(
            self.cfg.save_path, "result", "test_epoch{}".format(self.cfg.test_epoch)
        )
        make_dirs(save_path)

        for idx in range(len(test_dataset)):
            end = time.time()
            data_name = test_dataset.get_data_name(idx)

            data_dict_list, label = test_dataset[idx]
            pred = torch.zeros((label.size, self.cfg.data.num_classes)).cuda()
            batch_num = int(np.ceil(len(data_dict_list) / self.cfg.batch_size_test))
            for i in range(batch_num):
                s_i, e_i = i * self.cfg.batch_size_test, min(
                    (i + 1) * self.cfg.batch_size_test, len(data_dict_list)
                )
                input_dict = collate_fn(data_dict_list[s_i:e_i])
                for key in input_dict.keys():
                    if isinstance(input_dict[key], torch.Tensor):
                        input_dict[key] = input_dict[key].cuda(non_blocking=True)
                with torch.no_grad():
                    pred_part = self.model(input_dict)["cls_logits"]
                    pred_part = F.softmax(pred_part, -1)
                if self.cfg.empty_cache:
                    torch.cuda.empty_cache()
                pred_part = pred_part.reshape(-1, label.size, self.cfg.data.num_classes)
                pred = pred + pred_part.total(dim=0)
                logger.info(
                    "Test: {} {}/{}, Batch: {batch_idx}/{batch_num}".format(
                        data_name,
                        idx + 1,
                        len(test_dataset),
                        batch_idx=i,
                        batch_num=batch_num,
                    )
                )
            pred = pred.max(1)[1].data.cpu().numpy()

            category_index = data_dict_list[0]["cls_token"]
            category = self.test_loader.dataset.categories[category_index]
            parts_idx = self.test_loader.dataset.category2part[category]
            parts_iou = np.zeros(len(parts_idx))
            for j, part in enumerate(parts_idx):
                if (np.sum(label == part) == 0) and (np.sum(pred == part) == 0):
                    parts_iou[j] = 1.0
                else:
                    i = (label == part) & (pred == part)
                    u = (label == part) | (pred == part)
                    parts_iou[j] = np.sum(i) / (np.sum(u) + 1e-10)
            iou_category[category_index] += parts_iou.mean()
            iou_count[category_index] += 1

            batch_time.update(time.time() - end)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} "
                "({batch_time.avg:.3f}) ".format(
                    data_name, idx + 1, len(self.test_loader), batch_time=batch_time
                )
            )

        ins_mIoU = iou_category.sum() / (iou_count.sum() + 1e-10)
        cat_mIoU = (iou_category / (iou_count + 1e-10)).mean()
        logger.info(
            "Val result: ins.mIoU/cat.mIoU {:.4f}/{:.4f}.".format(ins_mIoU, cat_mIoU)
        )
        for i in range(num_categories):
            logger.info(
                "Class_{idx}-{name} Result: iou_cat/num_sample {iou_cat:.4f}/{iou_count:.4f}".format(
                    idx=i,
                    name=self.test_loader.dataset.categories[i],
                    iou_cat=iou_category[i] / (iou_count[i] + 1e-10),
                    iou_count=int(iou_count[i]),
                )
            )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


@TESTERS.register_module()
class InsSegTester(TesterBase):
    """
    Tree-only instance segmentation tester (instance label decoupled from semantic classes).

    - Instance label space is its own: a single "tree" class (configurable name/id).
    - We do NOT use cfg.data.names for instance class naming anymore.
    - Model must output in TEST mode:
        output_dict["seg_logits"] : (N, K) semantic logits per point
        output_dict["pred_masks"]: (P, N) predicted instance masks (binary after thresholding upstream)
        output_dict["pred_scores"]:(P,)   confidence per predicted instance
    """

    def __init__(
        self,
        segment_ignore_index,
        instance_ignore_index,
        instance_label_name: str = "tree",  # name used in logs/metrics
        instance_class_id: int = 1,         # numeric id for exporters (txt/json)
        compute_instance_confusion_matrix: bool = False,
        save_instance_confusion_matrix: bool = True,
        instance_confusion_iou_thr: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

        # Instance class namespace (decoupled from semantic)
        self.instance_label_name = str(instance_label_name)
        self.instance_class_id = int(instance_class_id)
        self.valid_class_names = [self.instance_label_name]

        # Optional regular 2x2 instance confusion matrix (instance-level TP/FP/FN).
        self.compute_instance_confusion_matrix = bool(compute_instance_confusion_matrix)
        self.save_instance_confusion_matrix = bool(save_instance_confusion_matrix)
        self.instance_confusion_iou_thr = float(instance_confusion_iou_thr)

        # AP thresholds and filters
        self.overlaps = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
        self.min_region_sizes = 100
        self.distance_threshes = float("inf")
        self.distance_confs = -float("inf")


    def _instance_confusion_regular_2x2(self, pred_list, gt_list, iou_thr=0.5):
        """
        Standard 2x2 confusion over instances (not points): rows=GT[bg,tree], cols=Pred[bg,tree].
        For one-class instance segmentation, TN is typically undefined -> reported as 0.
        """
        if gt_list is None:
            gt_list = []
        if pred_list is None:
            pred_list = []

        gt_id2idx = {int(g["instance_id"]): i for i, g in enumerate(gt_list)}
        gt_matched = np.zeros(len(gt_list), dtype=bool)

        tp = 0
        fp = 0

        for p in pred_list:
            best_iou = 0.0
            best_gti = -1
            p_count = float(p.get("vert_count", 0))
            for mg in p.get("matched_gt", []) or []:
                gt_id = int(mg.get("instance_id", -1))
                gti = gt_id2idx.get(gt_id, None)
                if gti is None:
                    continue
                inter = float(mg.get("intersection", 0))
                g_count = float(gt_list[gti].get("vert_count", 0))
                union = g_count + p_count - inter
                iou = inter / max(union, 1.0)
                if iou > best_iou:
                    best_iou = iou
                    best_gti = gti

            if best_iou >= float(iou_thr) and best_gti >= 0 and not gt_matched[best_gti]:
                tp += 1
                gt_matched[best_gti] = True
            else:
                fp += 1

        fn = int((~gt_matched).sum())
        tn = 0

        # rows=GT(bg,tree), cols=Pred(bg,tree)
        cm = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
        return cm, dict(TN=tn, FP=fp, FN=fn, TP=tp)

    def _write_instance_confusion_regular_2x2(self, data_name: str, cm2: np.ndarray, stats: dict):
        """Write regular 2x2 confusion matrix and summary metrics for instance segmentation."""
        out_dir = os.path.join(self.cfg.save_path, "result", "instance_confusion")
        os.makedirs(out_dir, exist_ok=True)

        raw_path = os.path.join(out_dir, f"{data_name}_instance_confusion_regular_2x2.csv")
        metrics_path = os.path.join(out_dir, f"{data_name}_instance_confusion_regular_2x2_metrics.csv")

        header = "gt\\pred,pred_bg,pred_tree"
        row_prefix = np.asarray(["gt_bg", "gt_tree"], dtype=object).reshape(-1, 1)
        raw_out = np.concatenate([row_prefix, cm2.astype(object)], axis=1)
        np.savetxt(raw_path, raw_out, fmt="%s", delimiter=",", header=header, comments="")

        tp = float(stats.get("TP", 0))
        fp = float(stats.get("FP", 0))
        fn = float(stats.get("FN", 0))
        tn = float(stats.get("TN", 0))
        total = tp + fp + fn + tn
        acc = (tp + tn) / max(total, 1.0)
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)

        with open(metrics_path, "w") as mf:
            mf.write("metric,value\n")
            mf.write(f"TP,{int(tp)}\n")
            mf.write(f"FP,{int(fp)}\n")
            mf.write(f"FN,{int(fn)}\n")
            mf.write(f"TN,{int(tn)}\n")
            mf.write(f"accuracy,{acc:.6f}\n")
            mf.write(f"precision,{prec:.6f}\n")
            mf.write(f"recall,{rec:.6f}\n")
            mf.write(f"f1,{f1:.6f}\n")

        return raw_path, metrics_path


    # ------------------------- Metrics helpers -------------------------
    @staticmethod
    def mask_nms(instances, iou_thr=0.5):
        """
        Simple mask-level NMS on boolean masks.
        Keeps higher-score instances and suppresses lower-score ones
        whose mask IoU with a kept instance exceeds iou_thr.
        """
        if not instances:
            return instances

        keep = []
        used = np.zeros(len(instances), dtype=bool)
        order = np.argsort([-p["confidence"] for p in instances])  # desc by score

        # Precompute areas (speeds up union)
        areas = [int(np.count_nonzero(p["mask"])) for p in instances]

        for i in order:
            if used[i]:
                continue
            keep.append(instances[i])
            used[i] = True
            mi = instances[i]["mask"]
            ai = areas[i]
            for j in order:
                if used[j]:
                    continue
                mj = instances[j]["mask"]
                inter = int(np.count_nonzero(mi & mj))
                if inter == 0:
                    continue
                # IoU = inter / (ai + aj - inter)
                iou = inter / max(ai + areas[j] - inter, 1)
                if iou > iou_thr:
                    used[j] = True
        return keep
    

    # ------------------------- Metrics helpers -------------------------
    @staticmethod
    def mask_nms_gpu(instances, iou_thr=0.5, device=None):
        """
        GPU NMS for boolean masks stored in instances[i]["mask"] and scores in
        instances[i]["confidence"]. Keeps dict fields, just prunes the list.
        Safe with masks as numpy arrays OR torch tensors; converts on the fly.
        """
        import torch

        if not instances:
            return instances
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Stack masks to (P, N) float tensor on device
        masks = torch.stack([
            torch.as_tensor(p["mask"], dtype=torch.float32, device=device)
            for p in instances
        ], dim=0)  # (P, N)

        scores = torch.tensor(
            [float(p["confidence"]) for p in instances],
            dtype=torch.float32, device=device
        )  # (P,)
        print(f"[NMS] stacked masks device={masks.device}, scores device={scores.device}")


        areas = masks.sum(dim=1)                         # (P,)
        order = torch.argsort(scores, descending=True)   # (P,)
        suppressed = torch.zeros(len(instances), dtype=torch.bool, device=device)
        keep_idx = []

        # Greedy NMS without materializing full (P,P) IoU
        while order.numel() > 0:
            i = order[0].item()
            keep_idx.append(i)
            suppressed[i] = True
            if order.numel() == 1:
                break
            rest = order[1:]

            # Vectorized intersections with remaining
            inter = (masks[rest] * masks[i]).sum(dim=1)     # (R,)
            union = (areas[i] + areas[rest] - inter).clamp_min(1.0)
            iou = inter / union
            over = iou > iou_thr

            suppressed[rest[over]] = True
            order = order[~suppressed[order]]

        keep = set(keep_idx)
        return [instances[i] for i in range(len(instances)) if i in keep]

    def mask_nms_auto(self, instances, iou_thr=0.5, device=None):
        """
        Wrapper that chooses device, times NMS, and logs what ran where.
        Env var overrides:
        POINTCEPT_FORCE_CPU_NMS=1  -> force CPU path
        POINTCEPT_FORCE_GPU_NMS=1  -> force GPU path (errors fall back to CPU)
        """
        import os, time, torch
        logger = get_root_logger()

        if not instances:
            return instances

        force_cpu = os.getenv("POINTCEPT_FORCE_CPU_NMS", "0") == "1"
        force_gpu = os.getenv("POINTCEPT_FORCE_GPU_NMS", "0") == "1"

        # Pick device
        if device is None:
            if force_cpu:
                dev = torch.device("cpu")
            elif torch.cuda.is_available():
                dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            else:
                dev = torch.device("cpu")
        else:
            dev = torch.device(device)

        # Try GPU path if requested/available
        if dev.type == "cuda" or force_gpu:
            t0 = time.perf_counter()
            try:
                out = self.mask_nms_gpu(instances, iou_thr=iou_thr, device=str(dev))
                torch.cuda.synchronize(dev)  # accurate timing
                dt = (time.perf_counter() - t0) * 1000.0
                P = len(instances)
                N = int(instances[0]["mask"].numel()) if hasattr(instances[0]["mask"], "numel") else -1
                logger.info(f"[NMS] device={dev} path=gpu P={P} N={N} time={dt:.2f} ms")
                return out
            except Exception as e:
                dt = (time.perf_counter() - t0) * 1000.0
                logger.warning(f"[NMS] GPU path failed after {dt:.2f} ms ({type(e).__name__}: {e}). Falling back to CPU.")

        # CPU fallback / forced
        t0 = time.perf_counter()
        out = self.mask_nms(instances, iou_thr=iou_thr)
        dt = (time.perf_counter() - t0) * 1000.0
        P = len(instances)
        N = int(instances[0]["mask"].numel()) if hasattr(instances[0]["mask"], "numel") else -1
        logger.info(f"[NMS] device=cpu path=cpu P={P} N={N} time={dt:.2f} ms")
        
        return out


    def prf_coverage(self, scenes, iou_thr=0.5, return_both=True):
        """
        Precision / Recall / F1 as before; add FF3D-style coverage:
        - FF3D Cov: for EACH GT instance, best IoU with ANY prediction; average over ALL GT.
            (No IoU threshold; missed GT contribute 0.)
        - TP-only Cov (legacy): average IoU only over TP matches with IoU >= iou_thr.
        """
        cls_names = self.valid_class_names
        K = len(cls_names)

        tp = np.zeros(K, dtype=np.int64)
        fp = np.zeros(K, dtype=np.int64)
        fn = np.zeros(K, dtype=np.int64)

        # legacy coverage accumulators (TP-only, IoU >= thr)
        cov_sum_tp = np.zeros(K, dtype=np.float64)
        cov_cnt_tp = np.zeros(K, dtype=np.int64)

        # FF3D coverage accumulators (per GT best IoU, no threshold)
        cov_sum_ff3d = np.zeros(K, dtype=np.float64)
        gt_cnt_ff3d  = np.zeros(K, dtype=np.int64)

        name2idx = {n: i for i, n in enumerate(cls_names)}

        for scene in scenes:
            pred = scene["pred"]  # dict: class_name -> list[pred_inst]
            gt   = scene["gt"]    # dict: class_name -> list[gt_inst]

            for cname in cls_names:
                ci = name2idx[cname]
                gt_list   = gt[cname]        # list[dict], each has "instance_id", "vert_count", ...
                pred_list = pred[cname]      # list[dict], each has "matched_gt": list[dict with 'intersection']

                # ---------- FF3D coverage prepass: best IoU per GT over ALL predictions ----------
                # build map GT id -> index
                gt_id2idx = {g["instance_id"]: i for i, g in enumerate(gt_list)}
                # initialize best IoU array for EACH GT (zeros -> missed GT stay 0)
                best_iou_per_gt = np.zeros(len(gt_list), dtype=np.float64)

                # use intersections already computed in pred["matched_gt"]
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

                # accumulate FF3D coverage: mean over ALL GT (zeros included)
                if len(best_iou_per_gt) > 0:
                    cov_sum_ff3d[ci] += best_iou_per_gt.sum()
                    gt_cnt_ff3d[ci]  += len(best_iou_per_gt)

                # ---------- Your original TP/FP/FN + legacy coverage path ----------
                gt_matched = np.zeros(len(gt_list), dtype=bool)

                for p in pred_list:
                    # find best IoU against GT using p["matched_gt"]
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
                            # legacy (TP-only) coverage
                            cov_sum_tp[ci] += best_iou
                            cov_cnt_tp[ci] += 1
                        else:
                            fp[ci] += 1
                    else:
                        fp[ci] += 1

                fn[ci] += int((~gt_matched).sum())

        # --- finalize P/R/F1 ---
        precision = np.divide(tp, (tp + fp) + 1e-10)
        recall    = np.divide(tp, (tp + fn) + 1e-10)
        f1        = np.where((precision + recall) > 0,
                            2 * precision * recall / (precision + recall),
                            0.0)

        # coverages
        coverage_tp    = np.divide(cov_sum_tp, cov_cnt_tp + 1e-10)
        coverage_ff3d  = np.divide(cov_sum_ff3d, gt_cnt_ff3d + 1e-10)

        # micro overall (single class anyway)
        tp_all, fp_all, fn_all = tp.sum(), fp.sum(), fn.sum()
        p_all = tp_all / (tp_all + fp_all + 1e-10)
        r_all = tp_all / (tp_all + fn_all + 1e-10)
        f1_all = 2 * p_all * r_all / (p_all + r_all + 1e-10)

        cov_all_tp   = (cov_sum_tp.sum()   / (cov_cnt_tp.sum()   + 1e-10)) if cov_cnt_tp.sum()   > 0 else 0.0
        cov_all_ff3d = (cov_sum_ff3d.sum() / (gt_cnt_ff3d.sum()  + 1e-10)) if gt_cnt_ff3d.sum()  > 0 else 0.0

        if return_both:
            return dict(
                per_class=dict(zip(
                    cls_names,
                    zip(precision, recall, f1, coverage_ff3d, coverage_tp)  # (P, R, F1, Cov_ff3d, Cov_tp)
                )),
                overall=dict(
                    P=p_all, R=r_all, F1=f1_all,
                    Cov_ff3d=cov_all_ff3d, Cov_tp=cov_all_tp
                ),
            )
        else:
            # FF3D-only coverage
            return dict(
                per_class=dict(zip(cls_names, zip(precision, recall, f1, coverage_ff3d))),
                overall=(p_all, r_all, f1_all, cov_all_ff3d),
            )


    # ------------------------------ Test loop ------------------------------

    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation (tree-only, decoupled) >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()

        self.model.eval()
        scenes = []

        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_name = data_dict.pop("name")

            for key in list(data_dict.keys()):
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].cuda(non_blocking=True)

            with torch.no_grad():
                output_dict = self.model(data_dict)
                
                # Extract ISA anchor coordinates if available
                isa_anchor_coords = None
                if "isa_anchor_coords" in output_dict and output_dict["isa_anchor_coords"]:
                    if output_dict["isa_anchor_coords"][0] is not None:
                        isa_anchor_coords = output_dict["isa_anchor_coords"][0].cpu().numpy()  # (Q, 3)
                
                # we still read GT semantic/instance to build masks for matching & ignore
                segment  = data_dict.get("origin_segment", data_dict.get("segment"))
                instance = data_dict.get("origin_instance", data_dict.get("instance"))

                # Optional: remap predictions to origin resolution
                reverse = None
                if ("origin_coord" in data_dict) and ("offset" in data_dict):
                    reverse, _ = pointops.knn_query(
                        1,
                        data_dict["coord"].float(),
                        data_dict["offset"].int(),
                        data_dict["origin_coord"].float(),
                        data_dict["origin_offset"].int(),
                    )
                    reverse = reverse.cpu().flatten().long()

                    # instance preds
                    if "pred_masks" in output_dict:
                        output_dict["pred_masks"]  = output_dict["pred_masks"][:, reverse].cpu()
                    if "pred_scores" in output_dict:
                        output_dict["pred_scores"] = output_dict["pred_scores"].cpu()

                    # semantic logits
                    if "seg_logits" in output_dict:
                        output_dict["seg_logits"] = output_dict["seg_logits"][reverse].cpu()

                    segment  = data_dict["origin_segment"]
                    instance = data_dict["origin_instance"]
                else:
                    # ensure CPU for dumps
                    if "seg_logits" in output_dict:
                        output_dict["seg_logits"] = output_dict["seg_logits"].cpu()

               
                # ---------- Per-point SEMANTIC dump (from seg_logits) ----------
                # Columns: x y z semantic_id conf
                if "seg_logits" in output_dict:
                    seg_logits = output_dict["seg_logits"].float()  # (N, K)
                    if seg_logits.numel() > 0:
                        seg_prob, seg_pred = torch.softmax(seg_logits, dim=-1).max(dim=-1)  # (N,), (N,)

                        if "origin_coord" in data_dict:
                            origin_xyz = data_dict["origin_coord"].cpu().numpy()
                        else:
                            origin_xyz = data_dict["coord"].cpu().numpy()

                        # Prepare GT semantic (aligned to origin/full coords)
                        try:
                            if isinstance(segment, torch.Tensor):
                                seg_gt_arr = segment.cpu().numpy()
                            else:
                                seg_gt_arr = np.asarray(segment)
                        except Exception:
                            seg_gt_arr = None

                        N_pts = origin_xyz.shape[0]
                        if seg_gt_arr is None or seg_gt_arr.shape[0] != N_pts:
                            logger.warning(f"semantic GT missing or shape mismatch for {data_name} ({None if seg_gt_arr is None else seg_gt_arr.shape} != {N_pts}). Filling GT with -1.")
                            seg_gt_col = np.full((N_pts, 1), -1, dtype=np.int32)
                        else:
                            seg_gt_col = seg_gt_arr.reshape(-1, 1).astype(np.int32)

                        dump_sem = np.concatenate([
                            origin_xyz,
                            seg_pred.cpu().view(-1, 1).numpy().astype(np.int32),
                            seg_prob.cpu().view(-1, 1).numpy().astype(np.float32),
                            seg_gt_col,
                        ], axis=1)

                        save_txt_sem = os.path.join(self.cfg.save_path, "result", f"{data_name}_pred_semantic_pointwise.txt")
                        os.makedirs(os.path.dirname(save_txt_sem), exist_ok=True)
                        # x y z semantic_id conf semantic_gt
                        header_sem = 'x,y,z,semantic_pred,conf,semantic_gt'
                        np.savetxt(save_txt_sem, dump_sem, fmt="%.6f %.6f %.6f %d %.4f %d", header=header_sem, comments='')
                        logger.info(f"wrote per-point SEMANTIC file: {save_txt_sem}")
                # ---------- END semantic dump ----------
                
                # ---------- Query dump (ISA anchors or centroids) ----------
                if "pred_masks" in output_dict and "pred_scores" in output_dict:
                    P = output_dict["pred_masks"].shape[0]
                    coords = data_dict.get("origin_coord", data_dict["coord"])
                    if isinstance(coords, torch.Tensor):
                        coords = coords.cpu().numpy()
                    
                    query_data = []
                    for i in range(P):
                        mask = output_dict["pred_masks"][i].cpu().numpy() if isinstance(output_dict["pred_masks"][i], torch.Tensor) else output_dict["pred_masks"][i]
                        mask_size = int((mask != 0).sum())
                        score = float(output_dict["pred_scores"][i])
                        
                        # Use ISA anchor if available, else compute centroid
                        if isa_anchor_coords is not None and i < len(isa_anchor_coords):
                            x, y, z = isa_anchor_coords[i]
                        elif mask_size > 0:
                            mask_pts = coords[(mask != 0)]
                            x, y, z = mask_pts.mean(axis=0)
                        else:
                            x, y, z = 0.0, 0.0, 0.0
                        
                        query_data.append([x, y, z, i, score, mask_size])
                    
                    query_file = os.path.join(self.cfg.save_path, "result", f"{data_name}_all_queries.txt")
                    os.makedirs(os.path.dirname(query_file), exist_ok=True)
                    np.savetxt(query_file, np.array(query_data), 
                               fmt="%.6f %.6f %.6f %d %.6f %d",
                               header="x,y,z,query_id,confidence,mask_size", comments='')
                    src = "ISA_anchors" if isa_anchor_coords is not None else "centroids"
                    logger.info(f"wrote queries ({P} total, {src}): {query_file}")
                # ---------- END query dump ----------

                gt_instances, pred_instance = self.associate_instances(
                    output_dict, segment, instance
                )

                # --- NMS dedup on predicted instances (scene level) ---
                key = self.instance_label_name
                before_cnt = len(pred_instance.get(key, []))
                pred_instance[key] = self.mask_nms_auto(pred_instance.get(key, []), iou_thr=0.5)
                after_cnt = len(pred_instance[key])
                logger.info(f"NMS removed {before_cnt - after_cnt} overlapped instances in '{data_name}'")

                # Clean GT links to suppressed preds (avoid stale UUIDs in evaluator)
                kept_uuids = {p["uuid"] for p in pred_instance[key]}
                for gt in gt_instances[key]:
                    if "matched_pred" in gt:
                        gt["matched_pred"] = [mp for mp in gt["matched_pred"] if mp.get("uuid") in kept_uuids]

                # (CSV writing moved down to after per-point assignment/export so remapped ids
                # match the per-point file.)


                # Build per-point labels from kept instances (continuous ids 1..P_kept)
                if "origin_coord" in data_dict:
                    xyz_src = data_dict["origin_coord"].cpu().numpy()
                else:
                    xyz_src = data_dict["coord"].cpu().numpy()

                P_kept = len(pred_instance[key])
                N = xyz_src.shape[0]

                if P_kept == 0:
                    pred_inst_id  = np.zeros((N,), dtype=np.int32)
                    pred_inst_cls = np.zeros((N,), dtype=np.int32)
                    pred_conf_pt  = np.zeros((N,), dtype=np.float32)
                    # no kept instances -> no winning points
                    for p in pred_instance[key]:
                        p["winning_points"] = 0
                else:
                    # --- SAFE conversion: torch.Tensor -> numpy ---
                    masks_list = []
                    scores_list = []
                    for p in pred_instance[key]:
                        mk = p["mask"]
                        # convert any torch tensor to numpy
                        if isinstance(mk, torch.Tensor):
                            mk = mk.detach().cpu().numpy()
                        else:
                            mk = np.asarray(mk)  # ensures numpy array
                        masks_list.append(mk.astype(np.float32))           # (N,)
                        scores_list.append(float(p["confidence"]))         # scalar

                    masks_kept  = np.stack(masks_list, axis=0)            # (P_kept, N)
                    scores_kept = np.asarray(scores_list, dtype=np.float32)  # (P_kept,)

                    # weight = score * mask; assign each point to best-scoring kept instance
                    weighted = masks_kept * scores_kept[:, None]          # (P_kept, N)
                    best_inst = np.argmax(weighted, axis=0)               # (N,)
                    best_val  = weighted[best_inst, np.arange(N)]         # (N,)
                    # only keep if inside the chosen mask (binary masks -> threshold 0.5)
                    bin_keep  = masks_kept[best_inst, np.arange(N)] > 0.5

                    pred_inst_id  = np.zeros((N,), dtype=np.int32)
                    pred_inst_cls = np.zeros((N,), dtype=np.int32)
                    pred_conf_pt  = best_val.astype(np.float32)

                    # instance ids are 1..P_kept in kept order
                    pred_inst_id[bin_keep]  = (best_inst[bin_keep] + 1).astype(np.int32)
                    pred_inst_cls[bin_keep] = self.instance_class_id

                    # --- Compute per-instance winning point counts (points that selected that instance) ---
                    # best_inst has shape (N,) with indices in 0..P_kept-1; restrict to kept points
                    win_counts = np.bincount(best_inst[bin_keep], minlength=P_kept)
                    for inst_idx, p in enumerate(pred_instance[key]):
                        p["winning_points"] = int(win_counts[inst_idx])

                # Prepare GT instance and GT semantic columns (align to origin/full coords)
                try:
                    if isinstance(instance, torch.Tensor):
                        inst_gt_arr = instance.cpu().numpy()
                    else:
                        inst_gt_arr = np.asarray(instance)
                except Exception:
                    inst_gt_arr = None

                try:
                    if isinstance(segment, torch.Tensor):
                        sem_gt_arr = segment.cpu().numpy()
                    else:
                        sem_gt_arr = np.asarray(segment)
                except Exception:
                    sem_gt_arr = None

                N_pts = xyz_src.shape[0]
                if inst_gt_arr is None or inst_gt_arr.shape[0] != N_pts:
                    logger.warning(f"instance GT missing or shape mismatch for {data_name} ({None if inst_gt_arr is None else inst_gt_arr.shape} != {N_pts}). Filling GT instance with -1.")
                    inst_gt_col = np.full((N_pts, 1), -1, dtype=np.int32)
                else:
                    inst_gt_col = inst_gt_arr.reshape(-1, 1).astype(np.int32)

                if sem_gt_arr is None or sem_gt_arr.shape[0] != N_pts:
                    logger.warning(f"semantic GT missing or shape mismatch for {data_name} ({None if sem_gt_arr is None else sem_gt_arr.shape} != {N_pts}). Filling GT semantic with -1.")
                    sem_gt_col = np.full((N_pts, 1), -1, dtype=np.int32)
                else:
                    sem_gt_col = sem_gt_arr.reshape(-1, 1).astype(np.int32)

                dump_inst = np.concatenate([
                    xyz_src,
                    pred_inst_id.reshape(-1, 1),
                    pred_inst_cls.reshape(-1, 1),
                    pred_conf_pt.reshape(-1, 1),
                    inst_gt_col,
                    sem_gt_col,
                ], axis=1)

                save_txt_inst = os.path.join(self.cfg.save_path, "result", f"{data_name}_pred_instance_pointwise.txt")
                os.makedirs(os.path.dirname(save_txt_inst), exist_ok=True)
                # x y z inst_id inst_class_id conf gt_inst_id gt_semantic_id
                header_inst = 'x,y,z,inst_id,inst_class_id,conf,gt_inst_id,gt_semantic_id'
                np.savetxt(save_txt_inst, dump_inst, fmt="%.10f %.10f %.10f %d %d %.4f %d %d", header=header_inst, comments='')
                logger.info(f"wrote per-point INSTANCE file (after NMS): {save_txt_inst}")

                if self.compute_instance_confusion_matrix:
                    try:
                        cm2, stats2 = self._instance_confusion_regular_2x2(
                            pred_instance.get(key, []), gt_instances.get(key, []), iou_thr=self.instance_confusion_iou_thr
                        )
                        if self.save_instance_confusion_matrix:
                            raw2_path, metrics2_path = self._write_instance_confusion_regular_2x2(
                                str(data_name), cm2, stats2
                            )
                            logger.info(f"Wrote regular 2x2 instance confusion matrix: {raw2_path}")
                            logger.info(f"Wrote regular 2x2 instance confusion metrics: {metrics2_path}")
                    except Exception as e:
                        logger.warning(f"Failed to compute/write instance confusion matrix for {data_name}: {e}")

                # ---------- Optional per-instance mask/GT point cloud dumps ----------
                if getattr(self.cfg, "debug_dump_masks", False):
                    dump_root = os.path.join(self.cfg.save_path, "result", "mask_debug", str(data_name))
                    pred_dir = os.path.join(dump_root, "pred")
                    gt_dir = os.path.join(dump_root, "gt")
                    os.makedirs(pred_dir, exist_ok=True)
                    os.makedirs(gt_dir, exist_ok=True)

                    # Pred instances (after NMS)
                    for inst_idx, p in enumerate(pred_instance[key]):
                        mk = p.get("mask")
                        if mk is None:
                            continue
                        if isinstance(mk, torch.Tensor):
                            mk = mk.detach().cpu().numpy()
                        mask_bool = mk > 0.5
                        if not np.any(mask_bool):
                            continue
                        pred_pts = xyz_src[mask_bool]
                        score = float(p.get("confidence", 0.0))
                        pred_path = os.path.join(pred_dir, f"pred_{inst_idx:03d}_conf_{score:.4f}.txt")
                        np.savetxt(pred_path, pred_pts, fmt="%.10f %.10f %.10f")

                    # GT instances
                    if inst_gt_arr is not None and inst_gt_arr.shape[0] == N_pts:
                        for gt in gt_instances.get(key, []):
                            gt_id = int(gt.get("instance_id", -1))
                            if gt_id < 0:
                                continue
                            gt_mask = inst_gt_arr == gt_id
                            if not np.any(gt_mask):
                                continue
                            gt_pts = xyz_src[gt_mask]
                            gt_path = os.path.join(gt_dir, f"gt_{gt_id}.txt")
                            np.savetxt(gt_path, gt_pts, fmt="%.10f %.10f %.10f")
                    logger.info(f"wrote mask debug dumps: {dump_root}")
                # ---------- END mask/GT dumps ----------

                # ---------- Query dump AFTER NMS (kept queries only) ----------
                if len(pred_instance[key]) > 0:
                    query_data_nms = []
                    for inst_idx, p in enumerate(pred_instance[key]):
                        # Each kept instance has: confidence, mask, centroid (if computed)
                        score = p.get("confidence", 0.0)
                        mask = p.get("mask")
                        if mask is not None:
                            if isinstance(mask, torch.Tensor):
                                mask = mask.cpu().numpy()
                            mask_size = int((mask > 0.5).sum())
                        else:
                            mask_size = 0
                        
                        # Use centroid if stored, otherwise compute from mask
                        if "centroid" in p:
                            x, y, z = p["centroid"]
                        elif mask is not None and mask_size > 0:
                            mask_pts = xyz_src[(mask > 0.5)]
                            x, y, z = mask_pts.mean(axis=0)
                        else:
                            x, y, z = 0.0, 0.0, 0.0
                        
                        query_data_nms.append([x, y, z, inst_idx, score, mask_size])
                    
                    query_file_nms = os.path.join(self.cfg.save_path, "result", f"{data_name}_queries_after_nms.txt")
                    np.savetxt(query_file_nms, np.array(query_data_nms), 
                               fmt="%.6f %.6f %.6f %d %.6f %d",
                               header="x,y,z,query_id,confidence,mask_size", comments='')
                    logger.info(f"wrote queries after NMS ({len(pred_instance[key])} kept): {query_file_nms}")
                # ---------- END query dump after NMS ----------

                # ---------- Per-tree dumps (before and after NMS) ----------
                tree_dumps_dir = os.path.join(self.cfg.save_path, "result", "tree_dumps", data_name)
                os.makedirs(os.path.join(tree_dumps_dir, "before_nms"), exist_ok=True)
                os.makedirs(os.path.join(tree_dumps_dir, "after_nms"), exist_ok=True)
                
                # Before NMS: dump all predicted instances (trees) with their query info
                if "pred_masks" in output_dict and "pred_scores" in output_dict:
                    P_before = output_dict["pred_masks"].shape[0]
                    before_summary = []
                    for i in range(P_before):
                        mask = output_dict["pred_masks"][i].cpu().numpy() if isinstance(output_dict["pred_masks"][i], torch.Tensor) else output_dict["pred_masks"][i]
                        mask_bool = (mask > 0.5)
                        num_pts = int(mask_bool.sum())
                        tree_pts = xyz_src[mask_bool] if num_pts > 0 else np.zeros((0, 3), dtype=np.float64)
                        score = float(output_dict["pred_scores"][i])

                        # Query position (ISA anchor or centroid)
                        if isa_anchor_coords is not None and i < len(isa_anchor_coords):
                            qx, qy, qz = isa_anchor_coords[i]
                        elif num_pts > 0:
                            qx, qy, qz = tree_pts.mean(axis=0)
                        else:
                            qx, qy, qz = 0.0, 0.0, 0.0

                        # Save tree points (may be empty)
                        tree_file = os.path.join(tree_dumps_dir, "before_nms", f"tree_{i:03d}.txt")
                        np.savetxt(tree_file, tree_pts, fmt="%.6f %.6f %.6f",
                                   header="x,y,z", comments='')

                        # Save query information for this tree
                        query_file = os.path.join(tree_dumps_dir, "before_nms", f"tree_{i:03d}_query.txt")
                        query_info = np.array([[i, qx, qy, qz, score, num_pts]])
                        np.savetxt(query_file, query_info,
                                   fmt="%d %.6f %.6f %.6f %.6f %d",
                                   header="query_id,x,y,z,confidence,mask_size", comments='')

                        # Record summary: tree_id, query_id, query_x, query_y, query_z, confidence, num_points
                        before_summary.append([i, i, qx, qy, qz, score, num_pts])
                    
                    # Save before NMS summary
                    if before_summary:
                        summary_file = os.path.join(tree_dumps_dir, "before_nms_summary.txt")
                        np.savetxt(summary_file, np.array(before_summary),
                                   fmt="%d %d %.6f %.6f %.6f %.6f %d",
                                   header="tree_id,query_id,query_x,query_y,query_z,confidence,num_points", comments='')
                        logger.info(f"wrote {len(before_summary)} trees before NMS to {tree_dumps_dir}/before_nms/")
                
                # After NMS: dump kept instances (trees)
                if len(pred_instance[key]) > 0:
                    after_summary = []
                    for inst_idx, p in enumerate(pred_instance[key]):
                        mask = p.get("mask")
                        if mask is not None:
                            if isinstance(mask, torch.Tensor):
                                mask = mask.cpu().numpy()
                            mask_bool = (mask > 0.5)
                            num_pts = int(mask_bool.sum())
                            
                            if num_pts > 0:
                                tree_pts = xyz_src[mask_bool]
                                score = p.get("confidence", 0.0)
                                
                                # Query position
                                if "centroid" in p:
                                    qx, qy, qz = p["centroid"]
                                else:
                                    qx, qy, qz = tree_pts.mean(axis=0)
                                
                                # Save tree points
                                tree_file = os.path.join(tree_dumps_dir, "after_nms", f"tree_{inst_idx:03d}.txt")
                                np.savetxt(tree_file, tree_pts, fmt="%.6f %.6f %.6f",
                                           header="x,y,z", comments='')
                                
                                # Save query information for this tree
                                query_file = os.path.join(tree_dumps_dir, "after_nms", f"tree_{inst_idx:03d}_query.txt")
                                query_info = np.array([[inst_idx, qx, qy, qz, score, num_pts]])
                                np.savetxt(query_file, query_info,
                                           fmt="%d %.6f %.6f %.6f %.6f %d",
                                           header="query_id,x,y,z,confidence,mask_size", comments='')
                                
                                # Record summary
                                after_summary.append([inst_idx, inst_idx, qx, qy, qz, score, num_pts])
                    
                    # Save after NMS summary
                    if after_summary:
                        summary_file = os.path.join(tree_dumps_dir, "after_nms_summary.txt")
                        np.savetxt(summary_file, np.array(after_summary),
                                   fmt="%d %d %.6f %.6f %.6f %.6f %d",
                                   header="tree_id,query_id,query_x,query_y,query_z,confidence,num_points", comments='')
                        logger.info(f"wrote {len(after_summary)} trees after NMS to {tree_dumps_dir}/after_nms/")
                # ---------- END per-tree dumps ----------

                # --- Write matched predicted->GT pairs to CSV for debugging/analysis ---
                try:
                    pairs_dir = os.path.join(self.cfg.save_path, "result", "pairs")
                    os.makedirs(pairs_dir, exist_ok=True)
                    pairs_path = os.path.join(pairs_dir, f"{data_name}_pred_gt_pairs.csv")
                    with open(pairs_path, "w") as pf:
                        # Drop original zero-based pred_instance_id to avoid confusion; keep only remapped contiguous id.
                        pf.write("pred_uuid,pred_inst_remapped_id,gt_instance_id,intersection,pred_vert_count,gt_vert_count,intersection_pct_of_pred,intersection_pct_of_gt,confidence\n")

                        # remapped per-point ids correspond to the kept pred_instance[key] order (1..P_kept)
                        remap_for_pred = {}
                        try:
                            for ridx, p in enumerate(pred_instance.get(key, [])):
                                remap_for_pred[p.get("uuid")] = ridx + 1
                        except Exception:
                            remap_for_pred = {}

                        for p in pred_instance.get(key, []):
                            pred_uuid = getattr(p.get("uuid"), "hex", None) or str(p.get("uuid"))
                            # Use only remapped id (1..P_kept after NMS). Original instance_id omitted.
                            remapped = int(remap_for_pred.get(p.get("uuid"), -1))
                            pred_vert = int(p.get("vert_count", 0))
                            conf = float(p.get("confidence", 0.0))
                            # Skip instances with zero winning points (not represented in per-point TXT file)
                            if int(p.get("winning_points", 0)) == 0:
                                continue
                            matched = p.get("matched_gt", []) or []
                            if not matched:
                                # no GT match -> percents 0.0 / -1 for gt count
                                inter = 0
                                pred_vert_safe = max(pred_vert, 1)
                                pred_pct = 0.0
                                gt_pct = -1.0
                                pf.write(f"{pred_uuid},{remapped},{-1},{inter},{pred_vert},{-1},{pred_pct:.4f},{gt_pct:.4f},{conf:.6f}\n")
                            else:
                                for mg in matched:
                                    gt_id = int(mg.get("instance_id", -1))
                                    inter = int(mg.get("intersection", 0))
                                    gt_vert = int(mg.get("vert_count", 0)) if mg.get("vert_count", None) is not None else -1
                                    pred_vert_safe = max(pred_vert, 1)
                                    gt_vert_safe = max(gt_vert, 1)
                                    pred_pct = 100.0 * inter / pred_vert_safe
                                    gt_pct = 100.0 * inter / gt_vert_safe if gt_vert > 0 else -1.0
                                    pf.write(f"{pred_uuid},{remapped},{gt_id},{inter},{pred_vert},{gt_vert},{pred_pct:.4f},{gt_pct:.4f},{conf:.6f}\n")
                    logger.info(f"Wrote pred-GT pairs CSV: {pairs_path}")
                except Exception as e:
                    logger.warning(f"Failed to write pred-GT pairs CSV for {data_name}: {e}")


            scenes.append(dict(name=str(data_name), gt=gt_instances, pred=pred_instance))
            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) ".format(
                    data_name, idx + 1, len(self.test_loader), batch_time=batch_time
                )
            )

            # Optional dataset-specific export
            if getattr(self.cfg.data.test, "type", "") == "ScanNetPPDataset":
                self.write_scannetpp_results(
                    output_dict.get("pred_scores", torch.empty(0)),
                    output_dict.get("pred_masks", torch.empty(0)),
                    self.instance_class_id,  # numeric class id we export for all instances
                    data_name,
                )

        comm.synchronize()
        scenes_sync = comm.gather(scenes, dst=0)
        scenes = [scene for scenes_ in scenes_sync for scene in scenes_]

        # --- write single aggregated CSV of all predicted->GT matched pairs (main process only) ---
        if comm.is_main_process():
            try:
                pairs_dir = os.path.join(self.cfg.save_path, "result", "pairs")
                os.makedirs(pairs_dir, exist_ok=True)
                all_pairs_path = os.path.join(pairs_dir, "all_pred_gt_pairs.csv")
                with open(all_pairs_path, "w") as af:
                    # Aggregated CSV also omits original pred_instance_id for consistency.
                    af.write("scene_name,pred_uuid,pred_inst_remapped_id,gt_instance_id,intersection,pred_vert_count,gt_vert_count,intersection_pct_of_pred,intersection_pct_of_gt,confidence,iou\n")
                    for scene in scenes:
                        scene_name = scene.get("name", "")
                        for label_name, pred_list in scene.get("pred", {}).items():
                            # build remap for this scene's preds
                            remap_for_pred = {}
                            try:
                                for ridx, p in enumerate(pred_list):
                                    remap_for_pred[p.get("uuid")] = ridx + 1
                            except Exception:
                                remap_for_pred = {}

                            for p in pred_list:
                                pred_uuid = getattr(p.get("uuid"), "hex", None) or str(p.get("uuid"))
                                # Only remapped id retained.
                                remapped = int(remap_for_pred.get(p.get("uuid"), -1))
                                pred_vert = int(p.get("vert_count", 0))
                                conf = float(p.get("confidence", 0.0))
                                # Skip winless instances for aggregated CSV consistency
                                if int(p.get("winning_points", 0)) == 0:
                                    continue
                                for mg in p.get("matched_gt", []):
                                    gt_id = int(mg.get("instance_id", -1))
                                    inter = int(mg.get("intersection", 0))
                                    gt_vert = int(mg.get("vert_count", -1)) if mg.get("vert_count", None) is not None else -1
                                    pred_vert_safe = max(pred_vert, 1)
                                    gt_vert_safe = max(gt_vert, 1)
                                    pred_pct = 100.0 * inter / pred_vert_safe
                                    gt_pct = 100.0 * inter / gt_vert_safe if gt_vert > 0 else -1.0
                                    union = pred_vert + (gt_vert if gt_vert >= 0 else 0) - inter
                                    iou = (inter / union) if union > 0 else 0.0
                                    af.write(f"{scene_name},{pred_uuid},{remapped},{gt_id},{inter},{pred_vert},{gt_vert},{pred_pct:.4f},{gt_pct:.4f},{conf:.6f},{iou:.6f}\n")
                logger.info(f"Wrote aggregated pred-GT pairs CSV: {all_pairs_path}")
            except Exception as e:
                logger.warning(f"Failed to write aggregated pred-GT pairs CSV: {e}")

        ap_scores = self.evaluate_matches(scenes)
        all_ap   = ap_scores["all_ap"]
        all_ap_50 = ap_scores["all_ap_50%"]
        all_ap_25 = ap_scores["all_ap_25%"]

        logger.info(
            "Val result (instances='{}'): mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f}.".format(
                self.instance_label_name, all_ap, all_ap_50, all_ap_25
            )
        )
        for i, label_name in enumerate(self.valid_class_names):
            ap    = ap_scores["classes"][label_name]["ap"]
            ap50  = ap_scores["classes"][label_name]["ap50%"]
            ap25  = ap_scores["classes"][label_name]["ap25%"]
            logger.info(
                "Class_{i}-{name} Result: AP/AP50/AP25 {A:.4f}/{A50:.4f}/{A25:.4f}".format(
                    i=i, name=label_name, A=ap, A50=ap50, A25=ap25
                )
            )

        prfc = self.prf_coverage(scenes, iou_thr=0.5, return_both=True)
        P_all, R_all, F1_all = prfc["overall"]["P"], prfc["overall"]["R"], prfc["overall"]["F1"]
        Cov_ff3d = prfc["overall"]["Cov_ff3d"]
        Cov_tp   = prfc["overall"]["Cov_tp"]  # optional, legacy

        logger.info(
            "PRF@0.50 for '{}': P/R/F1/CovFF3D {:.1f}/{:.1f}/{:.1f}/{:.1f} (CovTP {:.1f})".format(
                self.instance_label_name, P_all*100, R_all*100, F1_all*100, Cov_ff3d*100, Cov_tp*100
            )
        )
        # ---- Per-plot metrics (AP/mAP and PRF/Coverage) ----
        logger.info("----- Per-plot metrics -----")
        for i, scene in enumerate(scenes):
            scene_name = scene.get("name", f"scene_{i}")

            # AP/mAP per scene (reuse your evaluator on a single-scene list)
            ap_s = self.evaluate_matches([scene])
            ap_all   = ap_s["all_ap"]
            ap_50    = ap_s["all_ap_50%"]
            ap_25    = ap_s["all_ap_25%"]

            # PRF/Coverage per scene
            prfc_s = self.prf_coverage([scene], iou_thr=0.5, return_both=True)
            P_s, R_s, F1_s = prfc_s["overall"]["P"], prfc_s["overall"]["R"], prfc_s["overall"]["F1"]
            Cov_ff3d_s = prfc_s["overall"]["Cov_ff3d"]
            Cov_tp_s   = prfc_s["overall"]["Cov_tp"]

            logger.info(
                "[{}] mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f} | PRF@0.50 P/R/F1/CovFF3D {:.1f}/{:.1f}/{:.1f}/{:.1f} (CovTP {:.1f})".format(
                    scene_name, ap_all, ap_50, ap_25, P_s*100, R_s*100, F1_s*100, Cov_ff3d_s*100, Cov_tp_s*100
                )
            )


    # ------------------------ Dataset-specific writer ------------------------

    def write_scannetpp_results(
        self,
        pred_scores: torch.Tensor,
        pred_masks: torch.Tensor,
        export_class_id: int,
        data_name: str,
    ):
        # binarize (per ScanNet++ convention)
        pred_scores = pred_scores.clone()
        pred_scores[pred_scores < 0] = 0
        pred_scores[pred_scores >= 0] = 1

        save_dir = os.path.join(self.cfg.save_path, "result", "submit")
        mask_dir = os.path.join(save_dir, "predicted_masks")
        make_dirs(mask_dir)

        result_path = os.path.join(save_dir, f"{data_name}.txt")
        with open(result_path, "w") as result_file:
            for i, (score, mask) in enumerate(
                zip(
                    pred_scores.cpu().numpy(),
                    pred_masks.cpu().numpy().astype(np.uint8),
                )
            ):
                length = mask.shape[0]
                mask_ext = np.concatenate([[0], mask, [0]])
                runs = np.where(mask_ext[1:] != mask_ext[:-1])[0] + 1
                runs[1::2] -= runs[::2]
                counts = " ".join(str(x) for x in runs)
                rle = dict(length=length, counts=counts)

                mask_path = os.path.join(mask_dir, f"{data_name}_{i:03d}.json")
                relative_path = os.path.join("predicted_masks", f"{data_name}_{i:03d}.json")
                with open(mask_path, "w") as mask_file:
                    json.dump(rle, mask_file, indent=2)
                result_file.write(f"{relative_path} {export_class_id} {float(score):.3f}\n")

    # ------------------------ Association & evaluation ------------------------

    def associate_instances(self, pred: Dict, segment: torch.Tensor, instance: torch.Tensor):
        """
        Build GT and Pred instance dicts keyed by the decoupled instance label name.
        """
        segment = segment.cpu().numpy()
        instance = instance.cpu().numpy()

        # Points whose semantic label is in ignore_index are void; used for FP-ignore proportion
        void_mask = np.in1d(segment, self.segment_ignore_index)

        key_name = self.instance_label_name

        # ---- GT instances (all into single key) ----
        gt_instances = {key_name: []}
        instance_ids, idx, counts = np.unique(instance, return_index=True, return_counts=True)
        for i in range(len(instance_ids)):
            if instance_ids[i] == self.instance_ignore_index:
                continue
            gt_inst = dict()
            gt_inst["instance_id"] = int(instance_ids[i])
            gt_inst["segment_id"] = self.instance_class_id  # numeric id for exporters/ignore checks
            gt_inst["dist_conf"] = 0.0
            gt_inst["med_dist"] = -1.0
            gt_inst["vert_count"] = int(counts[i])
            gt_inst["matched_pred"] = []
            gt_instances[key_name].append(gt_inst)

        # ---- Pred instances (all into single key) ----
        pred_instances = {key_name: []}
        if ("pred_masks" in pred) and ("pred_scores" in pred):
            P = pred["pred_masks"].shape[0]
            instance_id = 0
            for i in range(P):
                pred_inst = dict()
                pred_inst["uuid"] = uuid4()
                pred_inst["instance_id"] = instance_id
                pred_inst["segment_id"] = self.instance_class_id
                pred_inst["confidence"] = float(pred["pred_scores"][i])
                mk = (pred["pred_masks"][i] != 0)   # torch.Tensor (cpu is fine)
                if not torch.is_tensor(mk):
                    mk = torch.as_tensor(mk)
                mk = mk.to(torch.bool)

                pred_inst["mask"] = mk  # keep as torch.BoolTensor (CPU)
                pred_inst["vert_count"] = int(mk.sum().item())

                # void_mask is numpy above; convert once for this op on CPU
                void_mask_t = torch.from_numpy(void_mask).to(mk.device)
                pred_inst["void_intersection"] = int((void_mask_t & mk).sum().item())


                if pred_inst["vert_count"] < self.min_region_sizes:
                    continue

                matched_gt = []
                for gt_idx, gt_inst in enumerate(gt_instances[key_name]):
                    inter = int(np.count_nonzero(
                        np.logical_and(instance == gt_inst["instance_id"], pred_inst["mask"])
                    ))
                    if inter > 0:
                        gt_copy = gt_inst.copy()
                        pred_copy = pred_inst.copy()
                        gt_copy["intersection"] = inter
                        pred_copy["intersection"] = inter
                        matched_gt.append(gt_copy)
                        gt_inst["matched_pred"].append(pred_copy)
                pred_inst["matched_gt"] = matched_gt
                pred_instances[key_name].append(pred_inst)
                instance_id += 1

        return gt_instances, pred_instances

    def evaluate_matches(self, scenes):
        overlaps = self.overlaps
        min_region_sizes = [self.min_region_sizes]
        dist_threshes = [self.distance_threshes]
        dist_confs = [self.distance_confs]

        ap_table = np.zeros(
            (len(dist_threshes), len(self.valid_class_names), len(overlaps)), float
        )

        for di, (min_region_size, distance_thresh, distance_conf) in enumerate(
            zip(min_region_sizes, dist_threshes, dist_confs)
        ):
            for oi, overlap_th in enumerate(overlaps):
                pred_visited = {}
                for scene in scenes:
                    for _ in scene["pred"]:
                        for label_name in self.valid_class_names:
                            for p in scene["pred"][label_name]:
                                if "uuid" in p:
                                    pred_visited[p["uuid"]] = False

                for li, label_name in enumerate(self.valid_class_names):
                    y_true = np.empty(0)
                    y_score = np.empty(0)
                    hard_false_negatives = 0
                    has_gt = False
                    has_pred = False

                    for scene in scenes:
                        pred_instances = scene["pred"][label_name]
                        gt_instances = scene["gt"][label_name]

                        # filter small/invalid GT
                        gt_instances = [
                            gt for gt in gt_instances
                            if gt["vert_count"] >= min_region_size
                            and gt["med_dist"] <= distance_thresh
                            and gt["dist_conf"] >= distance_conf
                        ]
                        if gt_instances:
                            has_gt = True
                        if pred_instances:
                            has_pred = True

                        cur_true  = np.ones(len(gt_instances))
                        cur_score = np.ones(len(gt_instances)) * (-float("inf"))
                        cur_match = np.zeros(len(gt_instances), dtype=bool)

                        # greedy match
                        for gti, gt in enumerate(gt_instances):
                            found_match = False
                            for pred in gt["matched_pred"]:
                                if pred_visited[pred["uuid"]]:
                                    continue
                                overlap = float(pred["intersection"]) / (
                                    gt["vert_count"] + pred["vert_count"] - pred["intersection"]
                                )
                                if overlap > overlap_th:
                                    conf = pred["confidence"]
                                    if cur_match[gti]:
                                        max_score = max(cur_score[gti], conf)
                                        min_score = min(cur_score[gti], conf)
                                        cur_score[gti] = max_score
                                        cur_true  = np.append(cur_true, 0)
                                        cur_score = np.append(cur_score, min_score)
                                        cur_match = np.append(cur_match, True)
                                    else:
                                        found_match = True
                                        cur_match[gti] = True
                                        cur_score[gti] = conf
                                        pred_visited[pred["uuid"]] = True
                            if not found_match:
                                hard_false_negatives += 1

                        # keep matched GT entries
                        cur_true  = cur_true[cur_match]
                        cur_score = cur_score[cur_match]

                        # non-matched preds as FP (ignore proportion logic preserved)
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
                                    # keep this branch so void/ignore semantics still reduce FP impact
                                    if gt["segment_id"] in self.segment_ignore_index:
                                        num_ignore += gt["intersection"]
                                    if (
                                        gt["vert_count"] < min_region_size
                                        or gt["med_dist"] > distance_thresh
                                        or gt["dist_conf"] < distance_conf
                                    ):
                                        num_ignore += gt["intersection"]
                                proportion_ignore = float(num_ignore) / max(pred["vert_count"], 1)
                                if proportion_ignore <= overlap_th:
                                    cur_true  = np.append(cur_true, 0)
                                    cur_score = np.append(cur_score, pred["confidence"])

                        y_true  = np.append(y_true, cur_true)
                        y_score = np.append(y_score, cur_score)

                    # compute AP
                    if has_gt and has_pred:
                        score_arg_sort = np.argsort(y_score)
                        y_score_sorted = y_score[score_arg_sort]
                        y_true_sorted  = y_true[score_arg_sort]
                        y_true_sorted_cumsum = np.cumsum(y_true_sorted)

                        _, unique_indices = np.unique(y_score_sorted, return_index=True)
                        num_prec_recall = len(unique_indices) + 1

                        num_examples = len(y_score_sorted)
                        num_true_examples = y_true_sorted_cumsum[-1] if len(y_true_sorted_cumsum) > 0 else 0
                        precision = np.zeros(num_prec_recall)
                        recall    = np.zeros(num_prec_recall)

                        y_true_sorted_cumsum = np.append(y_true_sorted_cumsum, 0)
                        for idx_res, idx_scores in enumerate(unique_indices):
                            cumsum = y_true_sorted_cumsum[idx_scores - 1]
                            tp = num_true_examples - cumsum
                            fp = num_examples - idx_scores - tp
                            fn = cumsum + hard_false_negatives
                            p = float(tp) / (tp + fp + 1e-10)
                            r = float(tp) / (tp + fn + 1e-10)
                            precision[idx_res] = p
                            recall[idx_res]    = r

                        precision[-1] = 1.0
                        recall[-1]    = 0.0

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
        o50   = np.where(np.isclose(self.overlaps, 0.5))
        o25   = np.where(np.isclose(self.overlaps, 0.25))
        oAllBut25 = np.where(np.logical_not(np.isclose(self.overlaps, 0.25)))

        ap_scores = dict()
        ap_scores["all_ap"]     = np.nanmean(ap_table[d_inf, :, oAllBut25])
        ap_scores["all_ap_50%"] = np.nanmean(ap_table[d_inf, :, o50])
        ap_scores["all_ap_25%"] = np.nanmean(ap_table[d_inf, :, o25])
        ap_scores["classes"] = {}
        for li, label_name in enumerate(self.valid_class_names):
            ap_scores["classes"][label_name] = {}
            ap_scores["classes"][label_name]["ap"]    = np.average(ap_table[d_inf, li, oAllBut25])
            ap_scores["classes"][label_name]["ap50%"] = np.average(ap_table[d_inf, li, o50])
            ap_scores["classes"][label_name]["ap25%"] = np.average(ap_table[d_inf, li, o25])
        return ap_scores

    # --------------------------- dataloader collate ---------------------------

    @staticmethod
    def collate_fn(batch):
        # Keep batch size 1
        return batch[0]
    

