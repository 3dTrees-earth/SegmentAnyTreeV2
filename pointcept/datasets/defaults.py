"""
Default Datasets

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import os
import glob
import json
from re import split

import numpy as np
from copy import deepcopy
from torch.utils.data import Dataset
from collections.abc import Sequence

from pointcept.utils.logger import get_root_logger
from pointcept.utils.cache import shared_dict

from .builder import DATASETS, build_dataset
from .transform import Compose, TRANSFORMS


@DATASETS.register_module()
class DefaultDataset(Dataset):
    VALID_ASSETS = [
        "coord",
        "color",
        "normal",
        "strength",
        "segment",
        "instance",
        "pose",
    ]

    def __init__(
        self,
        split="train",
        data_root="data/dataset",
        transform=None,
        test_mode=False,
        test_cfg=None,
        cache=False,
        ignore_index=-1,
        loop=1,
        scene_repeats=None,  # SegmentAnyTreeV2: dict name->int or path to JSON; repeats scenes in the data list
        index_root=None,     # SegmentAnyTreeV2: spatial crop index root (SegmentAnyTreeV2.build_index); used for indexed scenes only
    ):
        super(DefaultDataset, self).__init__()
        self.data_root = data_root
        self.index_root = index_root
        self.split = split
        self.transform = Compose(transform)
        self.cache = cache
        self.ignore_index = ignore_index
        self.loop = (
            loop if not test_mode else 1
        )  # force make loop = 1 while in test mode
        self.test_mode = test_mode
        self.test_cfg = test_cfg if test_mode else None

        if test_mode:
            self.test_voxelize = TRANSFORMS.build(self.test_cfg.voxelize)
            self.test_crop = (
                TRANSFORMS.build(self.test_cfg.crop) if self.test_cfg.crop else None
            )
            self.post_transform = Compose(self.test_cfg.post_transform)
            self.aug_transform = [Compose(aug) for aug in self.test_cfg.aug_transform]

        self.data_list = self.get_data_list()
        if scene_repeats is not None and not test_mode:
            if isinstance(scene_repeats, str):
                with open(scene_repeats) as f:
                    scene_repeats = json.load(f)
            expanded = []
            for path in self.data_list:
                rep = int(scene_repeats.get(os.path.basename(path), 1))
                expanded.extend([path] * max(rep, 0))
            logger = get_root_logger()
            logger.info(
                "scene_repeats: {} scenes expanded to {} entries ({} scenes with repeat>1, max {})".format(
                    len(self.data_list), len(expanded), sum(1 for p in self.data_list if int(scene_repeats.get(os.path.basename(p), 1)) > 1),
                    max((int(v) for v in scene_repeats.values()), default=1)))
            self.data_list = expanded
        logger = get_root_logger()
        logger.info(
            "Totally {} x {} samples in {} {} set.".format(
                len(self.data_list), self.loop, os.path.basename(self.data_root), split
            )
        )

    def get_data_list(self):
        if isinstance(self.split, str):
            split_list = [self.split]
        elif isinstance(self.split, Sequence):
            split_list = self.split
        else:
            raise NotImplementedError

        data_list = []
        for split in split_list:
            if os.path.isfile(os.path.join(self.data_root, split)):
                with open(os.path.join(self.data_root, split)) as f:
                    data_list += [
                        os.path.join(self.data_root, data) for data in json.load(f)
                    ]
            else:
                data_list += glob.glob(os.path.join(self.data_root, split, "*"))
        return data_list

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        name = self.get_data_name(idx)
        split = self.get_split_name(idx)
        if getattr(self, "index_root", None) is not None:
            ip = os.path.join(self.index_root, split, name)
            if os.path.exists(os.path.join(ip, "cells.npz")):
                z = np.load(os.path.join(ip, "cells.npz"))
                return {
                    "coord": np.load(os.path.join(ip, "coord.npy"), mmap_mode="r"),
                    "segment": np.load(os.path.join(ip, "segment.npy"), mmap_mode="r"),
                    "instance": np.load(os.path.join(ip, "instance.npy"), mmap_mode="r"),
                    "_cells": {k: z[k] for k in z.files},
                    "name": name, "split": split,
                }
        if self.cache:
            cache_name = f"pointcept-{name}"
            return shared_dict(cache_name)

        data_dict = {}
        assets = os.listdir(data_path)
        for asset in assets:
            if not asset.endswith(".npy"):
                continue
            if asset[:-4] not in self.VALID_ASSETS:
                continue
            data_dict[asset[:-4]] = np.load(os.path.join(data_path, asset))
        data_dict["name"] = name
        data_dict["split"] = split

        if "coord" in data_dict.keys():
            data_dict["coord"] = data_dict["coord"].astype(np.float32)

        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"].astype(np.float32)

        if "normal" in data_dict.keys():
            data_dict["normal"] = data_dict["normal"].astype(np.float32)

        if "segment" in data_dict.keys():
            data_dict["segment"] = data_dict["segment"].reshape([-1]).astype(np.int32)
        else:
            data_dict["segment"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )

        if "instance" in data_dict.keys():
            data_dict["instance"] = data_dict["instance"].reshape([-1]).astype(np.int32)
        else:
            data_dict["instance"] = (
                np.ones(data_dict["coord"].shape[0], dtype=np.int32) * -1
            )
        return data_dict

    def get_data_name(self, idx):
        return os.path.basename(self.data_list[idx % len(self.data_list)])

    def get_split_name(self, idx):
        return os.path.basename(
            os.path.dirname(self.data_list[idx % len(self.data_list)])
        )

    def prepare_train_data(self, idx):
        # load data
        data_dict = self.get_data(idx)
        data_dict = self.transform(data_dict)
        if data_dict is None:
            # Scene was skipped (e.g. by SkipEmptyScene); retry with a random index
            return self.prepare_train_data(np.random.randint(0, len(self.data_list)))
        return data_dict

    def prepare_test_data(self, idx):
        # Assertion to catch wrong idx type early
        assert isinstance(idx, int), f"Expected idx to be int, got {type(idx)} with value {idx}"
        # load data
        data_dict = self.get_data(idx)
        # Assertion to catch wrong data_dict type early
        assert isinstance(data_dict, dict), f"Expected data_dict to be dict, got {type(data_dict)} with value {data_dict}"
        data_dict = self.transform(data_dict)
        assert isinstance(data_dict, dict), f"Expected data_dict after transform to be dict, got {type(data_dict)} with value {data_dict}"
        result_dict = dict(segment=data_dict.pop("segment"), name=data_dict.pop("name"))
        if "origin_segment" in data_dict:
            assert "inverse" in data_dict
            result_dict["origin_segment"] = data_dict.pop("origin_segment")
            result_dict["inverse"] = data_dict.pop("inverse")

        data_dict_list = []
        for aug in self.aug_transform:
            data_dict_list.append(aug(deepcopy(data_dict)))

        fragment_list = []
        for data in data_dict_list:
            if self.test_voxelize is not None:
                data_part_list = self.test_voxelize(data)
            else:
                data["index"] = np.arange(data["coord"].shape[0])
                data_part_list = [data]

            for data_part in data_part_list:
                if self.test_crop is not None:
                    cropped = self.test_crop(data_part)
                    # ensure list semantics regardless of transform output
                    if isinstance(cropped, dict):
                        data_parts = [cropped]
                    elif isinstance(cropped, list):
                        data_parts = cropped
                    else:
                        raise TypeError(f"test_crop must return dict or list, got {type(cropped)}")
                else:
                    data_parts = [data_part]

                # use extend, not +=, but both are fine for lists
                fragment_list.extend(data_parts)

        for i in range(len(fragment_list)):
            fragment_list[i] = self.post_transform(fragment_list[i])
        result_dict["fragment_list"] = fragment_list
        return result_dict

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_data(idx)
        else:
            return self.prepare_train_data(idx)

    def __len__(self):
        return len(self.data_list) * self.loop


@DATASETS.register_module()
class ConcatDataset(Dataset):
    def __init__(self, datasets, loop=1):
        super(ConcatDataset, self).__init__()
        self.datasets = [build_dataset(dataset) for dataset in datasets]
        self.loop = loop
        self.data_list = self.get_data_list()
        logger = get_root_logger()
        logger.info(
            "Totally {} x {} samples in the concat set.".format(
                len(self.data_list), self.loop
            )
        )

    def get_data_list(self):
        data_list = []
        for i in range(len(self.datasets)):
            data_list.extend(
                zip(
                    np.ones(len(self.datasets[i]), dtype=int) * i,
                    np.arange(len(self.datasets[i])),
                )
            )
        return data_list

    def get_data(self, idx):
        dataset_idx, data_idx = self.data_list[idx % len(self.data_list)]
        return self.datasets[dataset_idx][data_idx]

    def get_data_name(self, idx):
        dataset_idx, data_idx = self.data_list[idx % len(self.data_list)]
        return self.datasets[dataset_idx].get_data_name(data_idx)

    def __getitem__(self, idx):
        return self.get_data(idx)

    def __len__(self):
        return len(self.data_list) * self.loop
