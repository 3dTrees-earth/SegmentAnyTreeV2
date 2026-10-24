"""
3D point cloud augmentation

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import random
import numbers
import scipy
import scipy.ndimage
import scipy.interpolate
import scipy.stats
import numpy as np
import torch
import copy
from collections.abc import Sequence, Mapping

from pointcept.utils.registry import Registry

TRANSFORMS = Registry("transforms")


def index_operator(data_dict, index, duplicate=False):
    # index selection operator for keys in "index_valid_keys"
    # custom these keys by "Update" transform in config
    if "index_valid_keys" not in data_dict:
        data_dict["index_valid_keys"] = [
            "coord",
            "color",
            "normal",
            "superpoint",
            "strength",
            "segment",
            "instance",
        ]
    if not duplicate:
        for key in data_dict["index_valid_keys"]:
            if key in data_dict:
                data_dict[key] = data_dict[key][index]
        return data_dict
    else:
        data_dict_ = dict()
        for key in data_dict.keys():
            if key in data_dict["index_valid_keys"]:
                data_dict_[key] = data_dict[key][index]
            elif key == "index_valid_keys":
                data_dict_[key] = copy.copy(data_dict[key])
            else:
                data_dict_[key] = data_dict[key]
        return data_dict_


@TRANSFORMS.register_module()
class Collect(object):
    def __init__(self, keys, offset_keys_dict=None, **kwargs):
        """
        e.g. Collect(keys=[coord], feat_keys=[coord, color])
        """
        if offset_keys_dict is None:
            offset_keys_dict = dict(offset="coord")
        self.keys = keys
        self.offset_keys = offset_keys_dict
        self.kwargs = kwargs

    def __call__(self, data_dict):
        data = dict()
        if isinstance(self.keys, str):
            self.keys = [self.keys]
        for key in self.keys:
            data[key] = data_dict[key]
        for key, value in self.offset_keys.items():
            data[key] = torch.tensor([data_dict[value].shape[0]])
        for name, keys in self.kwargs.items():
            name = name.replace("_keys", "")
            assert isinstance(keys, Sequence)
            data[name] = torch.cat([data_dict[key].float() for key in keys], dim=1)
        return data


@TRANSFORMS.register_module()
class Copy(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict(coord="origin_coord", segment="origin_segment")
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            if isinstance(data_dict[key], np.ndarray):
                data_dict[value] = data_dict[key].copy()
            elif isinstance(data_dict[key], torch.Tensor):
                data_dict[value] = data_dict[key].clone().detach()
            else:
                data_dict[value] = copy.deepcopy(data_dict[key])
        return data_dict


@TRANSFORMS.register_module()
class Update(object):
    def __init__(self, keys_dict=None):
        if keys_dict is None:
            keys_dict = dict()
        self.keys_dict = keys_dict

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            data_dict[key] = value
        return data_dict


@TRANSFORMS.register_module()
class ToTensor(object):
    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, str):
            # note that str is also a kind of sequence, judgement should before sequence
            return data
        elif isinstance(data, int):
            return torch.LongTensor([data])
        elif isinstance(data, float):
            return torch.FloatTensor([data])
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, bool):
            return torch.from_numpy(data)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        elif isinstance(data, Mapping):
            result = {sub_key: self(item) for sub_key, item in data.items()}
            return result
        elif isinstance(data, Sequence):
            result = [self(item) for item in data]
            return result
        else:
            raise TypeError(f"type {type(data)} cannot be converted to tensor.")


@TRANSFORMS.register_module()
class NormalizeColor(object):
    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"] / 255
        return data_dict


@TRANSFORMS.register_module()
class NormalizeCoord(object):
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            # modified from pointnet2
            centroid = np.mean(data_dict["coord"], axis=0)
            data_dict["coord"] -= centroid
            m = np.max(np.sqrt(np.sum(data_dict["coord"] ** 2, axis=1)))
            data_dict["coord"] = data_dict["coord"] / m
        return data_dict


@TRANSFORMS.register_module()
class PositiveShift(object):
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            coord_min = np.min(data_dict["coord"], 0)
            data_dict["coord"] -= coord_min
        return data_dict


@TRANSFORMS.register_module()
class CenterShift(object):
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def __call__(self, data_dict):
        if "_cells" in data_dict:
            # SegmentAnyTreeV2 indexed scene: the following cylinder crop re-centres xy and subtracts the scene zmin
            return data_dict
        if "coord" in data_dict.keys():
            x_min, y_min, z_min = data_dict["coord"].min(axis=0)
            x_max, y_max, _ = data_dict["coord"].max(axis=0)
            if self.apply_z:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min]
            else:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, 0]
            data_dict["coord"] -= shift
        return data_dict


@TRANSFORMS.register_module()
class RandomShift(object):
    def __init__(self, shift=((-0.2, 0.2), (-0.2, 0.2), (0, 0))):
        self.shift = shift

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            shift_x = np.random.uniform(self.shift[0][0], self.shift[0][1])
            shift_y = np.random.uniform(self.shift[1][0], self.shift[1][1])
            shift_z = np.random.uniform(self.shift[2][0], self.shift[2][1])
            data_dict["coord"] += [shift_x, shift_y, shift_z]
        return data_dict


@TRANSFORMS.register_module()
class PointClip(object):
    def __init__(self, point_cloud_range=(-80, -80, -3, 80, 80, 1)):
        self.point_cloud_range = point_cloud_range

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            data_dict["coord"] = np.clip(
                data_dict["coord"],
                a_min=self.point_cloud_range[:3],
                a_max=self.point_cloud_range[3:],
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomDropout(object):
    def __init__(self, dropout_ratio=0.2, dropout_application_ratio=0.5):
        """
        upright_axis: axis index among x,y,z, i.e. 2 for z
        """
        self.dropout_ratio = dropout_ratio
        self.dropout_application_ratio = dropout_application_ratio

    def __call__(self, data_dict):
        if random.random() < self.dropout_application_ratio:
            n = len(data_dict["coord"])
            idx = np.random.choice(n, int(n * (1 - self.dropout_ratio)), replace=False)
            if "sampled_index" in data_dict:
                # for ScanNet data efficient, we need to make sure labeled point is sampled.
                idx = np.unique(np.append(idx, data_dict["sampled_index"]))
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx])[0]
            data_dict = index_operator(data_dict, idx)
        return data_dict


@TRANSFORMS.register_module()
class RandomRotate(object):
    def __init__(self, angle=None, center=None, axis="z", always_apply=False, p=0.5):
        self.angle = [-1, 1] if angle is None else angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.uniform(self.angle[0], self.angle[1]) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class RandomRotateTargetAngle(object):
    def __init__(
        self, angle=(1 / 2, 1, 3 / 2), center=None, axis="z", always_apply=False, p=0.75
    ):
        self.angle = angle
        self.axis = axis
        self.always_apply = always_apply
        self.p = p if not self.always_apply else 1
        self.center = center

    def __call__(self, data_dict):
        if random.random() > self.p:
            return data_dict
        angle = np.random.choice(self.angle) * np.pi
        rot_cos, rot_sin = np.cos(angle), np.sin(angle)
        if self.axis == "x":
            rot_t = np.array([[1, 0, 0], [0, rot_cos, -rot_sin], [0, rot_sin, rot_cos]])
        elif self.axis == "y":
            rot_t = np.array([[rot_cos, 0, rot_sin], [0, 1, 0], [-rot_sin, 0, rot_cos]])
        elif self.axis == "z":
            rot_t = np.array([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0], [0, 0, 1]])
        else:
            raise NotImplementedError
        if "coord" in data_dict.keys():
            if self.center is None:
                x_min, y_min, z_min = data_dict["coord"].min(axis=0)
                x_max, y_max, z_max = data_dict["coord"].max(axis=0)
                center = [(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2]
            else:
                center = self.center
            data_dict["coord"] -= center
            data_dict["coord"] = np.dot(data_dict["coord"], np.transpose(rot_t))
            data_dict["coord"] += center
        if "normal" in data_dict.keys():
            data_dict["normal"] = np.dot(data_dict["normal"], np.transpose(rot_t))
        return data_dict


@TRANSFORMS.register_module()
class RandomScale(object):
    def __init__(self, scale=None, anisotropic=False):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            scale = np.random.uniform(
                self.scale[0], self.scale[1], 3 if self.anisotropic else 1
            )
            data_dict["coord"] *= scale
        return data_dict


@TRANSFORMS.register_module()
class RandomFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            if "coord" in data_dict.keys():
                data_dict["coord"][:, 0] = -data_dict["coord"][:, 0]
            if "normal" in data_dict.keys():
                data_dict["normal"][:, 0] = -data_dict["normal"][:, 0]
        if np.random.rand() < self.p:
            if "coord" in data_dict.keys():
                data_dict["coord"][:, 1] = -data_dict["coord"][:, 1]
            if "normal" in data_dict.keys():
                data_dict["normal"][:, 1] = -data_dict["normal"][:, 1]
        return data_dict


@TRANSFORMS.register_module()
class RandomJitter(object):
    def __init__(self, sigma=0.01, clip=0.05):
        assert clip > 0
        self.sigma = sigma
        self.clip = clip

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            jitter = np.clip(
                self.sigma * np.random.randn(data_dict["coord"].shape[0], 3),
                -self.clip,
                self.clip,
            )
            data_dict["coord"] += jitter
        return data_dict


@TRANSFORMS.register_module()
class ClipGaussianJitter(object):
    def __init__(self, scalar=0.02, store_jitter=False):
        self.scalar = scalar
        self.mean = np.mean(3)
        self.cov = np.identity(3)
        self.quantile = 1.96
        self.store_jitter = store_jitter

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            jitter = np.random.multivariate_normal(
                self.mean, self.cov, data_dict["coord"].shape[0]
            )
            jitter = self.scalar * np.clip(jitter / 1.96, -1, 1)
            data_dict["coord"] += jitter
            if self.store_jitter:
                data_dict["jitter"] = jitter
        return data_dict


@TRANSFORMS.register_module()
class ChromaticAutoContrast(object):
    def __init__(self, p=0.2, blend_factor=None):
        self.p = p
        self.blend_factor = blend_factor

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            lo = np.min(data_dict["color"], 0, keepdims=True)
            hi = np.max(data_dict["color"], 0, keepdims=True)
            scale = 255 / (hi - lo)
            contrast_feat = (data_dict["color"][:, :3] - lo) * scale
            blend_factor = (
                np.random.rand() if self.blend_factor is None else self.blend_factor
            )
            data_dict["color"][:, :3] = (1 - blend_factor) * data_dict["color"][
                :, :3
            ] + blend_factor * contrast_feat
        return data_dict


@TRANSFORMS.register_module()
class ChromaticTranslation(object):
    def __init__(self, p=0.95, ratio=0.05):
        self.p = p
        self.ratio = ratio

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            tr = (np.random.rand(1, 3) - 0.5) * 255 * 2 * self.ratio
            data_dict["color"][:, :3] = np.clip(tr + data_dict["color"][:, :3], 0, 255)
        return data_dict


@TRANSFORMS.register_module()
class ChromaticJitter(object):
    def __init__(self, p=0.95, std=0.005):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            noise = np.random.randn(data_dict["color"].shape[0], 3)
            noise *= self.std * 255
            data_dict["color"][:, :3] = np.clip(
                noise + data_dict["color"][:, :3], 0, 255
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomColorGrayScale(object):
    def __init__(self, p):
        self.p = p

    @staticmethod
    def rgb_to_grayscale(color, num_output_channels=1):
        if color.shape[-1] < 3:
            raise TypeError(
                "Input color should have at least 3 dimensions, but found {}".format(
                    color.shape[-1]
                )
            )

        if num_output_channels not in (1, 3):
            raise ValueError("num_output_channels should be either 1 or 3")

        r, g, b = color[..., 0], color[..., 1], color[..., 2]
        gray = (0.2989 * r + 0.587 * g + 0.114 * b).astype(color.dtype)
        gray = np.expand_dims(gray, axis=-1)

        if num_output_channels == 3:
            gray = np.broadcast_to(gray, color.shape)

        return gray

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            data_dict["color"] = self.rgb_to_grayscale(data_dict["color"], 3)
        return data_dict


@TRANSFORMS.register_module()
class RandomColorJitter(object):
    """
    Random Color Jitter for 3D point cloud (refer torchvision)
    """

    def __init__(self, brightness=0, contrast=0, saturation=0, hue=0, p=0.95):
        self.brightness = self._check_input(brightness, "brightness")
        self.contrast = self._check_input(contrast, "contrast")
        self.saturation = self._check_input(saturation, "saturation")
        self.hue = self._check_input(
            hue, "hue", center=0, bound=(-0.5, 0.5), clip_first_on_zero=False
        )
        self.p = p

    @staticmethod
    def _check_input(
        value, name, center=1, bound=(0, float("inf")), clip_first_on_zero=True
    ):
        if isinstance(value, numbers.Number):
            if value < 0:
                raise ValueError(
                    "If {} is a single number, it must be non negative.".format(name)
                )
            value = [center - float(value), center + float(value)]
            if clip_first_on_zero:
                value[0] = max(value[0], 0.0)
        elif isinstance(value, (tuple, list)) and len(value) == 2:
            if not bound[0] <= value[0] <= value[1] <= bound[1]:
                raise ValueError("{} values should be between {}".format(name, bound))
        else:
            raise TypeError(
                "{} should be a single number or a list/tuple with length 2.".format(
                    name
                )
            )

        # if value is 0 or (1., 1.) for brightness/contrast/saturation
        # or (0., 0.) for hue, do nothing
        if value[0] == value[1] == center:
            value = None
        return value

    @staticmethod
    def blend(color1, color2, ratio):
        ratio = float(ratio)
        bound = 255.0
        return (
            (ratio * color1 + (1.0 - ratio) * color2)
            .clip(0, bound)
            .astype(color1.dtype)
        )

    @staticmethod
    def rgb2hsv(rgb):
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb, axis=-1)
        minc = np.min(rgb, axis=-1)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / (np.ones_like(maxc) * eqc + maxc * (1 - eqc))
        cr_divisor = np.ones_like(maxc) * eqc + cr * (1 - eqc)
        rc = (maxc - r) / cr_divisor
        gc = (maxc - g) / cr_divisor
        bc = (maxc - b) / cr_divisor

        hr = (maxc == r) * (bc - gc)
        hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
        hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
        h = hr + hg + hb
        h = (h / 6.0 + 1.0) % 1.0
        return np.stack((h, s, maxc), axis=-1)

    @staticmethod
    def hsv2rgb(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = np.floor(h * 6.0)
        f = (h * 6.0) - i
        i = i.astype(np.int32)

        p = np.clip((v * (1.0 - s)), 0.0, 1.0)
        q = np.clip((v * (1.0 - s * f)), 0.0, 1.0)
        t = np.clip((v * (1.0 - s * (1.0 - f))), 0.0, 1.0)
        i = i % 6
        mask = np.expand_dims(i, axis=-1) == np.arange(6)

        a1 = np.stack((v, q, p, p, t, v), axis=-1)
        a2 = np.stack((t, v, v, q, p, p), axis=-1)
        a3 = np.stack((p, p, t, v, v, q), axis=-1)
        a4 = np.stack((a1, a2, a3), axis=-1)

        return np.einsum("...na, ...nab -> ...nb", mask.astype(hsv.dtype), a4)

    def adjust_brightness(self, color, brightness_factor):
        if brightness_factor < 0:
            raise ValueError(
                "brightness_factor ({}) is not non-negative.".format(brightness_factor)
            )

        return self.blend(color, np.zeros_like(color), brightness_factor)

    def adjust_contrast(self, color, contrast_factor):
        if contrast_factor < 0:
            raise ValueError(
                "contrast_factor ({}) is not non-negative.".format(contrast_factor)
            )
        mean = np.mean(RandomColorGrayScale.rgb_to_grayscale(color))
        return self.blend(color, mean, contrast_factor)

    def adjust_saturation(self, color, saturation_factor):
        if saturation_factor < 0:
            raise ValueError(
                "saturation_factor ({}) is not non-negative.".format(saturation_factor)
            )
        gray = RandomColorGrayScale.rgb_to_grayscale(color)
        return self.blend(color, gray, saturation_factor)

    def adjust_hue(self, color, hue_factor):
        if not (-0.5 <= hue_factor <= 0.5):
            raise ValueError(
                "hue_factor ({}) is not in [-0.5, 0.5].".format(hue_factor)
            )
        orig_dtype = color.dtype
        hsv = self.rgb2hsv(color / 255.0)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        h = (h + hue_factor) % 1.0
        hsv = np.stack((h, s, v), axis=-1)
        color_hue_adj = (self.hsv2rgb(hsv) * 255.0).astype(orig_dtype)
        return color_hue_adj

    @staticmethod
    def get_params(brightness, contrast, saturation, hue):
        fn_idx = torch.randperm(4)
        b = (
            None
            if brightness is None
            else np.random.uniform(brightness[0], brightness[1])
        )
        c = None if contrast is None else np.random.uniform(contrast[0], contrast[1])
        s = (
            None
            if saturation is None
            else np.random.uniform(saturation[0], saturation[1])
        )
        h = None if hue is None else np.random.uniform(hue[0], hue[1])
        return fn_idx, b, c, s, h

    def __call__(self, data_dict):
        (
            fn_idx,
            brightness_factor,
            contrast_factor,
            saturation_factor,
            hue_factor,
        ) = self.get_params(self.brightness, self.contrast, self.saturation, self.hue)

        for fn_id in fn_idx:
            if (
                fn_id == 0
                and brightness_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_brightness(
                    data_dict["color"], brightness_factor
                )
            elif (
                fn_id == 1 and contrast_factor is not None and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_contrast(
                    data_dict["color"], contrast_factor
                )
            elif (
                fn_id == 2
                and saturation_factor is not None
                and np.random.rand() < self.p
            ):
                data_dict["color"] = self.adjust_saturation(
                    data_dict["color"], saturation_factor
                )
            elif fn_id == 3 and hue_factor is not None and np.random.rand() < self.p:
                data_dict["color"] = self.adjust_hue(data_dict["color"], hue_factor)
        return data_dict


@TRANSFORMS.register_module()
class HueSaturationTranslation(object):
    @staticmethod
    def rgb_to_hsv(rgb):
        # Translated from source of colorsys.rgb_to_hsv
        # r,g,b should be a numpy arrays with values between 0 and 255
        # rgb_to_hsv returns an array of floats between 0.0 and 1.0.
        rgb = rgb.astype("float")
        hsv = np.zeros_like(rgb)
        # in case an RGBA array was passed, just copy the A channel
        hsv[..., 3:] = rgb[..., 3:]
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        maxc = np.max(rgb[..., :3], axis=-1)
        minc = np.min(rgb[..., :3], axis=-1)
        hsv[..., 2] = maxc
        mask = maxc != minc
        hsv[mask, 1] = (maxc - minc)[mask] / maxc[mask]
        rc = np.zeros_like(r)
        gc = np.zeros_like(g)
        bc = np.zeros_like(b)
        rc[mask] = (maxc - r)[mask] / (maxc - minc)[mask]
        gc[mask] = (maxc - g)[mask] / (maxc - minc)[mask]
        bc[mask] = (maxc - b)[mask] / (maxc - minc)[mask]
        hsv[..., 0] = np.select(
            [r == maxc, g == maxc], [bc - gc, 2.0 + rc - bc], default=4.0 + gc - rc
        )
        hsv[..., 0] = (hsv[..., 0] / 6.0) % 1.0
        return hsv

    @staticmethod
    def hsv_to_rgb(hsv):
        # Translated from source of colorsys.hsv_to_rgb
        # h,s should be a numpy arrays with values between 0.0 and 1.0
        # v should be a numpy array with values between 0.0 and 255.0
        # hsv_to_rgb returns an array of uints between 0 and 255.
        rgb = np.empty_like(hsv)
        rgb[..., 3:] = hsv[..., 3:]
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        i = (h * 6.0).astype("uint8")
        f = (h * 6.0) - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))
        i = i % 6
        conditions = [s == 0.0, i == 1, i == 2, i == 3, i == 4, i == 5]
        rgb[..., 0] = np.select(conditions, [v, q, p, p, t, v], default=v)
        rgb[..., 1] = np.select(conditions, [v, v, v, q, p, p], default=t)
        rgb[..., 2] = np.select(conditions, [v, p, t, v, v, q], default=p)
        return rgb.astype("uint8")

    def __init__(self, hue_max=0.5, saturation_max=0.2):
        self.hue_max = hue_max
        self.saturation_max = saturation_max

    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            # Assume color[:, :3] is rgb
            hsv = HueSaturationTranslation.rgb_to_hsv(data_dict["color"][:, :3])
            hue_val = (np.random.rand() - 0.5) * 2 * self.hue_max
            sat_ratio = 1 + (np.random.rand() - 0.5) * 2 * self.saturation_max
            hsv[..., 0] = np.remainder(hue_val + hsv[..., 0] + 1, 1)
            hsv[..., 1] = np.clip(sat_ratio * hsv[..., 1], 0, 1)
            data_dict["color"][:, :3] = np.clip(
                HueSaturationTranslation.hsv_to_rgb(hsv), 0, 255
            )
        return data_dict


@TRANSFORMS.register_module()
class RandomColorDrop(object):
    def __init__(self, p=0.2, color_augment=0.0):
        self.p = p
        self.color_augment = color_augment

    def __call__(self, data_dict):
        if "color" in data_dict.keys() and np.random.rand() < self.p:
            data_dict["color"] *= self.color_augment
        return data_dict

    def __repr__(self):
        return "RandomColorDrop(color_augment: {}, p: {})".format(
            self.color_augment, self.p
        )


@TRANSFORMS.register_module()
class ElasticDistortion(object):
    def __init__(self, distortion_params=None):
        self.distortion_params = (
            [[0.2, 0.4], [0.8, 1.6]] if distortion_params is None else distortion_params
        )

    @staticmethod
    def elastic_distortion(coords, granularity, magnitude):
        """
        Apply elastic distortion on sparse coordinate space.
        pointcloud: numpy array of (number of points, at least 3 spatial dims)
        granularity: size of the noise grid (in same scale[m/cm] as the voxel grid)
        magnitude: noise multiplier
        """
        blurx = np.ones((3, 1, 1, 1)).astype("float32") / 3
        blury = np.ones((1, 3, 1, 1)).astype("float32") / 3
        blurz = np.ones((1, 1, 3, 1)).astype("float32") / 3
        coords_min = coords.min(0)

        # Create Gaussian noise tensor of the size given by granularity.
        noise_dim = ((coords - coords_min).max(0) // granularity).astype(int) + 3
        noise = np.random.randn(*noise_dim, 3).astype(np.float32)

        # Smoothing.
        for _ in range(2):
            noise = scipy.ndimage.filters.convolve(
                noise, blurx, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blury, mode="constant", cval=0
            )
            noise = scipy.ndimage.filters.convolve(
                noise, blurz, mode="constant", cval=0
            )

        # Trilinear interpolate noise filters for each spatial dimensions.
        ax = [
            np.linspace(d_min, d_max, d)
            for d_min, d_max, d in zip(
                coords_min - granularity,
                coords_min + granularity * (noise_dim - 2),
                noise_dim,
            )
        ]
        interp = scipy.interpolate.RegularGridInterpolator(
            ax, noise, bounds_error=False, fill_value=0
        )
        coords += interp(coords) * magnitude
        return coords

    def __call__(self, data_dict):
        if "coord" in data_dict.keys() and self.distortion_params is not None:
            if random.random() < 0.95:
                for granularity, magnitude in self.distortion_params:
                    data_dict["coord"] = self.elastic_distortion(
                        data_dict["coord"], granularity, magnitude
                    )
        return data_dict


@TRANSFORMS.register_module()
class GridSample(object):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        mode="train",
        val_pick_mode="first",
        keys=("coord", "color", "normal", "segment"),
        return_inverse=False,
        return_grid_coord=False,
        return_min_coord=False,
        return_displacement=False,
        project_displacement=False,
    ):
        self.grid_size = grid_size
        self.hash = self.fnv_hash_vec if hash_type == "fnv" else self.ravel_hash_vec
        assert mode in ["train", "test", "val"]
        assert val_pick_mode in ["first", "center"]
        self.mode = mode
        self.val_pick_mode = val_pick_mode
        self.keys = keys
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        # SAFETY: Handle empty input (shouldn't happen, but prevents crash)
        if len(data_dict["coord"]) == 0:
            raise ValueError(
                "GridSample received empty coord array. This suggests a bug in "
                "upstream transforms (FilterBoundaryInstances, RandomDropout, etc.). "
                "Check transform pipeline for excessive filtering."
            )
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        scaled_coord -= min_coord
        min_coord = min_coord * np.array(self.grid_size)
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        if self.mode == "train":  # train mode
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            if "sampled_index" in data_dict:
                # for ScanNet data efficient, we need to make sure labeled point is sampled.
                idx_unique = np.unique(
                    np.append(idx_unique, data_dict["sampled_index"])
                )
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx_unique])[0]
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            if self.return_displacement:
                displacement = (
                    scaled_coord - grid_coord - 0.5
                )  # [0, 1] -> [-0.5, 0.5] displacement to center
                if self.project_displacement:
                    displacement = np.sum(
                        displacement * data_dict["normal"], axis=-1, keepdims=True
                    )
                data_dict["displacement"] = displacement[idx_unique]
            for key in self.keys:
                data_dict[key] = data_dict[key][idx_unique]
            return data_dict

        elif self.mode == "val":  # val mode: deterministic (closest point to voxel center)
            displacement = (
                scaled_coord - grid_coord - 0.5
            )  # [0, 1] -> [-0.5, 0.5] displacement to center
            if self.val_pick_mode == "first":
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1])
                idx_unique = idx_sort[idx_select]
            else:
                center_distance_sq = np.sum(displacement * displacement, axis=-1)
                idx_unique = np.empty(count.size, dtype=idx_sort.dtype)
                starts = np.cumsum(np.insert(count, 0, 0)[0:-1])
                for voxel_idx, start in enumerate(starts):
                    end = start + count[voxel_idx]
                    voxel_sorted_indices = idx_sort[start:end]
                    local_best = np.argmin(center_distance_sq[voxel_sorted_indices])
                    idx_unique[voxel_idx] = voxel_sorted_indices[local_best]
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            if self.return_displacement:
                if self.project_displacement:
                    displacement = np.sum(
                        displacement * data_dict["normal"], axis=-1, keepdims=True
                    )
                data_dict["displacement"] = displacement[idx_unique]
            for key in self.keys:
                data_dict[key] = data_dict[key][idx_unique]
            return data_dict

        elif self.mode == "test":  # test mode
            data_part_list = []
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                data_part = dict(index=idx_part)
                if self.return_inverse:
                    data_dict["inverse"] = np.zeros_like(inverse)
                    data_dict["inverse"][idx_sort] = inverse
                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]
                if self.return_min_coord:
                    data_part["min_coord"] = min_coord.reshape([1, 3])
                if self.return_displacement:
                    displacement = (
                        scaled_coord - grid_coord - 0.5
                    )  # [0, 1] -> [-0.5, 0.5] displacement to center
                    if self.project_displacement:
                        displacement = np.sum(
                            displacement * data_dict["normal"], axis=-1, keepdims=True
                        )
                    data_dict["displacement"] = displacement[idx_part]
                for key in data_dict.keys():
                    if key in self.keys:
                        data_part[key] = data_dict[key][idx_part]
                    else:
                        data_part[key] = data_dict[key]
                data_part_list.append(data_part)
            return data_part_list
        else:
            raise NotImplementedError

    @staticmethod
    def ravel_hash_vec(arr):
        """
        Ravel the coordinates after subtracting the min coordinates.
        """
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr = arr.astype(np.uint64, copy=False)
        arr_max = arr.max(0).astype(np.uint64) + 1

        keys = np.zeros(arr.shape[0], dtype=np.uint64)
        # Fortran style indexing
        for j in range(arr.shape[1] - 1):
            keys += arr[:, j]
            keys *= arr_max[j + 1]
        keys += arr[:, -1]
        return keys

    @staticmethod
    def fnv_hash_vec(arr):
        """
        FNV64-1A
        """
        assert arr.ndim == 2
        # Floor first for negative coordinates
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(
            arr.shape[0], dtype=np.uint64
        )
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr


@TRANSFORMS.register_module()
class SphereCrop(object):
    def __init__(self, point_max=80000, sample_rate=None, mode="random"):
        self.point_max = point_max
        self.sample_rate = sample_rate
        assert mode in ["random", "center", "all"]
        self.mode = mode

    def __call__(self, data_dict):
        point_max = (
            int(self.sample_rate * data_dict["coord"].shape[0])
            if self.sample_rate is not None
            else self.point_max
        )

        assert "coord" in data_dict.keys()
        if data_dict["coord"].shape[0] > point_max:
            if self.mode == "random":
                center = data_dict["coord"][
                    np.random.randint(data_dict["coord"].shape[0])
                ]
            elif self.mode == "center":
                center = data_dict["coord"][data_dict["coord"].shape[0] // 2]
            else:
                raise NotImplementedError
            idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                :point_max
            ]
            data_dict = index_operator(data_dict, idx_crop)
        return data_dict
    

def _indexed_gather(data_dict, center_xy, radius):
    """SegmentAnyTreeV2: read only the 2-D cells overlapping the square around center_xy from a memory-mapped indexed scene.
    Returns (coord float32 with z - zmin, segment int32, instance int32) of the gathered points."""
    c = data_dict["_cells"]
    cell = float(c["cell"]); ny = int(c["ny"]); origin = c["origin"]; keys = c["keys"]; starts = c["starts"]; counts = c["counts"]
    gx0, gy0 = np.floor((center_xy - radius - origin) / cell).astype(np.int64)
    gx1, gy1 = np.floor((center_xy + radius - origin) / cell).astype(np.int64)
    gy0, gy1 = max(gy0, 0), min(gy1, ny - 1)
    parts_c, parts_s, parts_i = [], [], []
    for gx in range(max(gx0, 0), gx1 + 1):
        lo = np.searchsorted(keys, gx * ny + gy0, side="left")
        hi = np.searchsorted(keys, gx * ny + gy1, side="right")
        if hi <= lo:
            continue
        a, b = int(starts[lo]), int(starts[hi - 1] + counts[hi - 1])
        parts_c.append(np.asarray(data_dict["coord"][a:b], dtype=np.float32))
        parts_s.append(np.asarray(data_dict["segment"][a:b]).reshape(-1).astype(np.int32))
        parts_i.append(np.asarray(data_dict["instance"][a:b]).reshape(-1).astype(np.int32))
    coord = np.concatenate(parts_c); coord[:, 2] -= float(c["zmin"])
    return coord, np.concatenate(parts_s), np.concatenate(parts_i)


def _indexed_ratio(data_dict, cropped_instance):
    inst_counts = data_dict["_cells"]["inst_counts"]
    u = np.unique(cropped_instance)
    u = u[u >= 0]
    if len(u) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    crop_counts = np.bincount((cropped_instance.astype(np.int64) + 1).clip(0), minlength=inst_counts.size)
    r = np.empty((len(u), 2), dtype=np.float32)
    r[:, 0] = u
    tot = inst_counts[u + 1]
    r[:, 1] = np.where(tot > 0, crop_counts[u + 1] / np.maximum(tot, 1), 1.0)
    return r


def _indexed_finish(data_dict, coord, seg, inst, sel, center_xy, ratio):
    out = {k: v for k, v in data_dict.items() if k not in ("coord", "segment", "instance", "_cells")}
    coord = coord[sel]
    coord[:, :2] -= center_xy
    out["coord"] = coord
    out["segment"] = seg[sel]
    out["instance"] = inst[sel]
    out["ratio_inspoint"] = ratio
    return out


@TRANSFORMS.register_module()
class CylinderCropSubsampling(object):
    """
    Crop a vertical cylinder from the point cloud and sample to a fixed number
    of points (with up- or down-sampling) for roughly constant point count.

    Args:
        radius (float): Cylinder radius in XY plane.
        num_points (int or None): If provided, the number of points to sample in the crop.
                                  If the crop has more points, it will be down-sampled;
                                  if fewer, it will be up-sampled (with replacement).
        mode (str): "random" for random center, "center" for central crop.
        random_max_range (bool): If True, randomly select num_points in [min_num_points, max_num_points].
        min_num_points (int): Minimum number of points if random_max_range is True.
        max_num_points (int): Maximum number of points if random_max_range is True.
    """
    def __init__(
        self, 
        radius=8, 
        num_points=None, 
        mode="random", 
        random_max_range=False, 
        min_num_points=None, 
        max_num_points=None
    ):
        self.radius = radius
        self.num_points = num_points
        assert mode in ["random", "center"], "mode must be 'random' or 'center'"
        self.mode = mode
        self.random_max_range = random_max_range
        self.min_num_points = min_num_points
        self.max_num_points = max_num_points

    def __call__(self, data_dict):
        assert "coord" in data_dict, "data_dict must contain 'coord'"
        if "_cells" in data_dict:
            assert self.mode == "random", "indexed scenes are only used for random training crops"
            n_all = data_dict["coord"].shape[0]
            center_xy = np.asarray(data_dict["coord"][np.random.randint(n_all)][:2], dtype=np.float32)
            coord, seg, inst = _indexed_gather(data_dict, center_xy, self.radius)
            idx_crop = np.where(np.sum((coord[:, :2] - center_xy) ** 2, axis=1) < self.radius ** 2)[0]
            num_points = self.num_points
            if self.random_max_range:
                num_points = np.random.randint(self.min_num_points, self.max_num_points + 1)
            ratio = _indexed_ratio(data_dict, inst[idx_crop])
            if num_points is not None and idx_crop.shape[0] >= num_points:
                idx_crop = np.random.choice(idx_crop, num_points, replace=False)
            return _indexed_finish(data_dict, coord, seg, inst, idx_crop, center_xy, ratio)

        num_total = data_dict["coord"].shape[0]
        if self.mode == "random":
            center = data_dict["coord"][np.random.randint(num_total)]
        elif self.mode == "center":
            center = data_dict["coord"][num_total // 2]
        else:
            raise NotImplementedError

        diffs = data_dict["coord"][:, :2] - center[:2]
        sq_dists = np.sum(diffs ** 2, axis=1)
        idx_crop = np.where(sq_dists < self.radius ** 2)[0]

        # Optionally randomize num_points in a range
        num_points = self.num_points
        if self.random_max_range:
            assert self.min_num_points is not None and self.max_num_points is not None, \
                "min_num_points and max_num_points must be set when random_max_range is True"
            num_points = np.random.randint(self.min_num_points, self.max_num_points + 1)

        if num_points is not None:
            n = idx_crop.shape[0]
            if n >= num_points:
                idx_crop = np.random.choice(idx_crop, num_points, replace=False)
            # else:
            #     idx_crop = np.random.choice(idx_crop, num_points, replace=True)

        # Compute ratio_inspoint before cropping (FF3D-style visibility ratio)
        # This allows score loss to penalize partial instances cut by cylinder boundary
        # Store as numpy array (N, 2) with [instance_id, ratio] for efficient serialization
        if "instance" in data_dict:
            original_instance = data_dict["instance"]
            cropped_instance = original_instance[idx_crop]
            
            # Get unique positive instances in cropped region
            unique_cropped = np.unique(cropped_instance)
            unique_cropped = unique_cropped[unique_cropped >= 0]
            
            if len(unique_cropped) > 0:
                # Compute ratios using bincount - shift by 1 to handle -1 (background)
                # This way: -1 -> bin 0 (ignored), inst_0 -> bin 1, inst_1 -> bin 2, etc.
                shift = 1
                max_bin = int(original_instance.max()) + 1 + shift
                all_counts = np.bincount((original_instance + shift).clip(0).astype(np.int32), minlength=max_bin)
                crop_counts = np.bincount((cropped_instance + shift).clip(0).astype(np.int32), minlength=max_bin)
                
                # Build ratio array directly
                ratio_data = np.empty((len(unique_cropped), 2), dtype=np.float32)
                for i, inst_id in enumerate(unique_cropped):
                    bin_idx = int(inst_id) + shift
                    orig = all_counts[bin_idx]
                    crop = crop_counts[bin_idx]
                    ratio_data[i, 0] = inst_id
                    ratio_data[i, 1] = float(crop) / float(orig) if orig > 0 else 1.0
                data_dict["ratio_inspoint"] = ratio_data
            else:
                data_dict["ratio_inspoint"] = np.zeros((0, 2), dtype=np.float32)
        else:
            data_dict["ratio_inspoint"] = np.zeros((0, 2), dtype=np.float32)

        for key in [
            "coord", "origin_coord", "grid_coord",
            "color", "normal", "segment",
            "instance", "displacement", "strength"
        ]:
            if key in data_dict:
                data_dict[key] = data_dict[key][idx_crop]

        # Re-center the cropped cylinder to origin (XY only, keep Z as-is)
        # This ensures downstream transforms (like FilterBoundaryInstances) 
        # can assume the cylinder is centered at (0, 0)
        if "coord" in data_dict:
            xy_center = center[:2]  # only shift XY, not Z
            data_dict["coord"][:, :2] -= xy_center

        return data_dict



@TRANSFORMS.register_module()
class VoxelCap(object):
    """SegmentAnyTreeV2: safety cap on the number of voxels after GridSample (random subset of max_points).

    Keeps finer-grid training (e.g. 0.1 m) inside the A100-40GB memory budget for rare crops with an unusually large
    voxel count; dense crops measured by SegmentAnyTreeV2.memprobe stay below the cap, so it is normally a no-op."""
    def __init__(self, max_points=460000, keys=("coord", "grid_coord", "segment", "instance", "color", "normal", "strength")):
        self.max_points = int(max_points)
        self.keys = keys

    def __call__(self, data_dict):
        n = data_dict["coord"].shape[0]
        if n > self.max_points:
            idx = np.sort(np.random.choice(n, self.max_points, replace=False))
            for k in self.keys:
                if k in data_dict and len(data_dict[k]) == n:
                    data_dict[k] = data_dict[k][idx]
        return data_dict


@TRANSFORMS.register_module()
class CylinderCropVoxelBudget(object):
    """SegmentAnyTreeV2 voxelize-first cylinder crop (replaces CylinderCropSubsampling's raw 650k point cap).

    Crops a vertical cylinder, voxelizes it at grid_size and keeps ONE random point per occupied voxel (like
    GridSample train mode), so no raw-point cap thins dense scenes. If the crop has more than max_voxels occupied
    voxels the radius is shrunk (factor shrink per step, not below min_radius); if it still exceeds the budget,
    voxels are randomly subsampled. ratio_inspoint (visible fraction per instance) is computed on the raw crop as
    before. The downstream GridSample is kept (idempotent up to augmentation).
    """
    def __init__(self, radius=16.0, grid_size=0.2, max_voxels=200000, min_radius=6.0, shrink=0.85, mode="random",
                 record_stats=False):
        self.radius = float(radius)
        self.grid_size = float(grid_size)
        self.max_voxels = int(max_voxels)
        self.min_radius = float(min_radius)
        self.shrink = float(shrink)
        assert mode in ["random", "center"]
        self.mode = mode
        self.record_stats = bool(record_stats)

    @staticmethod
    def _voxel_keys(coord, grid_size):
        g = np.floor(coord / grid_size).astype(np.int64)
        g -= g.min(0)
        dims = g.max(0) + 1
        return (g[:, 0] * dims[1] + g[:, 1]) * dims[2] + g[:, 2]

    def __call__(self, data_dict):
        if "_cells" in data_dict:
            return self._call_indexed(data_dict)
        coord = data_dict["coord"]
        n = coord.shape[0]
        center = coord[np.random.randint(n)] if self.mode == "random" else coord[n // 2]
        d2 = np.sum((coord[:, :2] - center[:2]) ** 2, axis=1)
        radius = self.radius
        while True:
            idx_crop = np.where(d2 < radius ** 2)[0]
            keys = self._voxel_keys(coord[idx_crop], self.grid_size)
            uniq, first, inverse, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
            if uniq.size <= self.max_voxels or radius * self.shrink < self.min_radius:
                break
            radius *= self.shrink
        # one random point per voxel
        order = np.argsort(keys, kind="stable")
        starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
        pick = starts + np.random.randint(0, counts.max(), counts.size) % counts
        idx_vox = idx_crop[order[pick]]
        if idx_vox.size > self.max_voxels:
            idx_vox = np.random.choice(idx_vox, self.max_voxels, replace=False)
        if "instance" in data_dict:
            original_instance = data_dict["instance"]
            cropped_instance = original_instance[idx_crop]
            unique_cropped = np.unique(cropped_instance)
            unique_cropped = unique_cropped[unique_cropped >= 0]
            if len(unique_cropped) > 0:
                shift = 1
                max_bin = int(original_instance.max()) + 1 + shift
                all_counts = np.bincount((original_instance + shift).clip(0).astype(np.int32), minlength=max_bin)
                crop_counts = np.bincount((cropped_instance + shift).clip(0).astype(np.int32), minlength=max_bin)
                ratio_data = np.empty((len(unique_cropped), 2), dtype=np.float32)
                for i, inst_id in enumerate(unique_cropped):
                    b = int(inst_id) + shift
                    ratio_data[i, 0] = inst_id
                    ratio_data[i, 1] = float(crop_counts[b]) / float(all_counts[b]) if all_counts[b] > 0 else 1.0
                data_dict["ratio_inspoint"] = ratio_data
            else:
                data_dict["ratio_inspoint"] = np.zeros((0, 2), dtype=np.float32)
        else:
            data_dict["ratio_inspoint"] = np.zeros((0, 2), dtype=np.float32)
        for key in ["coord", "origin_coord", "grid_coord", "color", "normal", "segment", "instance", "displacement", "strength"]:
            if key in data_dict:
                data_dict[key] = data_dict[key][idx_vox]
        data_dict["coord"][:, :2] -= center[:2]
        if self.record_stats:
            data_dict["crop_stats"] = np.array([radius, idx_crop.size, idx_vox.size], dtype=np.float32)
        return data_dict

    def _call_indexed(self, data_dict):
        n_all = data_dict["coord"].shape[0]
        center_xy = np.asarray(data_dict["coord"][np.random.randint(n_all)][:2], dtype=np.float32)
        coord, seg, inst = _indexed_gather(data_dict, center_xy, self.radius)
        d2 = np.sum((coord[:, :2] - center_xy) ** 2, axis=1)
        radius = self.radius
        while True:
            idx_crop = np.where(d2 < radius ** 2)[0]
            keys = self._voxel_keys(coord[idx_crop], self.grid_size)
            uniq, counts = np.unique(keys, return_counts=True)
            if uniq.size <= self.max_voxels or radius * self.shrink < self.min_radius:
                break
            radius *= self.shrink
        order = np.argsort(keys, kind="stable")
        starts = np.cumsum(np.insert(counts, 0, 0)[:-1])
        pick = starts + np.random.randint(0, counts.max(), counts.size) % counts
        idx_vox = idx_crop[order[pick]]
        if idx_vox.size > self.max_voxels:
            idx_vox = np.random.choice(idx_vox, self.max_voxels, replace=False)
        ratio = _indexed_ratio(data_dict, inst[idx_crop])
        out = _indexed_finish(data_dict, coord, seg, inst, idx_vox, center_xy, ratio)
        if self.record_stats:
            out["crop_stats"] = np.array([radius, idx_crop.size, idx_vox.size], dtype=np.float32)
        return out


@TRANSFORMS.register_module()
class ShufflePoint(object):
    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        shuffle_index = np.arange(data_dict["coord"].shape[0])
        np.random.shuffle(shuffle_index)
        data_dict = index_operator(data_dict, shuffle_index)
        return data_dict


@TRANSFORMS.register_module()
class CropBoundary(object):
    def __call__(self, data_dict):
        assert "segment" in data_dict
        segment = data_dict["segment"].flatten()
        mask = (segment != 0) * (segment != 1)
        data_dict = index_operator(data_dict, mask)
        return data_dict


@TRANSFORMS.register_module()
class ContrastiveViewsGenerator(object):
    def __init__(
        self,
        view_keys=("coord", "color", "normal", "origin_coord"),
        view_trans_cfg=None,
    ):
        self.view_keys = view_keys
        self.view_trans = Compose(view_trans_cfg)

    def __call__(self, data_dict):
        view1_dict = dict()
        view2_dict = dict()
        for key in self.view_keys:
            view1_dict[key] = data_dict[key].copy()
            view2_dict[key] = data_dict[key].copy()
        view1_dict = self.view_trans(view1_dict)
        view2_dict = self.view_trans(view2_dict)
        for key, value in view1_dict.items():
            data_dict["view1_" + key] = value
        for key, value in view2_dict.items():
            data_dict["view2_" + key] = value
        return data_dict


@TRANSFORMS.register_module()
class MultiViewGenerator(object):
    def __init__(
        self,
        global_view_num=2,
        global_view_scale=(0.4, 1.0),
        local_view_num=4,
        local_view_scale=(0.1, 0.4),
        global_shared_transform=None,
        global_transform=None,
        local_transform=None,
        max_size=65536,
        center_height_scale=(0, 1),
        shared_global_view=False,
        view_keys=("coord", "origin_coord", "color", "normal"),
    ):
        self.global_view_num = global_view_num
        self.global_view_scale = global_view_scale
        self.local_view_num = local_view_num
        self.local_view_scale = local_view_scale
        self.global_shared_transform = Compose(global_shared_transform)
        self.global_transform = Compose(global_transform)
        self.local_transform = Compose(local_transform)
        self.max_size = max_size
        self.center_height_scale = center_height_scale
        self.shared_global_view = shared_global_view
        self.view_keys = view_keys
        assert "coord" in view_keys

    def get_view(self, point, center, scale):
        coord = point["coord"]
        max_size = min(self.max_size, coord.shape[0])
        size = int(np.random.uniform(*scale) * max_size)
        index = np.argsort(np.sum(np.square(coord - center), axis=-1))[:size]
        view = dict(index=index)
        for key in point.keys():
            if key in self.view_keys:
                view[key] = point[key][index]

        if "index_valid_keys" in point.keys():
            # inherit index_valid_keys from point
            view["index_valid_keys"] = point["index_valid_keys"]
        return view

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        point = self.global_shared_transform(copy.deepcopy(data_dict))
        z_min = coord[:, 2].min()
        z_max = coord[:, 2].max()
        z_min_ = z_min + (z_max - z_min) * self.center_height_scale[0]
        z_max_ = z_min + (z_max - z_min) * self.center_height_scale[1]
        center_mask = np.logical_and(coord[:, 2] >= z_min_, coord[:, 2] <= z_max_)
        # get major global view
        major_center = coord[np.random.choice(np.where(center_mask)[0])]
        major_view = self.get_view(point, major_center, self.global_view_scale)
        major_coord = major_view["coord"]
        # get global views: restrict the center of left global view within the major global view
        if not self.shared_global_view:
            global_views = [
                self.get_view(
                    point=point,
                    center=major_coord[np.random.randint(major_coord.shape[0])],
                    scale=self.global_view_scale,
                )
                for _ in range(self.global_view_num - 1)
            ]
        else:
            global_views = [
                {key: value.copy() for key, value in major_view.items()}
                for _ in range(self.global_view_num - 1)
            ]

        global_views = [major_view] + global_views

        # get local views: restrict the center of local view within the major global view
        cover_mask = np.zeros_like(major_view["index"], dtype=bool)
        local_views = []
        for i in range(self.local_view_num):
            if sum(~cover_mask) == 0:
                # reset cover mask if all points are sampled
                cover_mask[:] = False
            local_view = self.get_view(
                point=data_dict,
                center=major_coord[np.random.choice(np.where(~cover_mask)[0])],
                scale=self.local_view_scale,
            )
            local_views.append(local_view)
            cover_mask[np.isin(major_view["index"], local_view["index"])] = True

        # augmentation and concat
        view_dict = {}
        for global_view in global_views:
            global_view.pop("index")
            global_view = self.global_transform(global_view)
            for key in self.view_keys:
                if f"global_{key}" in view_dict.keys():
                    view_dict[f"global_{key}"].append(global_view[key])
                else:
                    view_dict[f"global_{key}"] = [global_view[key]]
        view_dict["global_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["global_coord"]]
        )
        for local_view in local_views:
            local_view.pop("index")
            local_view = self.local_transform(local_view)
            for key in self.view_keys:
                if f"local_{key}" in view_dict.keys():
                    view_dict[f"local_{key}"].append(local_view[key])
                else:
                    view_dict[f"local_{key}"] = [local_view[key]]
        view_dict["local_offset"] = np.cumsum(
            [data.shape[0] for data in view_dict["local_coord"]]
        )
        for key in view_dict.keys():
            if "offset" not in key:
                view_dict[key] = np.concatenate(view_dict[key], axis=0)
        data_dict.update(view_dict)
        return data_dict


@TRANSFORMS.register_module()
class InstanceParser(object):
    def __init__(self, segment_ignore_index=(-1, 0, 1), instance_ignore_index=-1):
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index

    def __call__(self, data_dict):
        coord = data_dict["coord"]
        segment = data_dict["segment"]
        instance = data_dict["instance"]
        mask = ~np.in1d(segment, self.segment_ignore_index)
        # mapping ignored instance to ignore index
        instance[~mask] = self.instance_ignore_index
        # reorder left instance
        unique, inverse = np.unique(instance[mask], return_inverse=True)
        instance_num = len(unique)
        instance[mask] = inverse
        # init instance information
        centroid = np.ones((coord.shape[0], 3)) * self.instance_ignore_index
        bbox = np.ones((instance_num, 8)) * self.instance_ignore_index
        vacancy = [
            index for index in self.segment_ignore_index if index >= 0
        ]  # vacate class index

        for instance_id in range(instance_num):
            mask_ = instance == instance_id
            coord_ = coord[mask_]
            bbox_min = coord_.min(0)
            bbox_max = coord_.max(0)
            bbox_centroid = coord_.mean(0)
            bbox_center = (bbox_max + bbox_min) / 2
            bbox_size = bbox_max - bbox_min
            bbox_theta = np.zeros(1, dtype=coord_.dtype)
            bbox_class = np.array([segment[mask_][0]], dtype=coord_.dtype)
            # shift class index to fill vacate class index caused by segment ignore index
            bbox_class -= np.greater(bbox_class, vacancy).sum()

            centroid[mask_] = bbox_centroid
            bbox[instance_id] = np.concatenate(
                [bbox_center, bbox_size, bbox_theta, bbox_class]
            )  # 3 + 3 + 1 + 1 = 8
        data_dict["instance"] = instance
        data_dict["instance_centroid"] = centroid
        data_dict["bbox"] = bbox
        return data_dict


class Compose(object):
    def __init__(self, cfg=None):
        self.cfg = cfg if cfg is not None else []
        self.transforms = []
        for t_cfg in self.cfg:
            self.transforms.append(TRANSFORMS.build(t_cfg))

    def __call__(self, data_dict):
        for t in self.transforms:
            data_dict = t(data_dict)
            if data_dict is None:  # propagate skip signal from SkipEmptyScene
                return None
        return data_dict

@TRANSFORMS.register_module()
class LabelShift(object):
    def __init__(self, offset):
        self.offset = offset

    def __call__(self, sample):
        seg = sample["segment"]              # Nx1 or N-vector of ints
        seg = seg.astype(np.int32)           # ensure integer dtype
        seg = seg + self.offset              # subtract 1 (because offset = -1)
        sample["segment"] = seg
        return sample


@TRANSFORMS.register_module()
class FilterBoundaryInstances(object):
    """
    Filter instances near cylinder boundary during training/validation.
    Removes instances too close to the cylinder edge to improve quality.

    Args:
        radius (float): Cylinder radius (same as used in CylinderCropSubsampling).
        border_margin (float): Distance from edge (default 0.5m). Instances within
                               (R - r) <= border_margin are candidates for removal.
        criterion (str): Removal criterion - 'any', 'centroid', 'fraction'.
            - 'any': Remove if >= min_points_near_border points are near edge
            - 'centroid': Remove if instance centroid is within border_margin
            - 'fraction': Remove if >= fraction_threshold of points are near edge
        min_points_near_border (int): Min points in margin to trigger removal (for 'any').
        fraction_threshold (float): Fraction threshold for 'fraction' criterion (0-1).
        center_x (float, optional): Explicit cylinder center x (default: auto = 0.0).
        center_y (float, optional): Explicit cylinder center y (default: auto = 0.0).
        renumber (bool): Renumber remaining instance IDs to be contiguous (default False).
    """

    def __init__(
        self,
        radius=16.0,
        border_margin=0.5,
        criterion="any",
        min_points_near_border=1,
        fraction_threshold=0.3,
        center_x=0.0,
        center_y=0.0,
        renumber=False,
    ):
        self.radius = radius
        self.border_margin = border_margin
        self.criterion = criterion
        self.min_points_near_border = min_points_near_border
        self.fraction_threshold = fraction_threshold
        self.center_x = center_x
        self.center_y = center_y
        self.renumber = renumber

        assert criterion in ["any", "centroid", "fraction"], \
            f"criterion must be 'any', 'centroid', or 'fraction', got {criterion}"

    def __call__(self, data_dict):
        # Only filter if we have instance labels
        if "instance" not in data_dict or "coord" not in data_dict:
            return data_dict

        coord = data_dict["coord"]
        instance = data_dict["instance"]

        # Handle both (N,) and (N, 1) shapes
        if instance.ndim == 2 and instance.shape[1] == 1:
            instance = instance.flatten()

        # DEBUG: Print before filtering
        # before_points = len(coord)
        # before_instances = len(np.unique(instance))
        
        # Compute radial distance from cylinder center (assumed at origin after CenterShift)
        x, y = coord[:, 0], coord[:, 1]
        r = np.sqrt((x - self.center_x) ** 2 + (y - self.center_y) ** 2)
        
        # DEBUG: Print radial distance info
        # print(f"[FilterBoundaryInstances DEBUG] Before: {before_points} pts, {before_instances} inst, "
        #       f"radial min={r.min():.2f}m max={r.max():.2f}m mean={r.mean():.2f}m, "
        #       f"radius={self.radius}m, border_margin={self.border_margin}m, threshold={self.radius-self.border_margin:.2f}m")

        # Identify points near boundary
        near_border_mask = (self.radius - r) <= self.border_margin

        # Find instances to remove
        unique_ids = np.unique(instance)
        unique_ids = unique_ids[unique_ids > 0]  # Skip background (0 or negative)

        removed_ids = []
        for inst_id in unique_ids:
            inst_mask = instance == inst_id
            nb_count = np.sum(near_border_mask & inst_mask)
            total_pts = np.sum(inst_mask)

            remove = False
            if self.criterion == "any":
                remove = nb_count >= self.min_points_near_border
            elif self.criterion == "centroid":
                centroid_x = np.mean(coord[inst_mask, 0])
                centroid_y = np.mean(coord[inst_mask, 1])
                c_r = np.sqrt((centroid_x - self.center_x) ** 2 + (centroid_y - self.center_y) ** 2)
                remove = (self.radius - c_r) <= self.border_margin
            elif self.criterion == "fraction":
                frac = nb_count / max(1, total_pts)
                remove = frac >= self.fraction_threshold

            if remove:
                removed_ids.append(inst_id)

        # Apply filter if any instances removed
        if removed_ids:
            remove_mask = np.isin(instance, removed_ids)
            keep_mask = ~remove_mask
            
            # Safety check: if this would remove ALL points, keep sample unchanged
            # This prevents crashes in downstream transforms that expect non-empty arrays
            if np.sum(keep_mask) == 0:
                print(f"[FilterBoundaryInstances] WARNING: All points would be removed, keeping unchanged")
                return data_dict
            
            # Filter all arrays using index_operator
            data_dict = index_operator(data_dict, keep_mask)

            # DEBUG: Print after filtering
            # after_points = len(data_dict["coord"])
            # after_instances = len(np.unique(data_dict["instance"]))
            # print(f"[FilterBoundaryInstances] {before_points}→{after_points} pts ({before_points-after_points} removed), "
            #       f"{before_instances}→{after_instances} inst ({len(removed_ids)} removed), max_r={r.max():.2f}m")

            # Renumber if requested
            if self.renumber:
                instance = data_dict["instance"]
                if instance.ndim == 2:
                    instance = instance.flatten()
                remaining_ids = np.unique(instance)
                remaining_ids = remaining_ids[remaining_ids > 0]
                mapping = {old: new for new, old in enumerate(remaining_ids, start=1)}
                for old, new in mapping.items():
                    instance[instance == old] = new
                data_dict["instance"] = instance.reshape(-1, 1) if len(instance.shape) == 1 else instance

        return data_dict


@TRANSFORMS.register_module()
class SkipEmptyScene(object):
    """Skip empty scenes during training by returning None.
    
    PyTorch DataLoader automatically filters out None samples, allowing
    clean handling of edge cases where all points or instances are removed
    by upstream transforms (e.g., FilterBoundaryInstances + RandomDropout).
    
    This is preferable to keeping low-quality samples that could cause
    downstream issues or training instability.
    
    Args:
        min_instances (int): Minimum number of unique instances required.
            Default: 2 (at least 2 instances including background).
        check_points (bool): Whether to also check for empty point arrays.
            Default: True.
    
    Returns:
        dict | None: Returns None if sample should be skipped, otherwise
            returns data_dict unchanged.
    
    Example:
        >>> # In config transform pipeline (after RandomDropout)
        >>> dict(type="SkipEmptyScene", min_instances=2, check_points=True)
    """

    def __init__(self, min_instances=2, check_points=True):
        self.min_instances = min_instances
        self.check_points = check_points

    def __call__(self, data_dict):
        """Skip empty scenes by returning None.
        
        Args:
            data_dict (dict): Data dictionary from pipeline.
        
        Returns:
            dict | None: None if sample should be skipped, else data_dict.
        """
        # Check for empty point array
        if self.check_points:
            coord = data_dict.get("coord")
            if coord is None or len(coord) == 0:
                return None
        
        # Check for insufficient instances
        instance = data_dict.get("instance")
        if instance is not None:
            if instance.ndim == 2:
                instance = instance.flatten()
            unique_instances = np.unique(instance)
            if len(unique_instances) < self.min_instances:
                return None
        
        return data_dict


@TRANSFORMS.register_module()
class DumpPointCloud(object):
    """Debug transform to dump point cloud at current pipeline stage.
    
    Saves point cloud data to disk for visualization and debugging.
    Useful for inspecting pipeline state before/after specific transforms.
    
    Args:
        output_dir (str): Directory to save point clouds. Default: "debug_dumps"
        name (str): Prefix for saved files. Default: "pointcloud"
        format (str): Output format - "txt", "ply", or "npy". Default: "txt"
        save_freq (int): Save every Nth sample (1=all, 10=every 10th). Default: 1
        max_samples (int): Maximum number of samples to save. Default: 100
        keys (list): Keys to save from data_dict. Default: ["coord", "segment", "instance"]
        include_colors (bool): Add colors based on segment/instance. Default: True
    
    Example:
        >>> # In config, before FilterBoundaryInstances
        >>> dict(type="DumpPointCloud", name="before_filter", output_dir="debug_dumps")
        >>> dict(type="FilterBoundaryInstances", ...)
        >>> dict(type="DumpPointCloud", name="after_filter", output_dir="debug_dumps")
    """
    
    def __init__(
        self,
        output_dir="debug_dumps",
        name="pointcloud",
        format="txt",
        save_freq=1,
        max_samples=100,
        keys=["coord", "segment", "instance"],
        include_colors=True
    ):
        self.output_dir = output_dir
        self.name = name
        self.format = format
        self.save_freq = save_freq
        self.max_samples = max_samples
        self.keys = keys
        self.include_colors = include_colors
        self.counter = 0  # Instance counter (reset per worker)
        
        # Create output directory
        import os
        os.makedirs(self.output_dir, exist_ok=True)

    def __call__(self, data_dict):
        """Save point cloud and pass through unchanged."""
        import os
        
        # Increment counter
        self.counter += 1
        
        # Check if we should save this sample
        if self.counter > self.max_samples:
            return data_dict
        if self.counter % self.save_freq != 0:
            return data_dict
        
        # Get data
        coord = data_dict.get("coord")
        if coord is None or len(coord) == 0:
            # Save empty marker file
            marker_path = os.path.join(
                self.output_dir, 
                f"{self.name}_{self.counter:04d}_EMPTY.txt"
            )
            with open(marker_path, 'w') as f:
                f.write("Empty point cloud\n")
            return data_dict
        
        # Prepare data to save
        if coord.ndim == 2 and coord.shape[1] >= 3:
            xyz = coord[:, :3]
        else:
            xyz = coord
        
        # Get segment and instance if available
        segment = data_dict.get("segment")
        instance = data_dict.get("instance")
        
        if segment is not None and segment.ndim == 2:
            segment = segment.flatten()
        if instance is not None and instance.ndim == 2:
            instance = instance.flatten()
        
        # Build output filename
        filename = f"{self.name}_{self.counter:04d}"
        
        # Add metadata to filename
        if segment is not None and instance is not None:
            n_segments = len(np.unique(segment))
            n_instances = len(np.unique(instance[instance >= 0]))  # Exclude background
            filename += f"_s{n_segments}_i{n_instances}"
        
        filename += f"_pts{len(xyz)}"
        
        if self.format == "txt":
            self._save_txt(xyz, segment, instance, filename)
        elif self.format == "ply":
            self._save_ply(xyz, segment, instance, filename)
        elif self.format == "npy":
            self._save_npy(data_dict, filename)
        
        return data_dict
    
    def _save_txt(self, xyz, segment, instance, filename):
        """Save as space-separated text file: X Y Z [R G B] [Segment] [Instance]"""
        import os
        
        output_path = os.path.join(self.output_dir, f"{filename}.txt")
        
        # Build output array
        output = [xyz]
        
        if self.include_colors:
            # Generate colors based on instance ID (better visualization)
            if instance is not None:
                colors = self._generate_colors(instance)
                output.append(colors)
            elif segment is not None:
                colors = self._generate_colors(segment)
                output.append(colors)
        
        if segment is not None:
            output.append(segment.reshape(-1, 1))
        
        if instance is not None:
            output.append(instance.reshape(-1, 1))
        
        data = np.hstack(output)
        
        # Create header
        header = "X Y Z"
        if self.include_colors:
            header += " R G B"
        if segment is not None:
            header += " Segment"
        if instance is not None:
            header += " Instance"
        
        np.savetxt(output_path, data, fmt='%.6f', header=header, comments='')
        print(f"[DumpPointCloud] Saved: {output_path}")
    
    def _save_ply(self, xyz, segment, instance, filename):
        """Save as PLY format with colors."""
        import os
        
        output_path = os.path.join(self.output_dir, f"{filename}.ply")
        
        n_points = len(xyz)
        
        # Generate colors
        if instance is not None:
            colors = self._generate_colors(instance)
        elif segment is not None:
            colors = self._generate_colors(segment)
        else:
            colors = np.ones((n_points, 3)) * 128
        
        colors = colors.astype(np.uint8)
        
        # Write PLY
        with open(output_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {n_points}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            if segment is not None:
                f.write("property int segment\n")
            if instance is not None:
                f.write("property int instance\n")
            f.write("end_header\n")
            
            for i in range(n_points):
                line = f"{xyz[i, 0]:.6f} {xyz[i, 1]:.6f} {xyz[i, 2]:.6f} "
                line += f"{colors[i, 0]} {colors[i, 1]} {colors[i, 2]}"
                if segment is not None:
                    line += f" {int(segment[i])}"
                if instance is not None:
                    line += f" {int(instance[i])}"
                f.write(line + "\n")
        
        print(f"[DumpPointCloud] Saved: {output_path}")
    
    def _save_npy(self, data_dict, filename):
        """Save full data_dict as numpy archive."""
        import os
        
        output_path = os.path.join(self.output_dir, f"{filename}.npz")
        
        # Extract arrays from data_dict
        save_dict = {}
        for key in self.keys:
            if key in data_dict:
                value = data_dict[key]
                if isinstance(value, np.ndarray):
                    save_dict[key] = value
        
        np.savez_compressed(output_path, **save_dict)
        print(f"[DumpPointCloud] Saved: {output_path}")
    
    def _generate_colors(self, labels):
        """Generate distinct colors for each label using a color palette."""
        if labels is None:
            return np.ones((1, 3)) * 128
        
        labels_flat = labels.flatten()
        unique_labels = np.unique(labels_flat)
        
        # Create color map
        np.random.seed(42)  # Consistent colors
        color_map = {}
        
        for i, label in enumerate(unique_labels):
            if label < 0:  # Background/unlabeled
                color_map[label] = np.array([128, 128, 128])  # Gray
            else:
                # Generate distinct color using golden ratio
                hue = (i * 0.618033988749895) % 1.0
                color_map[label] = self._hsv_to_rgb(hue, 0.8, 0.95) * 255
        
        # Map labels to colors
        colors = np.zeros((len(labels_flat), 3))
        for label, color in color_map.items():
            mask = labels_flat == label
            colors[mask] = color
        
        return colors
    
    def _hsv_to_rgb(self, h, s, v):
        """Convert HSV to RGB color space."""
        import colorsys
        return np.array(colorsys.hsv_to_rgb(h, s, v))
