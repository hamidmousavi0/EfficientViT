import math
import random
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as tvF

__all__ = [
    "RandomHFlip",
    "RandomScale",
    "RandomCrop",
    "PhotoMetricDistortion",
    "Resize",
    "Normalize",
    "ToTensor",
    "Compose",
]


class Compose:
    """Chains a list of feed_dict -> feed_dict transforms, mirroring
    torchvision.transforms.Compose but operating on the {"data", "label"} dict
    convention used throughout efficientvit (see eval_efficientvit_seg_model.py).
    """

    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, feed_dict: dict[str, Any]) -> dict[str, Any]:
        for t in self.transforms:
            feed_dict = t(feed_dict)
        return feed_dict

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.transforms})"


class RandomHFlip:
    """Randomly flips image and label horizontally with probability p."""

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if random.random() < self.p:
            image, label = feed_dict["data"], feed_dict["label"]
            image = np.ascontiguousarray(image[:, ::-1, :])
            label = np.ascontiguousarray(label[:, ::-1])
            return {"data": image, "label": label}
        return feed_dict


class RandomScale:
    """Randomly rescales image (bicubic) and label (nearest) by a ratio
    sampled uniformly from [min_scale, max_scale]. This is the standard
    "random scale" augmentation used for semantic segmentation training
    (DeepLab/SegFormer/SegNeXt style), which the multi-scale learning
    ability of EfficientViT is designed to benefit from.
    """

    def __init__(self, min_scale: float = 0.5, max_scale: float = 2.0):
        self.min_scale = min_scale
        self.max_scale = max_scale

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        image, label = feed_dict["data"], feed_dict["label"]
        scale = random.uniform(self.min_scale, self.max_scale)
        h, w = image.shape[:2]
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        image = cv2.resize(image, dsize=(new_w, new_h), interpolation=cv2.INTER_CUBIC)
        label = cv2.resize(label, dsize=(new_w, new_h), interpolation=cv2.INTER_NEAREST)
        return {"data": image, "label": label}


class RandomCrop:
    """Pads (if needed) and randomly crops image/label to crop_size.
    Image is padded with `fill` (default: ImageNet mean, 0-255 scale) and
    label is padded with `ignore_index` so padded regions do not
    contribute to the loss / mIoU.
    """

    def __init__(
        self,
        crop_size: tuple[int, int],
        ignore_index: int = -1,
        fill: tuple[float, float, float] = (123.675, 116.28, 103.53),
    ):
        self.crop_size = crop_size  # (h, w)
        self.ignore_index = ignore_index
        self.fill = fill

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        image, label = feed_dict["data"], feed_dict["label"]
        crop_h, crop_w = self.crop_size
        h, w = image.shape[:2]

        pad_h = max(crop_h - h, 0)
        pad_w = max(crop_w - w, 0)
        if pad_h > 0 or pad_w > 0:
            image = cv2.copyMakeBorder(
                image, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_CONSTANT, value=self.fill
            )
            label = cv2.copyMakeBorder(
                label, 0, pad_h, 0, pad_w, borderType=cv2.BORDER_CONSTANT, value=self.ignore_index
            )

        h, w = image.shape[:2]
        y0 = random.randint(0, h - crop_h)
        x0 = random.randint(0, w - crop_w)
        image = image[y0 : y0 + crop_h, x0 : x0 + crop_w]
        label = label[y0 : y0 + crop_h, x0 : x0 + crop_w]
        return {"data": image, "label": label}


class PhotoMetricDistortion:
    """Lightweight color jitter (brightness/contrast/saturation/hue),
    applied to the image only. Optional -- disable by setting
    data_aug.photometric_distortion: false in the config.
    """

    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        image = feed_dict["data"]
        pil_image = tvF.to_pil_image(image)
        if self.brightness > 0 and random.random() < 0.5:
            pil_image = tvF.adjust_brightness(pil_image, 1 + random.uniform(-self.brightness, self.brightness))
        if self.contrast > 0 and random.random() < 0.5:
            pil_image = tvF.adjust_contrast(pil_image, 1 + random.uniform(-self.contrast, self.contrast))
        if self.saturation > 0 and random.random() < 0.5:
            pil_image = tvF.adjust_saturation(pil_image, 1 + random.uniform(-self.saturation, self.saturation))
        if self.hue > 0 and random.random() < 0.5:
            pil_image = tvF.adjust_hue(pil_image, random.uniform(-self.hue, self.hue))
        feed_dict["data"] = np.array(pil_image)
        return feed_dict


class Resize:
    """Deterministic resize used for validation. If size is None, this is a
    no-op (used e.g. for Cityscapes, whose images already share a fixed
    resolution). Mirrors the Resize used in eval_efficientvit_seg_model.py
    so training-time validation numbers match the standalone eval script.
    """

    def __init__(self, size: Optional[tuple[int, int]], interpolation: int = cv2.INTER_CUBIC):
        self.size = size
        self.interpolation = interpolation

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.size is None:
            return feed_dict
        image, label = feed_dict["data"], feed_dict["label"]
        height, width = self.size
        h, w = image.shape[:2]
        if height != h or width != w:
            image = cv2.resize(image, dsize=(width, height), interpolation=self.interpolation)
        return {"data": image, "label": label}


class Normalize:
    """No-op placeholder kept for API symmetry; normalization is folded into
    ToTensor (as in eval_efficientvit_seg_model.py) to avoid an extra pass
    over the array.
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, feed_dict: dict[str, Any]) -> dict[str, Any]:
        return feed_dict


class ToTensor:
    def __init__(self, mean, std, inplace: bool = False):
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def __call__(self, feed_dict: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        image, label = feed_dict["data"], feed_dict["label"]
        image = image.transpose((2, 0, 1))  # (H, W, C) -> (C, H, W)
        image = torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32).div(255.0)
        label = torch.as_tensor(np.ascontiguousarray(label), dtype=torch.int64)
        image = tvF.normalize(image, self.mean, self.std, self.inplace)
        return {"data": image, "label": label}


def pad_to_multiple(h: int, w: int, multiple: int = 32) -> tuple[int, int]:
    return int(math.ceil(h / multiple) * multiple), int(math.ceil(w / multiple) * multiple)
