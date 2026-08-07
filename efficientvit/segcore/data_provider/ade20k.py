import math
import os
import pathlib
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image
from torch.utils.data.dataset import Dataset

from efficientvit.apps.data_provider import DataProvider, parse_image_size
from efficientvit.segcore.data_provider.utils import (
    Compose,
    PhotoMetricDistortion,
    RandomCrop,
    RandomHFlip,
    RandomScale,
    ToTensor,
)

__all__ = ["ADE20KDataset", "ADE20KEvalDataset", "ADE20KDataProvider"]


def _list_samples(data_dir: str, split_dir: str) -> list[tuple[str, str]]:
    image_root = os.path.join(data_dir, "images", split_dir)
    samples = []
    for dirpath, _, fnames in os.walk(image_root):
        for fname in sorted(fnames):
            if pathlib.Path(fname).suffix != ".jpg":
                continue
            image_path = os.path.join(dirpath, fname)
            mask_path = image_path.replace("/images/", "/annotations/")
            mask_path = ".".join([*mask_path.split(".")[:-1], "png"])
            samples.append((image_path, mask_path))
    if len(samples) == 0:
        raise FileNotFoundError(f"No ADE20K samples found under {image_root}")
    return samples


class ADE20KDataset(Dataset):
    """Training dataset: resizes the shorter side to `base_size`, then hands
    off to the (RandomScale, RandomCrop, RandomHFlip, ToTensor) pipeline.
    """

    n_classes = 150

    def __init__(self, data_dir: str, base_size: int, transform):
        super().__init__()
        self.samples = _list_samples(data_dir, "training")
        self.base_size = base_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, mask_path = self.samples[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path), dtype=np.int64) - 1  # 0 -> background/ignore -> -1

        h, w = image.shape[:2]
        short_side = min(h, w)
        if short_side != self.base_size:
            scale = self.base_size / short_side
            new_h, new_w = int(round(h * scale)), int(round(w * scale))
            image = cv2.resize(image, dsize=(new_w, new_h), interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, dsize=(new_w, new_h), interpolation=cv2.INTER_NEAREST)

        feed_dict = self.transform({"data": image, "label": mask})
        return feed_dict


class ADE20KEvalDataset(Dataset):
    """Validation dataset: whole-image inference, matching
    eval_efficientvit_seg_model.py::ADE20KDataset -- resizes so the longer
    side equals `crop_size` while keeping the other side a multiple of 32
    (required by the 32x-downsampling backbone), no cropping.
    """

    def __init__(self, data_dir: str, crop_size: int, mean_std: dict):
        super().__init__()
        self.samples = _list_samples(data_dir, "validation")
        self.crop_size = crop_size
        self.transform = ToTensor(**mean_std)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, mask_path = self.samples[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path), dtype=np.int64) - 1

        h, w = image.shape[:2]
        if h < w:
            th = self.crop_size
            tw = math.ceil(w / h * th / 32) * 32
        else:
            tw = self.crop_size
            th = math.ceil(h / w * tw / 32) * 32
        if th != h or tw != w:
            image = cv2.resize(image, dsize=(tw, th), interpolation=cv2.INTER_CUBIC)

        feed_dict = self.transform({"data": image, "label": mask})
        return {"index": index, "image_path": image_path, "mask_path": mask_path, **feed_dict}


class ADE20KDataProvider(DataProvider):
    name = "ade20k"

    data_dir = "/dataset/ade20k"
    n_classes = 150
    mean_std = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

    def __init__(
        self,
        data_dir: Optional[str] = None,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
        photometric_distortion: bool = True,
        ignore_index: int = -1,
        eval_crop_size: int = 512,
        ###########################################
        train_batch_size=16,
        test_batch_size=16,
        valid_size: Optional[int | float] = None,
        n_worker=8,
        image_size: int | list[int] | str = 512,  # train crop size
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        train_ratio: Optional[float] = None,
        drop_last: bool = True,
    ):
        self.data_dir = self.data_dir if data_dir is None else data_dir
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.photometric_distortion = photometric_distortion
        self.ignore_index = ignore_index
        self.eval_crop_size = eval_crop_size

        super().__init__(
            train_batch_size,
            test_batch_size,
            valid_size,
            n_worker,
            image_size,
            num_replicas,
            rank,
            train_ratio,
            drop_last,
        )

    def build_train_transform(self, image_size: Optional[tuple[int, int]] = None):
        crop_size = self.image_size if image_size is None else parse_image_size(image_size)
        ops = [RandomScale(self.min_scale, self.max_scale)]
        if self.photometric_distortion:
            ops.append(PhotoMetricDistortion())
        ops += [
            RandomCrop(crop_size, ignore_index=self.ignore_index),
            RandomHFlip(p=0.5),
            ToTensor(**self.mean_std),
        ]
        return Compose(ops)

    def build_valid_transform(self, image_size: Optional[tuple[int, int]] = None):
        # kept for API symmetry with DataProvider; ADE20KEvalDataset builds its
        # own ToTensor since the per-sample resize is aspect-ratio dependent.
        return ToTensor(**self.mean_std)

    def build_datasets(self) -> tuple[Any, Any, Any]:
        base_size = self.image_size[0] if isinstance(self.image_size, tuple) else self.image_size
        train_dataset = ADE20KDataset(self.data_dir, base_size, self.build_train_transform())
        test_dataset = ADE20KEvalDataset(self.data_dir, self.eval_crop_size, self.mean_std)
        val_dataset = None
        return train_dataset, val_dataset, test_dataset
