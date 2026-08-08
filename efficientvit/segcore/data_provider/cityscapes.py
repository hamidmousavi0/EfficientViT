import os
import pathlib
from typing import Any, Optional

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
    Resize,
    ToTensor,
)

__all__ = ["CityscapesDataset", "CityscapesDataProvider"]


class CityscapesDataset(Dataset):
    # matches applications/efficientvit_seg/eval_efficientvit_seg_model.py::CityscapesDataset
    # and the class order baked into the pretrained SegHead (n_classes=19).
    classes = (
        "road",
        "sidewalk",
        "building",
        "wall",
        "fence",
        "pole",
        "traffic light",
        "traffic sign",
        "vegetation",
        "terrain",
        "sky",
        "person",
        "rider",
        "car",
        "truck",
        "bus",
        "train",
        "motorcycle",
        "bicycle",
    )
    label_map = np.array(
        (
            -1, -1, -1, -1, -1, -1, -1,
            0,  # road 7
            1,  # sidewalk 8
            -1, -1,
            2,  # building 11
            3,  # wall 12
            4,  # fence 13
            -1, -1, -1,
            5,  # pole 17
            -1,
            6,  # traffic light 19
            7,  # traffic sign 20
            8,  # vegetation 21
            9,  # terrain 22
            10,  # sky 23
            11,  # person 24
            12,  # rider 25
            13,  # car 26
            14,  # truck 27
            15,  # bus 28
            -1, -1,
            16,  # train 31
            17,  # motorcycle 32
            18,  # bicycle 33
        )
    )

    def __init__(self, data_dir: str, split: str, transform=None):
        super().__init__()
        assert split in ("train", "val")
        image_root = os.path.join(data_dir, "leftImg8bit", split)

        samples = []
        for dirpath, _, fnames in os.walk(image_root):
            for fname in sorted(fnames):
                if pathlib.Path(fname).suffix != ".png":
                    continue
                image_path = os.path.join(dirpath, fname)
                mask_path = image_path.replace("/leftImg8bit/", "/gtFine/").replace(
                    "_leftImg8bit.", "_gtFine_labelIds."
                )
                samples.append((image_path, mask_path))
        if len(samples) == 0:
            raise FileNotFoundError(f"No Cityscapes samples found under {image_root}")
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        image_path, mask_path = self.samples[index]
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))
        mask = self.label_map[mask]

        feed_dict = {"data": image, "label": mask}
        if self.transform is not None:
            feed_dict = self.transform(feed_dict)
        return feed_dict


class CityscapesDataProvider(DataProvider):
    name = "cityscapes"

    data_dir = "/home/deepevolve/Document/EfficientVit/dataset/cityscapes"
    n_classes = 19
    mean_std = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}

    def __init__(
        self,
        data_dir: Optional[str] = None,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
        photometric_distortion: bool = False,
        ignore_index: int = -1,
        eval_crop_size: Optional[int | list[int] | str] = None,  # None -> full-res (1024, 2048)
        ###########################################
        train_batch_size=16,
        test_batch_size=16,
        valid_size: Optional[int | float] = None,
        n_worker=8,
        image_size: int | list[int] | str = "1024-1024",  # train crop size (h-w)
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
        self.eval_crop_size = None if eval_crop_size is None else parse_image_size(eval_crop_size)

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
        crop_size = self.image_size if image_size is None else image_size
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
        # Cityscapes images all share the same (1024, 2048) resolution, so by
        # default we evaluate at full resolution (eval_crop_size=None), matching
        # eval_efficientvit_seg_model.py.
        size = self.eval_crop_size if image_size is None else image_size
        return Compose([Resize(size), ToTensor(**self.mean_std)])

    def build_datasets(self) -> tuple[Any, Any, Any]:
        train_dataset = CityscapesDataset(self.data_dir, "train", self.build_train_transform())
        test_dataset = CityscapesDataset(self.data_dir, "val", self.build_valid_transform())
        val_dataset = None  # Cityscapes has no separate held-out val split; "val" acts as test.
        return train_dataset, val_dataset, test_dataset
