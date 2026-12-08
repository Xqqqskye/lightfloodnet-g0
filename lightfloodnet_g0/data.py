"""Sen1Floods11 data splits and GeoTIFF I/O."""

from pathlib import Path
import random

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader, Dataset

from .preprocessing import sar_features

SPLIT_REGIONS = {
    "train": ("Bolivia", "Ghana", "India", "Mekong", "Nigeria", "Pakistan", "Paraguay"),
    "val": ("Somalia", "Spain"),
    "test": ("Sri-Lanka", "USA"),
}
SPLIT_COUNTS = {"train": 279, "val": 56, "test": 111}
Pair = tuple[Path, Path]


def find_pairs(root: Path, split: str) -> list[Pair]:
    candidates = (root / "flood_events/HandLabeled", root,
                  root / "v1.1/data/flood_events/HandLabeled")
    for data in candidates:
        if (data / "S1Hand").is_dir() and (data / "LabelHand").is_dir():
            break
    else:
        raise FileNotFoundError(f"Expected S1Hand and LabelHand folders under {root}")
    regions = SPLIT_REGIONS[split]
    images = [p for p in sorted((data / "S1Hand").glob("*_S1Hand.tif"))
              if p.name.split("_")[0] in regions]
    if len(images) != SPLIT_COUNTS[split]:
        raise ValueError(f"{split}: expected {SPLIT_COUNTS[split]} images, found {len(images)}")
    pairs = [(p, data / "LabelHand" / p.name.replace("_S1Hand", "_LabelHand")) for p in images]
    for _, label in pairs:
        if not label.is_file():
            raise FileNotFoundError(label)
    return pairs


def read_sar(path: Path):
    with rasterio.open(path) as src:
        if src.count < 2:
            raise ValueError(f"Expected VV and VH in the first two bands of {path}")
        raw = src.read((1, 2))
        valid = (src.read_masks((1, 2)) > 0).all(0) & np.isfinite(raw).all(0)
        return sar_features(raw), valid, src.profile


def read_sample(pair: Pair):
    image, label = pair
    features, valid, profile = read_sar(image)
    with rasterio.open(label) as src:
        target = src.read(1)
        if (target.shape != features.shape[-2:] or src.crs != profile["crs"]
                or not src.transform.almost_equals(profile["transform"])):
            raise ValueError(f"Image and label grids differ: {image}, {label}")
    if not np.isin(target, (-1, 0, 1)).all():
        raise ValueError(f"Expected label values -1, 0 and 1 in {label}")
    target = target.astype(np.int16)
    target[~valid] = -1
    return features, target, profile


def write_mask(path: Path, prediction: np.ndarray, valid: np.ndarray, profile):
    profile = dict(profile, count=1, dtype="uint8", nodata=255, compress="deflate")
    mask = np.where(valid, prediction, 255).astype(np.uint8)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask, 1)


class TrainingCrops(Dataset):
    """Draw one random or water-centered training crop per valid image."""

    def __init__(self, pairs: list[Pair], size: int = 256, center_probability: float = 0.5):
        import albumentations as A
        import cv2
        from scipy import ndimage

        self.size = size
        self.center_probability = center_probability
        self.samples = []
        self.excluded = []
        max_area = max(64, size * size // 4)
        for pair in pairs:
            features, target, _ = read_sample(pair)
            if not (target >= 0).any():
                self.excluded.append(pair[0].name)
                continue
            labels, count = ndimage.label(target == 1, structure=np.ones((3, 3), dtype=np.uint8))
            areas = np.bincount(labels.ravel(), minlength=count + 1)
            centers = []
            for component, area_slice in enumerate(ndimage.find_objects(labels), start=1):
                if 4 <= areas[component] <= max_area:
                    yy, xx = np.where(labels[area_slice] == component)
                    centers.append((float((yy + area_slice[0].start).mean()),
                                    float((xx + area_slice[1].start).mean())))
            self.samples.append((features, target, centers))

        self.augment = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15,
                               border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=-1, p=0.4),
            A.GaussNoise(var_limit=(0.0001, 0.0025), mean=0, p=0.3),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        features, target, centers = self.samples[index]
        size = self.size
        height, width = target.shape
        if height < size or width < size:
            pad_y, pad_x = max(size - height, 0), max(size - width, 0)
            features = np.pad(features, ((0, 0), (0, pad_y), (0, pad_x)))
            target = np.pad(target, ((0, pad_y), (0, pad_x)), constant_values=-1)
            height, width = target.shape
        if centers and random.random() < self.center_probability:
            cy, cx = random.choice(centers)
            jitter = size // 8
            cy += random.randint(-jitter, jitter)
            cx += random.randint(-jitter, jitter)
            top = int(np.clip(round(cy - size / 2), 0, height - size))
            left = int(np.clip(round(cx - size / 2), 0, width - size))
        else:
            top = random.randint(0, height - size)
            left = random.randint(0, width - size)
        crop = np.s_[top:top + size, left:left + size]
        result = self.augment(image=np.moveaxis(features[:, crop[0], crop[1]], 0, -1),
                              mask=target[crop].astype(np.int64))
        x = np.ascontiguousarray(np.moveaxis(result["image"], -1, 0), dtype=np.float32)
        y = np.ascontiguousarray(result["mask"], dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def seed_worker(_worker_id):
    import cv2

    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def training_loader(dataset, batch_size, workers, seed, device):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                      pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed))
