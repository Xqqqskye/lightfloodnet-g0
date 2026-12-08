"""Evaluate image-level, pooled, boundary and small-object performance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
import torch

from .data import Pair, read_sample, write_mask
from .inference import predict_proba
from .metrics import boundary_metrics, segmentation_metrics

METRICS = ("iou", "f1", "precision", "recall", "boundary_f1_1px",
           "boundary_f1_2px", "boundary_f1_3px", "boundary_iou_2px")
WATER_BINS = ((0.0, 0.01, "water_lt_1pct"), (0.01, 0.05, "water_1_5pct"),
              (0.05, 0.10, "water_5_10pct"), (0.10, 1.01, "water_ge_10pct"))
OBJECT_BINS = ((1, 16, "1-16"), (17, 64, "17-64"), (65, 256, "65-256"),
               (257, np.inf, "257+"))


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    regions = [("all", frame), *frame.groupby("region", sort=True)]
    rows = []
    for region, group in regions:
        row = {"region": region, "chips": len(group)}
        for key in METRICS:
            row[f"macro_{key}"] = group[key].mean()
            row[f"defined_{key}"] = group[key].count()
        tp, fp, fn = group[["tp", "fp", "fn"]].sum()
        row["pooled_iou"] = tp / (tp + fp + fn + 1e-7)
        rows.append(row)
    return pd.DataFrame(rows)


def water_bins(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi, name in WATER_BINS:
        group = frame[(frame.label_water_fraction >= lo) & (frame.label_water_fraction < hi)]
        row = {"water_bin": name, "chips": len(group)}
        row.update({f"macro_{key}": group[key].mean() for key in METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate(model, samples, device, use_tta: bool, output: Path | None = None,
             save_masks: bool = False) -> pd.DataFrame:
    """Consume (pair, sample) tuples; validation may reuse a cache."""
    model.eval()
    rows = []
    object_counts = np.zeros((len(OBJECT_BINS), 2), dtype=np.int64)
    empty_chips = empty_fp = empty_valid = 0
    for (path, _), (features, label, profile) in samples:
        valid = label >= 0
        if valid.any():
            probability = predict_proba(model, torch.from_numpy(features)[None].to(device), use_tta)
            pred = probability[0, 1].cpu().numpy() >= 0.5
        else:
            pred = np.zeros(label.shape, dtype=bool)
        row = segmentation_metrics(pred, label, valid)
        if not valid.any():
            row.update({key: np.nan for key in METRICS[:4]})
        row.update(boundary_metrics(pred, label, valid))
        water = label == 1
        row.update(image=path.name, region=path.name.split("_")[0],
                   label_water_fraction=water.sum() / max(valid.sum(), 1))
        rows.append(row)

        if output is not None:
            if save_masks:
                write_mask(output / f"{path.stem}_prediction.tif", pred, valid, profile)
            if not water.any() and valid.any():
                empty_chips += 1
                empty_fp += row["fp"]
                empty_valid += row["valid_pixels"]
            components, count = ndimage.label(water, structure=np.ones((3, 3), dtype=bool))
            areas = np.bincount(components.ravel(), minlength=count + 1)[1:]
            hits = np.bincount(components[pred & water], minlength=count + 1)[1:]
            for index, (lo, hi, _) in enumerate(OBJECT_BINS):
                selected = (areas >= lo) & (areas <= hi)
                object_counts[index] += [selected.sum(), (selected & (hits >= 0.5 * areas)).sum()]

    frame = pd.DataFrame(rows)
    if output is not None:
        frame.to_csv(output / "per_chip.csv", index=False)
        summarize(frame).to_csv(output / "summary.csv", index=False)
        water_bins(frame).to_csv(output / "water_bins.csv", index=False)
        objects = [
            dict(area_pixels=name, reference_components=count, recovered_components=hits,
                 recall_at_50pct=hits / count if count else np.nan)
            for (_, _, name), (count, hits) in zip(OBJECT_BINS, object_counts)
        ]
        pd.DataFrame(objects).to_csv(output / "component_summary.csv", index=False)
        (output / "empty_water_fp.json").write_text(json.dumps(dict(
            chips=empty_chips, false_positive_pixels=empty_fp, valid_pixels=empty_valid,
            false_positive_fraction=empty_fp / empty_valid if empty_valid else None),
            indent=2), encoding="utf-8")
    return frame


def iter_samples(pairs: list[Pair]):
    for pair in pairs:
        yield pair, read_sample(pair)
