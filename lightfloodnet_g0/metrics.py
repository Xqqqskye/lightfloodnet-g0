"""Pixel and boundary segmentation metrics."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def segmentation_metrics(pred, label, valid):
    p, y = pred[valid], label[valid]
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, valid_pixels=int(valid.sum()),
                iou=tp / (tp + fp + fn + 1e-7), precision=precision, recall=recall,
                f1=2 * precision * recall / (precision + recall + 1e-7))


def erode(mask, radius):
    if radius == 0:
        return mask.copy()
    return binary_erosion(mask, structure=np.ones((3, 3), bool),
                          iterations=radius, border_value=0)


def boundary_metrics(pred, label, valid):
    """Inner contours; Euclidean BF tolerances 1/2/3 px; fixed 2-px inner BIoU.

    Both edges and bands use a common support eroded 4 pixels from invalid data
    and tile margins. Thus no label/NoData or tile cut is counted as a shore.
    Both-empty boundaries are undefined (NaN), not a perfect score. One-empty
    boundaries score zero. The CSV records all denominators and exclusions.
    This fixed-width, validity-masked Boundary IoU is NOT the API default
    (which chooses width from the image diagonal).
    """
    support = erode(valid, 4)
    p, y = (pred == 1) & valid, (label == 1) & valid
    pe = (p & ~erode(p, 1)) & support
    ye = (y & ~erode(y, 1)) & support
    npred, ngt = int(pe.sum()), int(ye.sum())
    out = dict(pred_edge_pixels=npred, gt_edge_pixels=ngt,
               boundary_support_pixels=int(support.sum()))
    dp = distance_transform_edt(~pe) if npred else None
    dy = distance_transform_edt(~ye) if ngt else None
    for tolerance in (1, 2, 3):
        mp = int((pe & (dy <= tolerance)).sum()) if ngt else 0
        mg = int((ye & (dp <= tolerance)).sum()) if npred else 0
        if not npred and not ngt:
            precision = recall = f1 = float('nan')
        else:
            precision = mp / npred if npred else 0.0
            recall = mg / ngt if ngt else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.update({f'boundary_f1_{tolerance}px': f1,
                    f'boundary_precision_{tolerance}px': precision,
                    f'boundary_recall_{tolerance}px': recall,
                    f'matched_pred_{tolerance}px': mp, f'matched_gt_{tolerance}px': mg})
    pb, yb = (p & ~erode(p, 2)) & support, (y & ~erode(y, 2)) & support
    union = int((pb | yb).sum())
    out['boundary_iou_2px'] = int((pb & yb).sum()) / union if union else float('nan')
    return out
