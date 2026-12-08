"""Training objectives."""

import torch
import torch.nn.functional as F


def focal_tversky(logits, target):
    """Equal-weight focal and Tversky loss over labeled pixels."""
    logits = logits.float()
    valid = (target == 0) | (target == 1)
    if not valid.any():
        return logits.sum() * 0
    safe_target = torch.where(valid, target, torch.zeros_like(target)).long()
    ce = F.cross_entropy(logits, safe_target, reduction='none')
    focal_pixels = (1 - torch.exp(-ce)).pow(2) * ce
    weights = valid.float()
    focal = (focal_pixels * weights).sum() / weights.sum()
    probability = torch.softmax(logits, dim=1)[:, 1] * valid.float()
    truth = (safe_target == 1).float() * valid.float()
    tp = (probability * truth).sum()
    fp = (probability * (1 - truth) * valid.float()).sum()
    fn = ((1 - probability) * truth).sum()
    tversky = 1 - (tp + 1e-7) / (tp + 0.3 * fp + 0.7 * fn + 1e-7)
    return 0.5 * focal + 0.5 * tversky
