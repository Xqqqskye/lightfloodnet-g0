"""SAR input preprocessing for the historical G0 checkpoint."""

import numpy as np


def sar_features(raw):
    """Scale VV and VH in [-30, 0] dB, then append clipped scaled VV/VH."""
    clean = np.nan_to_num(raw[:2].astype(np.float32), nan=-30, neginf=-30, posinf=0)
    vv, vh = (np.clip(clean, -30, 0) + 30) / 30
    ratio = np.clip(vv / (vh + 1e-6), 0, 5) / 5
    return np.stack([vv, vh, ratio]).astype(np.float32)
