"""Image quality metrics: PSNR and SSIM."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(x: np.ndarray, ref: np.ndarray, data_range: float = 1.0, clip: bool = True) -> float:
    """Peak signal-to-noise ratio in dB; x is clipped to [0, data_range] first when clip=True."""
    if clip:
        x = np.clip(x, 0.0, data_range)
    mse = float(np.mean((np.asarray(x, dtype=np.float64) - ref) ** 2))
    if mse == 0:
        return float("inf")
    return float(10 * np.log10(data_range**2 / mse))


def ssim(x: np.ndarray, ref: np.ndarray, data_range: float = 1.0, clip: bool = True) -> float:
    """Structural similarity (skimage); x is clipped to [0, data_range] first when clip=True."""
    if clip:
        x = np.clip(x, 0.0, data_range)
    return float(
        structural_similarity(
            np.asarray(x, dtype=np.float64),
            np.asarray(ref, dtype=np.float64),
            data_range=data_range,
        )
    )
