"""Image loading and conversion helpers."""

from __future__ import annotations

import numpy as np
from skimage import color, data, util


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert an image (gray, RGB or RGBA; uint8 or float) to float grayscale in [0, 1]."""
    img = util.img_as_float(np.asarray(img))
    if img.ndim == 3:
        img = color.rgb2gray(img[..., :3])
    return img.astype(np.float64)


def load_sample(name: str) -> np.ndarray:
    """Load a skimage.data sample (e.g. "camera", "astronaut", "brick") as float grayscale in [0, 1]."""
    loader = getattr(data, name, None)
    if loader is None or not callable(loader):
        raise ValueError(f"unknown skimage.data sample: {name!r}")
    return to_gray(loader())
