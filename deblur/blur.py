"""Forward model: blur kernels (PSFs), transfer functions, circular blurring and noise."""

from __future__ import annotations

import math

import numpy as np


def gaussian_kernel(sigma: float, size: int | None = None) -> np.ndarray:
    """Normalized 2D Gaussian PSF; default size is 2*ceil(4*sigma) + 1."""
    if size is None:
        size = 2 * math.ceil(4 * sigma) + 1
    ax = np.arange(size) - (size - 1) / 2
    g = np.exp(-(ax**2) / (2 * sigma**2))
    k = np.outer(g, g)
    return k / k.sum()


def motion_kernel(length: int, angle_deg: float = 0, size: int | None = None) -> np.ndarray:
    """Normalized linear motion PSF of `length` pixels at `angle_deg` (counter-clockwise from +x).

    Samples points along the line and marks the pixels they hit, like the notebook, but
    rounds half up (not Python's half-to-even), so an even-length line covers exactly
    `length` pixels. Default size is the smallest odd size that fits: 2*(length//2) + 1.
    """
    if size is None:
        size = 2 * (length // 2) + 1
    k = np.zeros((size, size))
    c = size // 2
    a = np.deg2rad(angle_deg)
    t = np.linspace(-(length - 1) / 2, (length - 1) / 2, length * 4)
    x = np.floor(c + t * np.cos(a) + 0.5).astype(int)
    y = np.floor(c - t * np.sin(a) + 0.5).astype(int)
    k[y, x] = 1
    return k / k.sum()


def psf_to_otf(psf: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Transfer function H: zero-pad the PSF to `shape`, move its center to (0, 0), take fft2."""
    kh, kw = psf.shape
    padded = np.zeros(shape, dtype=np.float64)
    padded[:kh, :kw] = psf
    padded = np.roll(padded, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(padded)


def blur(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    """Circular convolution of img with psf via the convolution theorem."""
    return np.real(np.fft.ifft2(psf_to_otf(psf, img.shape) * np.fft.fft2(img)))


def add_noise(
    img: np.ndarray, sigma: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add zero-mean Gaussian noise with std sigma; no clipping, so noise statistics stay exact."""
    rng = np.random.default_rng() if rng is None else rng
    return img + rng.normal(0.0, sigma, img.shape)
