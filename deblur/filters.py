"""Frequency-domain filtering: low/high-pass transfer functions and unsharp masking.

All masks use the unshifted fft2 layout (DC at [0, 0]), so they multiply fft2(img) directly.
"""

from __future__ import annotations

import numpy as np

_KINDS = ("ideal", "butterworth", "gaussian")


def freq_radius(shape: tuple[int, int]) -> np.ndarray:
    """Normalized radial frequency of each fft2 bin (unshifted): 0 at DC, 0.5 at Nyquist along an axis."""
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    return np.hypot(fy[:, None], fx[None, :])


def lowpass_mask(
    shape: tuple[int, int], cutoff: float, kind: str = "gaussian", order: int = 2
) -> np.ndarray:
    """Low-pass transfer function H in [0, 1] (unshifted layout); kind is ideal, butterworth or gaussian."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    r = freq_radius(shape)
    if kind == "ideal":
        return (r <= cutoff).astype(np.float64)
    if kind == "butterworth":
        return 1.0 / (1.0 + (r / cutoff) ** (2 * order))
    if kind == "gaussian":
        return np.exp(-(r**2) / (2 * cutoff**2))
    raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")


def highpass_mask(
    shape: tuple[int, int], cutoff: float, kind: str = "gaussian", order: int = 2
) -> np.ndarray:
    """High-pass transfer function: 1 - lowpass_mask(shape, cutoff, kind, order)."""
    return 1.0 - lowpass_mask(shape, cutoff, kind, order)


def apply_filter(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Filter img by multiplying its fft2 with the (unshifted) transfer function H."""
    return np.real(np.fft.ifft2(np.fft.fft2(img) * H))


def unsharp_mask(
    img: np.ndarray, amount: float = 1.0, cutoff: float = 0.1, kind: str = "gaussian"
) -> np.ndarray:
    """Sharpen by adding amount * high-pass component back to img; output is not clipped."""
    return img + amount * apply_filter(img, highpass_mask(img.shape, cutoff, kind))
