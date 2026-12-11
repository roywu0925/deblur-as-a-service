"""Fourier-domain analysis: spectra, windows, radial power profiles."""

from __future__ import annotations

import numpy as np


def spectrum(img: np.ndarray, log: bool = True, shift: bool = True) -> np.ndarray:
    """Magnitude of the 2D FFT, optionally fftshift-ed (DC at center) and log1p-compressed."""
    F = np.fft.fft2(img)
    if shift:
        F = np.fft.fftshift(F)
    mag = np.abs(F)
    return np.log1p(mag) if log else mag


def hann2d(shape: tuple[int, int]) -> np.ndarray:
    """2D Hann window (outer product of 1D Hann windows); fades the borders to 0."""
    return np.outer(np.hanning(shape[0]), np.hanning(shape[1]))


def _power_spectrum(img: np.ndarray, window: bool) -> np.ndarray:
    """Centered power spectrum |F|^2; if window, subtract the mean and apply a Hann window first."""
    if window:
        img = (img - img.mean()) * hann2d(img.shape)
    return np.abs(np.fft.fftshift(np.fft.fft2(img))) ** 2


def radial_profile(img: np.ndarray, window: bool = True) -> np.ndarray:
    """Mean power at each integer radius from the spectrum center, for radii 1 .. min(h, w)//2 - 1."""
    P = _power_spectrum(img, window)
    h, w = P.shape
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - h // 2, xx - w // 2).astype(int)
    prof = np.bincount(r.ravel(), P.ravel()) / np.bincount(r.ravel())
    return prof[1 : min(h, w) // 2]


def high_freq_ratio(img: np.ndarray, cutoff: float = 0.25, window: bool = True) -> float:
    """Fraction of spectral power beyond cutoff * Nyquist radius (radius normalized per axis)."""
    P = _power_spectrum(img, window)
    h, w = P.shape
    yy, xx = np.indices(P.shape)
    r = np.hypot((yy - h // 2) / (h / 2), (xx - w // 2) / (w / 2))
    return float(P[r > cutoff].sum() / P.sum())
