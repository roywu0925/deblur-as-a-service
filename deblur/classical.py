"""Classical deblurring: inverse filter, Wiener, Richardson-Lucy and TV half-quadratic splitting.

All methods assume circular convolution (as in deblur.blur.blur) and a known noise level.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from skimage.restoration import denoise_tv_chambolle

from deblur.blur import psf_to_otf
from deblur.filters import freq_radius

Denoiser = Callable[[np.ndarray, float], np.ndarray]


def inverse_filter(y: np.ndarray, psf: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Naive inverse filter X = Y / H, with frequencies where |H| < eps set to 0."""
    H = psf_to_otf(psf, y.shape)
    Y = np.fft.fft2(y)
    keep = np.abs(H) >= eps
    X = np.zeros_like(Y)
    X[keep] = Y[keep] / H[keep]
    return np.real(np.fft.ifft2(X))


def wiener_filter(y: np.ndarray, psf: np.ndarray, nsr: float | np.ndarray) -> np.ndarray:
    """Wiener deconvolution X = conj(H) / (|H|^2 + nsr) * Y; nsr is a scalar or an unshifted y.shape array."""
    H = psf_to_otf(psf, y.shape)
    G = np.conj(H) / (np.abs(H) ** 2 + nsr)
    return np.real(np.fft.ifft2(G * np.fft.fft2(y)))


def wiener_nsr_spectrum(y: np.ndarray, noise_sigma: float) -> np.ndarray:
    """Frequency-dependent NSR (unshifted layout) from a 1/f^2 signal-power model fitted on y."""
    fr = freq_radius(y.shape)
    fr[0, 0] = fr[0, 1]  # avoid division by zero at DC
    Py = np.abs(np.fft.fft2(y)) ** 2
    band = (fr > 0.01) & (fr < 0.03)
    A = np.median(Py[band] * fr[band] ** 2)
    return noise_sigma**2 * y.size / (A / fr**2)


def richardson_lucy(
    y: np.ndarray, psf: np.ndarray, n_iter: int = 30, eps: float = 1e-12
) -> np.ndarray:
    """FFT-based Richardson-Lucy deconvolution (multiplicative, keeps the output non-negative)."""
    H = psf_to_otf(psf, y.shape)
    Hc = np.conj(H)
    y = np.maximum(y, eps)
    x = np.full_like(y, y.mean())
    for _ in range(n_iter):
        reblurred = np.real(np.fft.ifft2(H * np.fft.fft2(x)))
        ratio = y / np.maximum(reblurred, eps)
        x = x * np.real(np.fft.ifft2(Hc * np.fft.fft2(ratio)))
    return x


def tv_denoiser(x: np.ndarray, sigma: float) -> np.ndarray:
    """Total-variation denoiser (Chambolle) with weight = sigma; usable as an HQS prior step."""
    return denoise_tv_chambolle(x, weight=sigma)


def hqs_deblur(
    y: np.ndarray,
    psf: np.ndarray,
    denoiser: Denoiser,
    noise_sigma: float,
    n_iter: int = 20,
    sigma_start: float = 0.1,
    lam: float = 0.1,
) -> np.ndarray:
    """Half-quadratic splitting: alternate a closed-form FFT data step and a denoiser(x, sigma) prior step."""
    H = psf_to_otf(psf, y.shape)
    Hc = np.conj(H)
    H2 = np.abs(H) ** 2
    Y = np.fft.fft2(y)
    ns = max(noise_sigma, 1e-3)
    sigmas = np.geomspace(sigma_start, max(noise_sigma, 0.005), n_iter)
    z = y
    for s in sigmas:
        mu = lam * ns**2 / s**2
        x = np.real(np.fft.ifft2((Hc * Y + mu * np.fft.fft2(z)) / (H2 + mu)))
        z = denoiser(x, float(s))
    return z
