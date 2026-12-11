"""Tests for deblur.classical and deblur.metrics."""

import numpy as np
import pytest
from skimage import transform

from deblur import (
    add_noise,
    blur,
    gaussian_kernel,
    hqs_deblur,
    inverse_filter,
    load_sample,
    psnr,
    richardson_lucy,
    ssim,
    tv_denoiser,
    wiener_filter,
    wiener_nsr_spectrum,
)

NOISE = 0.01


@pytest.fixture(scope="module")
def img() -> np.ndarray:
    """128x128 camera image in [0, 1]."""
    return transform.resize(load_sample("camera"), (128, 128), anti_aliasing=True)


@pytest.fixture(scope="module")
def clean_case(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free Gaussian sigma=1 blur: (blurred, psf)."""
    psf = gaussian_kernel(1)
    return blur(img, psf), psf


@pytest.fixture(scope="module")
def noisy_case(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian sigma=2 blur plus noise 0.01: (observed, psf)."""
    psf = gaussian_kernel(2)
    y = add_noise(blur(img, psf), NOISE, rng=np.random.default_rng(0))
    return y, psf


def test_inverse_filter_recovers_noise_free(img, clean_case) -> None:
    """Without noise, the inverse filter undoes the blur."""
    y, psf = clean_case
    assert np.abs(inverse_filter(y, psf, eps=1e-8) - img).max() < 1e-6


def test_wiener_tiny_nsr_matches_inverse(clean_case) -> None:
    """Wiener with nsr -> 0 reduces to the inverse filter."""
    y, psf = clean_case
    assert np.allclose(wiener_filter(y, psf, 1e-12), inverse_filter(y, psf, eps=1e-8), atol=1e-5)


@pytest.mark.parametrize("method", ["wiener", "wiener_spectral", "rl"])
def test_methods_improve_psnr(img, noisy_case, method: str) -> None:
    """Wiener (scalar and spectral NSR) and RL each gain >= 1.5 dB over the blurred input."""
    y, psf = noisy_case
    if method == "wiener":
        x = wiener_filter(y, psf, 0.01)
    elif method == "wiener_spectral":
        x = wiener_filter(y, psf, wiener_nsr_spectrum(y, NOISE))
    else:
        x = richardson_lucy(y, psf)
    assert psnr(x, img) >= psnr(y, img) + 1.5


def test_tv_hqs_beats_wiener(img, noisy_case) -> None:
    """TV-HQS gains >= 3 dB and beats scalar Wiener."""
    y, psf = noisy_case
    p_hqs = psnr(hqs_deblur(y, psf, tv_denoiser, NOISE), img)
    assert p_hqs >= psnr(y, img) + 3
    assert p_hqs > psnr(wiener_filter(y, psf, 0.01), img)


def test_richardson_lucy_flux_and_positivity(clean_case) -> None:
    """RL preserves total flux and stays non-negative."""
    y, psf = clean_case
    x = richardson_lucy(y, psf)
    assert abs(x.sum() / y.sum() - 1) < 0.01
    assert x.min() >= 0


def test_wiener_nsr_spectrum_shape(noisy_case) -> None:
    """Spectral NSR is a positive array of the image's shape."""
    y, _ = noisy_case
    nsr = wiener_nsr_spectrum(y, NOISE)
    assert nsr.shape == y.shape
    assert np.all(nsr > 0)


def test_metrics_identity(img) -> None:
    """An image compared with itself gives infinite PSNR and SSIM 1."""
    assert psnr(img, img) > 100
    assert np.isclose(ssim(img, img), 1.0)
