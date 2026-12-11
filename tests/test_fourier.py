"""Tests for deblur.fourier."""

import numpy as np
import pytest
from skimage import transform

from deblur import blur, gaussian_kernel, high_freq_ratio, load_sample, spectrum


@pytest.fixture(scope="module")
def img() -> np.ndarray:
    """128x128 camera image in [0, 1]."""
    return transform.resize(load_sample("camera"), (128, 128), anti_aliasing=True)


def test_parseval(img: np.ndarray) -> None:
    """Energy in space equals energy in frequency divided by N."""
    F = np.fft.fft2(img)
    assert np.allclose(np.sum(img**2), np.sum(np.abs(F) ** 2) / img.size)


def test_dc_equals_pixel_sum(img: np.ndarray) -> None:
    """The (0, 0) FFT coefficient is the sum of all pixels."""
    mag = spectrum(img, log=False, shift=False)
    assert np.isclose(mag[0, 0], img.sum())


def test_spectrum_centro_symmetric(img: np.ndarray) -> None:
    """For a real image |F(u, v)| = |F(-u, -v)|."""
    mag = spectrum(img, log=False, shift=False)
    flipped = np.roll(mag[::-1, ::-1], shift=(1, 1), axis=(0, 1))
    assert np.allclose(mag, flipped)


def test_high_freq_ratio_decreases_with_blur(img: np.ndarray) -> None:
    """More Gaussian blur leaves less high-frequency power."""
    ratios = [high_freq_ratio(img)] + [
        high_freq_ratio(blur(img, gaussian_kernel(s))) for s in (0.5, 1, 2, 4)
    ]
    assert all(a > b for a, b in zip(ratios, ratios[1:])), ratios
