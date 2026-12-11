"""Tests for deblur.blur."""

import numpy as np
import pytest
from scipy import ndimage

from deblur import add_noise, blur, gaussian_kernel, motion_kernel, psf_to_otf


@pytest.mark.parametrize("sigma", [0.5, 1, 2.5, 4])
def test_gaussian_kernel_normalized(sigma: float) -> None:
    """Gaussian kernel sums to 1 and has the default odd size."""
    k = gaussian_kernel(sigma)
    assert np.isclose(k.sum(), 1)
    assert k.shape[0] == 2 * int(np.ceil(4 * sigma)) + 1


@pytest.mark.parametrize("length,angle", [(5, 0), (15, 30), (16, 45), (9, 90)])
def test_motion_kernel_normalized(length: int, angle: float) -> None:
    """Motion kernel sums to 1."""
    assert np.isclose(motion_kernel(length, angle).sum(), 1)


@pytest.mark.parametrize("psf", [gaussian_kernel(2), motion_kernel(15, 30)])
def test_blur_matches_scipy_wrap(psf: np.ndarray) -> None:
    """FFT blur equals spatial circular convolution."""
    img = np.random.default_rng(0).random((64, 64))
    expected = ndimage.convolve(img, psf, mode="wrap")
    assert np.allclose(blur(img, psf), expected, atol=1e-10)


def test_gaussian_otf_matches_formula() -> None:
    """|H| along one axis is exp(-(2 pi sigma rho / N)^2 / 2)."""
    N, sigma = 128, 2
    H = np.abs(psf_to_otf(gaussian_kernel(sigma), (N, N)))
    rho = np.arange(N // 2)
    expected = np.exp(-((2 * np.pi * sigma * rho / N) ** 2) / 2)
    assert np.allclose(H[0, : N // 2], expected, atol=1e-3)


def test_box_otf_zeros() -> None:
    """Horizontal box of length L=16 on a 128-wide image has |H| = 0 at u = k*N/L."""
    N, L = 128, 16
    psf = motion_kernel(L, 0)
    assert np.count_nonzero(psf) == L
    H = np.abs(psf_to_otf(psf, (N, N)))
    for u in (8, 16, 24):
        assert H[0, u] < 1e-10
    assert H[0, 4] > 0.1


def test_add_noise_std() -> None:
    """Added noise has std close to sigma and is not clipped."""
    sigma = 0.05
    out = add_noise(np.zeros((512, 512)), sigma, rng=np.random.default_rng(0))
    assert abs(out.std() - sigma) < 0.1 * sigma
    assert out.min() < 0
