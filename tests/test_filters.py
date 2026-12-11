"""Tests for deblur.filters."""

import numpy as np
import pytest
from skimage import transform

from deblur import (
    apply_filter,
    high_freq_ratio,
    highpass_mask,
    load_sample,
    lowpass_mask,
    unsharp_mask,
)

KINDS = ["ideal", "butterworth", "gaussian"]
SHAPE = (64, 96)


@pytest.fixture(scope="module")
def img() -> np.ndarray:
    """128x128 camera image in [0, 1]."""
    return transform.resize(load_sample("camera"), (128, 128), anti_aliasing=True)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mask_fn", [lowpass_mask, highpass_mask])
def test_mask_shape_and_range(mask_fn, kind: str) -> None:
    """Masks match the input shape and lie in [0, 1]."""
    H = mask_fn(SHAPE, 0.1, kind)
    assert H.shape == SHAPE
    assert H.min() >= 0 and H.max() <= 1


@pytest.mark.parametrize("kind", KINDS)
def test_lowpass_plus_highpass_is_one(kind: str) -> None:
    """Low-pass and high-pass are complementary."""
    assert np.allclose(lowpass_mask(SHAPE, 0.1, kind) + highpass_mask(SHAPE, 0.1, kind), 1)


@pytest.mark.parametrize("kind", KINDS)
def test_lowpass_dc_is_one(kind: str) -> None:
    """Low-pass passes DC unchanged."""
    assert lowpass_mask(SHAPE, 0.1, kind)[0, 0] == 1


def test_ideal_zero_beyond_cutoff() -> None:
    """Ideal low-pass is exactly 0 beyond the cutoff."""
    cutoff = 0.1
    r = np.hypot(np.fft.fftfreq(SHAPE[0])[:, None], np.fft.fftfreq(SHAPE[1])[None, :])
    H = lowpass_mask(SHAPE, cutoff, "ideal")
    assert np.all(H[r > cutoff] == 0)
    assert np.all(H[r <= cutoff] == 1)


def test_identity_filter() -> None:
    """H = ones returns the input."""
    x = np.random.default_rng(0).random(SHAPE)
    assert np.allclose(apply_filter(x, np.ones(SHAPE)), x)


@pytest.mark.parametrize("kind", KINDS)
def test_means(img: np.ndarray, kind: str) -> None:
    """Low-pass preserves the mean; high-pass output has zero mean."""
    lo = apply_filter(img, lowpass_mask(img.shape, 0.1, kind))
    hi = apply_filter(img, highpass_mask(img.shape, 0.1, kind))
    assert np.isclose(lo.mean(), img.mean())
    assert abs(hi.mean()) < 1e-10


@pytest.mark.parametrize("kind", KINDS)
def test_high_freq_ratio_direction(img: np.ndarray, kind: str) -> None:
    """Low-pass lowers high-frequency power; unsharp masking raises it."""
    base = high_freq_ratio(img)
    assert high_freq_ratio(apply_filter(img, lowpass_mask(img.shape, 0.1, kind))) < base
    assert high_freq_ratio(unsharp_mask(img, kind=kind)) > base


def test_ideal_rings_more_than_gaussian() -> None:
    """On a step edge, the ideal low-pass overshoots above 1 more than the Gaussian (Gibbs ringing)."""
    step = np.zeros((64, 64))
    step[:, 32:] = 1.0
    ideal = apply_filter(step, lowpass_mask(step.shape, 0.1, "ideal"))
    gauss = apply_filter(step, lowpass_mask(step.shape, 0.1, "gaussian"))
    assert ideal.max() > 1.0 + 0.05
    assert ideal.max() > gauss.max()
    assert gauss.max() < 1.0 + 1e-6  # tiny overshoot from sampling on a finite grid
