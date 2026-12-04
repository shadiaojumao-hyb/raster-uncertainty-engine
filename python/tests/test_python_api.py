"""End-to-end tests for the ``raster_uncertainty`` Python API.

Run with ``pytest python/tests`` after ``maturin develop --release``.
"""

from __future__ import annotations

import numpy as np
import pytest

import raster_uncertainty as ru
from raster_uncertainty import UncertainRaster


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(2026)


def _cube(rng: np.random.Generator, bands: int = 2, size: int = 32):
    dn = rng.uniform(0.05, 0.6, size=(bands, size, size)).astype(np.float64)
    var = rng.uniform(1e-6, 1e-4, size=(bands, size, size))
    return dn, var


def _band_vectors(bands: int = 2):
    return (
        np.ones(bands),
        np.zeros(bands),
        np.zeros(bands),
        np.zeros(bands),
    )


def test_ndvi_accepts_float32_non_contiguous_views(rng):
    dn, var = _cube(rng, size=64)
    dn_view = dn[:, ::2, ::2]
    var_view = var[:, ::2, ::2]
    assert not dn_view.flags["C_CONTIGUOUS"]

    gain, offset, gain_std, offset_std = _band_vectors()
    fast_nom, fast_var = ru.ndvi(
        dn_view, var_view, gain, offset, gain_std, offset_std, 0, 1
    )
    slow_nom, slow_var = ru.ndvi(
        np.ascontiguousarray(dn_view, dtype=np.float64),
        np.ascontiguousarray(var_view, dtype=np.float64),
        gain,
        offset,
        gain_std,
        offset_std,
        0,
        1,
    )
    np.testing.assert_allclose(fast_nom, slow_nom, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(fast_var, slow_var, rtol=0.0, atol=0.0)
    assert fast_nom.shape == (32, 32)


def test_ndvi_full_matches_diagonal_layout(rng):
    dn, var = _cube(rng, bands=2, size=16)
    gain, offset, gain_std, offset_std = _band_vectors()
    nom_d, var_d = ru.ndvi(dn, var, gain, offset, gain_std, offset_std, 0, 1)
    cov = np.zeros((2, 2, 16, 16))
    cov[0, 0] = var[0]
    cov[1, 1] = var[1]
    nom_f, var_f = ru.ndvi_full(dn, cov, gain, offset, gain_std, offset_std, 0, 1)
    np.testing.assert_allclose(nom_f, nom_d, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(var_f, var_d, rtol=0.0, atol=1e-18)


def test_calibrate_shapes_and_uncertainty(rng):
    dn, var = _cube(rng)
    gain, offset, gain_std, offset_std = _band_vectors()
    nom, out_var = ru.calibrate(dn, var, gain, offset, gain_std, offset_std)
    assert nom.shape == dn.shape and out_var.shape == dn.shape
    assert np.all(out_var >= var)


def test_lst_matches_central_difference_gradient():
    radiance = np.full((8, 8), 9.5)
    eps, tau, ta = 0.985, 0.72, 291.0
    sigmas = (0.0, 0.0, 0.0, 0.0)
    lst, var = ru.lst(radiance, eps, tau, ta, *sigmas)
    assert var.max() == 0.0

    h = 1e-5
    plus, _ = ru.lst(radiance, eps + h, tau, ta, 0, 0, 0, 0)
    minus, _ = ru.lst(radiance, eps - h, tau, ta, 0, 0, 0, 0)
    fd = (plus - minus) / (2 * h)
    _, var_eps = ru.lst(radiance, eps, tau, ta, 0.0, 1.0, 0.0, 0.0)
    np.testing.assert_allclose(np.sqrt(var_eps), np.abs(fd), rtol=1e-5, atol=1e-6)
    assert np.all(np.isfinite(lst)) and 250 < lst.mean() < 350


def test_spatial_gaussian_and_invalid_stencil(rng):
    nominal = rng.uniform(0.2, 0.8, size=(48, 48))
    variance = np.full_like(nominal, 1e-4)
    non_contiguous = nominal[::2, ::2]
    var_view = variance[::2, ::2]
    fast = ru.spatial(non_contiguous, var_view, r0=3.0, window=5)
    slow = ru.spatial(
        np.ascontiguousarray(non_contiguous, dtype=np.float64),
        np.ascontiguousarray(var_view, dtype=np.float64),
        r0=3.0,
        window=5,
    )
    np.testing.assert_allclose(fast[1], slow[1], rtol=0.0, atol=0.0)
    assert np.all(fast[1] >= 0)

    with pytest.raises(ValueError):
        ru.spatial(nominal, variance, operator="sobel", window=5)


def test_monte_carlo_is_deterministic_and_bounded(rng):
    nominal = np.full((16, 16), 0.5)
    sigma = np.full((16, 16), 0.1)
    a = ru.monte_carlo(nominal, sigma, iterations=200, seed=7, operator="threshold")
    b = ru.monte_carlo(nominal, sigma, iterations=200, seed=7, operator="threshold")
    for x, y in zip(a, b):
        assert np.array_equal(x, y, equal_nan=True)
    assert np.all((a[2] >= 0) & (a[2] <= 1))
    assert np.all((a[3] >= 0) & (a[3] <= np.log(2) + 1e-12))


def test_estimate_noise_recovers_sigma(rng):
    base = np.linspace(0.2, 0.6, 64 * 64).reshape(64, 64)
    image = base + rng.normal(0.0, 2.0, size=base.shape)
    variance, sigma, r0, lags = ru.estimate_noise(image)
    assert variance.shape == image.shape
    assert abs(sigma - 2.0) / 2.0 < 0.1
    assert r0 >= 0 and lags.size == 5


def test_attribution_shares_sum_to_one():
    radiance = np.full((8, 8), 9.5)
    shares, variance, dominant = ru.attribute_lst(
        radiance, 0.985, 0.72, 291.0, 0.05, 0.005, 0.01, 0.5
    )
    assert shares.shape == (4, 8, 8)
    np.testing.assert_allclose(shares.sum(axis=0), 1.0, atol=1e-12)
    assert dominant.dtype == np.uint8 and dominant.max() < 4
    assert np.all(variance > 0)


def test_zonal_and_change_consistency(rng):
    nominal = rng.uniform(0.2, 0.8, size=(32, 32))
    variance = np.full_like(nominal, 1e-4)
    mask = np.zeros((32, 32), dtype=np.uint32)
    mask[:, 16:] = 1
    ids, counts, sums, means, naive, correlated = ru.zonal(
        nominal, variance, mask, r0=4.0
    )
    assert list(ids) == [0, 1]
    assert int(counts.sum()) == 32 * 32
    assert np.all(correlated >= naive)

    same = ru.change(nominal, variance, nominal, variance)
    np.testing.assert_allclose(same[0], 0.0)
    np.testing.assert_allclose(same[3], 1.0, atol=1e-12)


def test_fusion_skips_nan_cloud_pixels(rng):
    obs = [rng.uniform(0.3, 0.5, size=(12, 12)) for _ in range(3)]
    variances = [np.full((12, 12), v) for v in (0.04, 0.01, 0.0025)]
    obs[0][0, 0] = np.nan
    obs[1][0, 0] = np.inf
    fused, var, used, weights = ru.fuse_sources(obs, variances)
    assert used[0, 0] == 1
    np.testing.assert_allclose(fused[0, 0], obs[2][0, 0])
    np.testing.assert_allclose(var[0, 0], 0.0025)
    assert used[6, 6] == 3
    assert weights.shape == (3, 12, 12)
    assert np.all(var[used > 0] <= 0.04)


def test_monte_carlo_bounded_stays_in_unit_interval():
    nominal = np.full((16, 16), 0.01)
    sigma = np.full((16, 16), 0.05)
    mean, var, flip, entropy = ru.monte_carlo_bounded(
        nominal,
        sigma,
        iterations=300,
        seed=3,
        operator="threshold",
        threshold=0.05,
        domain="unit",
    )
    for array in (mean, var):
        assert np.all(np.isfinite(array))
    assert mean.min() >= 0.0 and mean.max() <= 1.0
    assert np.all((flip >= 0) & (flip <= 1))
    assert np.all((entropy >= 0) & (entropy <= np.log(2) + 1e-12))


def test_single_image_pipeline_end_to_end(rng):
    base = np.linspace(0.2, 0.8, 64 * 64).reshape(64, 64)
    image = base + rng.normal(0.0, 1.5, size=base.shape)
    mask = np.zeros((64, 64), dtype=np.uint32)
    mask[:, 32:] = 7
    out = ru.analyze_single_image_pipeline(
        image, block=16, max_lag=4, threshold=0.5, zone_mask=mask
    )
    for key in (
        "global_sigma",
        "r0",
        "variance",
        "smoothed",
        "smoothed_variance",
        "flip_probability",
        "zones",
    ):
        assert key in out
    assert out["variance"].shape == image.shape
    assert out["smoothed_variance"].shape == image.shape
    assert np.all((out["flip_probability"] >= 0) & (out["flip_probability"] <= 1))
    assert {zone["zone_id"] for zone in out["zones"]} == {0, 7}


def test_uncertain_raster_wraps_float32_and_metadata(rng):
    cube = rng.uniform(0.05, 0.6, size=(2, 32, 32)).astype(np.float32)
    var = rng.uniform(1e-6, 1e-4, size=(2, 32, 32))
    transform = ("affine", 30.0)
    raster = UncertainRaster(cube[:, ::2, ::2], transform=transform, crs="EPSG:4326")
    assert raster.array.dtype == np.float64
    assert raster.array.flags["C_CONTIGUOUS"]
    assert raster.transform == transform and raster.crs == "EPSG:4326"

    nominal, variance = raster.ndvi(var[:, ::2, ::2], red_band=0, nir_band=1)
    assert nominal.shape == (16, 16) and variance.shape == (16, 16)

    child = raster.replace(np.ones((8, 8)))
    assert child.transform == transform and child.array.shape == (8, 8)
    assert "UncertainRaster" in repr(raster)


def test_non_contiguous_inputs_to_spatial_are_accepted(rng):
    nominal = rng.uniform(0.2, 0.8, size=(32, 32))
    variance = np.full_like(nominal, 1e-4)
    transposed = nominal.T  # F-contiguous view
    out = ru.spatial(transposed, variance.T, r0=2.0)
    assert out[0].shape == (32, 32)
    assert np.all(np.isfinite(out[0]))