"""Type stubs for the Rust extension :mod:`raster_uncertainty._core`.

All arrays are C-contiguous ``float64`` unless stated otherwise; the extension
checks dtypes at the FFI boundary and raises ``TypeError`` for anything else.
Shapes follow the conventional ``[H, W]`` (raster), ``[B, H, W]`` (band stack)
and ``[B, B, H, W]`` (per-pixel band covariance) layouts.
"""

from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

Array1 = npt.NDArray[np.float64]
Array2 = npt.NDArray[np.float64]
Array3 = npt.NDArray[np.float64]
Array4 = npt.NDArray[np.float64]
Mask2 = npt.NDArray[np.uint32]

def version() -> str: ...
def ndvi(
    dn: Array3,
    variance: Array3,
    gain: Sequence[float],
    offset: Sequence[float],
    gain_std: Sequence[float],
    offset_std: Sequence[float],
    red_band: int,
    nir_band: int,
) -> tuple[Array2, Array2]:
    """Calibrate, compute NDVI and propagate ``[B, H, W]`` diagonal variance.

    Returns ``(ndvi, ndvi_variance)`` each ``[H, W]``.
    """

def ndvi_full(
    dn: Array3,
    covariance: Array4,
    gain: Sequence[float],
    offset: Sequence[float],
    gain_std: Sequence[float],
    offset_std: Sequence[float],
    red_band: int,
    nir_band: int,
) -> tuple[Array2, Array2]:
    """NDVI with the full per-pixel covariance ``covariance[b1, b2, y, x]``."""

def calibrate(
    dn: Array3,
    variance: Array3,
    gain: Sequence[float],
    offset: Sequence[float],
    gain_std: Sequence[float],
    offset_std: Sequence[float],
    red_band: int = 0,
    nir_band: int = 1,
) -> tuple[Array3, Array3]:
    """Linear radiometric calibration with gain/offset uncertainty."""

def lst(
    radiance: Array2,
    eps: float,
    tau: float,
    ta: float,
    sigma_radiance: float,
    sigma_eps: float,
    sigma_tau: float,
    sigma_ta: float,
    lambda_um: float = 11.0,
) -> tuple[Array2, Array2]:
    """Mono-window LST retrieval and first-order variance via dual numbers."""

def spatial(
    nominal: Array2,
    variance: Array2,
    r0: float = 2.0,
    correlation: str = "gaussian",
    operator: str = "gaussian",
    window: int = 3,
    cellsize: float = 30.0,
) -> tuple[Array2, Array2]:
    """Spatial-correlation propagation.

    ``variance`` is a **variance** raster, not a standard deviation.
    ``correlation`` is one of ``gaussian|exponential|independent``;
    ``operator`` is one of ``gaussian|sobel|slope`` (the last two require
    ``window=3``).
    """

def monte_carlo(
    nominal: Array2,
    sigma: Array2,
    iterations: int = 1000,
    seed: int = 42,
    range: float = 2.0,
    operator: str = "linear",
    threshold: float = 0.0,
) -> tuple[Array2, Array2, Array2, Array2]:
    """Streaming Monte-Carlo; ``sigma`` is a **standard deviation**.

    Returns ``(mean, variance, flip_rate, entropy)``.
    """

def estimate_noise(
    image: Array2,
    block: int = 32,
    max_lag: int = 5,
    flat_fraction: float = 0.05,
) -> tuple[Array2, float, float, Array1]:
    """Blind noise estimation from a single image.

    Returns ``(variance_map, global_sigma, r0, lag_correlations)``.
    """

def attribute_lst(
    radiance: Array2,
    eps: float,
    tau: float,
    ta: float,
    sigma_radiance: float,
    sigma_eps: float,
    sigma_tau: float,
    sigma_ta: float,
    lambda_um: float = 11.0,
) -> tuple[Array3, Array2, npt.NDArray[np.uint8]]:
    """Per-pixel variance attribution.

    Returns ``(shares[4, H, W], variance[H, W], dominant[H, W])``; shares along
    the first axis sum to one.
    """

def zonal(
    nominal: Array2,
    variance: Array2,
    zone_mask: Mask2,
    r0: float = 2.0,
    correlation: str = "gaussian",
) -> tuple[
    npt.NDArray[np.uint32],
    npt.NDArray[np.uint32],
    Array1,
    Array1,
    Array1,
    Array1,
]:
    """Spatially correlated zonal statistics.

    Returns ``(zone_ids, pixel_counts, zone_sums, zone_means, naive_std,
    correlated_std)``.
    """

def change(
    first: Array2,
    first_variance: Array2,
    second: Array2,
    second_variance: Array2,
    rho12: float = 0.0,
    threshold: float = 0.0,
) -> tuple[Array2, Array2, Array2, Array2, Array2]:
    """Bi-temporal change test.

    Returns ``(delta, delta_variance, z_score, p_value, change_probability)``.
    """

def fuse_sources(
    observations: Sequence[Array2],
    variances: Sequence[Array2],
) -> tuple[Array2, Array2, npt.NDArray[np.uint8], Array3]:
    """Precision-weighted fusion.

    Non-finite observations (NaN/Inf cloud masks) and non-positive variances
    are skipped per pixel. Returns ``(fused, variance, sources_used, weights)``
    with ``weights`` shaped ``[M, H, W]``.
    """

def monte_carlo_bounded(
    nominal: Array2,
    sigma: Array2,
    iterations: int = 1000,
    seed: int = 42,
    range: float = 2.0,
    operator: str = "linear",
    threshold: float = 0.0,
    domain: str = "unbounded",
    lower: float = 0.0,
    upper: float = 1.0,
) -> tuple[Array2, Array2, Array2, Array2]:
    """Monte-Carlo with logit-normal sampling inside a physical domain.

    ``domain`` is one of ``unbounded|unit|symmetric|custom``.
    """

def analyze_single_image_pipeline(
    image: Array2,
    block: int = 32,
    max_lag: int = 5,
    flat_fraction: float = 0.05,
    threshold: float | None = None,
    zone_mask: Mask2 | None = None,
) -> dict[str, Any]:
    """One-click noise estimation -> Gaussian propagation -> optional zonal.

    Keys: ``global_sigma``, ``r0``, ``variance``, ``smoothed``,
    ``smoothed_variance``, ``flip_probability`` (``None`` without a threshold)
    and ``zones`` (list of per-zone dicts).
    """