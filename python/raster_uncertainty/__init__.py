"""Spatial uncertainty analysis for raster and remote-sensing workloads.

The numeric kernels live in the Rust extension :mod:`raster_uncertainty._core`.
This package re-exports every function unchanged and adds
:class:`UncertainRaster`, a small convenience wrapper that normalises input
arrays (``float32`` -> ``float64``, C-contiguous) and carries GeoTIFF metadata
(affine transform, CRS, nodata) through a processing chain.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import numpy.typing as npt

from ._core import (
    analyze_single_image_pipeline,
    attribute_lst,
    calibrate,
    change,
    estimate_noise,
    fuse_sources,
    lst,
    monte_carlo,
    monte_carlo_bounded,
    ndvi,
    ndvi_full,
    spatial,
    version,
    zonal,
)

__version__ = version()

__all__ = [
    "UncertainRaster",
    "analyze_single_image_pipeline",
    "attribute_lst",
    "calibrate",
    "change",
    "estimate_noise",
    "fuse_sources",
    "lst",
    "monte_carlo",
    "monte_carlo_bounded",
    "ndvi",
    "ndvi_full",
    "spatial",
    "version",
    "zonal",
]

Array = npt.NDArray[np.float64]


def _as_f64(array: Any) -> Array:
    """Return a C-contiguous ``float64`` array (zero-copy when already so)."""
    return np.ascontiguousarray(array, dtype=np.float64)


def _as_mask(array: Any) -> npt.NDArray[np.uint32]:
    return np.ascontiguousarray(array, dtype=np.uint32)


class UncertainRaster:
    """A raster plus its geospatial metadata and uncertainty-aware methods.

    Parameters
    ----------
    data:
        2-D array of values (``float32``, ``float64`` or any numeric dtype).
    transform, crs, nodata:
        Optional rasterio-style metadata. They are only stored, never
        interpreted, so the class has no hard dependency on rasterio.

    Examples
    --------
    >>> raster = UncertainRaster(np.ones((32, 32), dtype=np.float32))
    >>> ndvi_value, ndvi_variance = raster.ndvi(variance=1e-4)
    """

    def __init__(
        self,
        data: Any,
        transform: Any | None = None,
        crs: Any | None = None,
        nodata: float | None = None,
    ) -> None:
        array = _as_f64(data)
        if array.ndim not in (2, 3):
            raise ValueError(
                f"expected a 2-D raster or a [B, H, W] cube, got shape {array.shape}"
            )
        self.array: Array = array
        self.transform = transform
        self.crs = crs
        self.nodata = nodata

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_rasterio(cls, source: Any, band: int = 1) -> "UncertainRaster":
        """Read one band from an open rasterio dataset.

        Cloud/nodata pixels are preserved as ``NaN`` so downstream fusion and
        statistics can mask them.
        """
        data = source.read(band).astype(np.float64, copy=False)
        nodata = getattr(source, "nodata", None)
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        return cls(
            data,
            transform=getattr(source, "transform", None),
            crs=getattr(source, "crs", None),
            nodata=nodata,
        )

    def to_rasterio(self, path: str, **profile: Any) -> None:
        """Write the nominal raster to disk through rasterio (optional)."""
        try:
            import rasterio
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("to_rasterio() requires the 'rasterio' package") from exc
        defaults = {
            "driver": "GTiff",
            "height": self.array.shape[0],
            "width": self.array.shape[1],
            "count": 1,
            "dtype": "float64",
            "transform": self.transform,
            "crs": self.crs,
        }
        defaults.update(profile)
        with rasterio.open(path, "w", **defaults) as dst:
            dst.write(self.array, 1)

    def replace(self, data: Any) -> "UncertainRaster":
        """A new raster with the same metadata and different values."""
        return UncertainRaster(data, self.transform, self.crs, self.nodata)

    # --------------------------------------------------------- propagation
    def ndvi(self, variance: Any, **kwargs: Any) -> tuple[Array, Array]:
        """NDVI and its variance from a ``[B, H, W]`` DN cube."""
        if self.array.ndim != 3:
            raise ValueError("ndvi() needs a [B, H, W] cube, not a single band")
        bands = self.array.shape[0]
        calibration = {
            "gain": np.ones(bands),
            "offset": np.zeros(bands),
            "gain_std": np.zeros(bands),
            "offset_std": np.zeros(bands),
        }
        calibration.update(kwargs)
        return ndvi(
            self.array,
            _as_f64(variance),
            calibration["gain"],
            calibration["offset"],
            calibration["gain_std"],
            calibration["offset_std"],
            kwargs.get("red_band", 0),
            kwargs.get("nir_band", 1),
        )

    def lst(self, **kwargs: Any) -> tuple[Array, Array]:
        """Mono-window LST retrieval for this raster used as radiance."""
        return lst(_as_f64(self.array), **kwargs)

    def spatial(
        self, variance: Any, r0: float = 2.0, **kwargs: Any
    ) -> tuple[Array, Array]:
        """Spatial-correlation propagation (Gaussian / Sobel / slope)."""
        return spatial(_as_f64(self.array), _as_f64(variance), r0=r0, **kwargs)

    def monte_carlo(self, sigma: Any, **kwargs: Any) -> tuple[Array, Array, Array, Array]:
        """Streaming Monte-Carlo propagation; ``sigma`` is a standard deviation."""
        return monte_carlo(_as_f64(self.array), _as_f64(sigma), **kwargs)

    # ----------------------------------------------------------- analytics
    def estimate_noise(self, **kwargs: Any) -> tuple[Array, float, float, Array]:
        """Blind noise variance, global sigma, correlation range and correlogram."""
        return estimate_noise(self.array, **kwargs)

    def zonal(self, variance: Any, zone_mask: Any, **kwargs: Any) -> tuple:
        """Zonal statistics with spatially correlated uncertainty."""
        return zonal(
            self.array,
            _as_f64(variance),
            _as_mask(zone_mask),
            **kwargs,
        )

    def change(
        self,
        other: "UncertainRaster",
        variance: Any,
        other_variance: Any,
        rho12: float = 0.0,
        threshold: float = 0.0,
    ) -> tuple:
        """Bi-temporal change significance between this and ``other``."""
        return change(
            self.array,
            _as_f64(variance),
            other.array,
            _as_f64(other_variance),
            rho12=rho12,
            threshold=threshold,
        )

    def pipeline(self, **kwargs: Any) -> dict[str, Any]:
        """One-click noise estimation -> propagation -> zonal analysis."""
        mask = kwargs.pop("zone_mask", None)
        if mask is not None:
            mask = _as_mask(mask)
        return analyze_single_image_pipeline(self.array, zone_mask=mask, **kwargs)

    def fuse(self, others: Iterable["UncertainRaster"], variances: Sequence[Any]):
        """Precision-weighted fusion of this raster with ``others``."""
        rasters = [self, *others]
        return fuse_sources(
            [_as_f64(r.array) for r in rasters],
            [_as_f64(v) for v in variances],
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"UncertainRaster(shape={self.array.shape}, dtype={self.array.dtype}, "
            f"crs={self.crs!r})"
        )