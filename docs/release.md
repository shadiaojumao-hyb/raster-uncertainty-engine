# raster-uncertainty-engine v0.2.1 — modular kernels, typed Python, CI-enforced tests

0.2.1 is an engineering release: the numerical results, public Rust API and
public Python function signatures are unchanged, while the codebase, the Python
packaging and the test pipeline are brought up to production shape.

## Highlights

### Pure virtual workspace

- The root crate is now a virtual manifest; the placeholder `src/lib.rs` is gone.
- Acceptance suites and Criterion benchmarks live in the new
  **`uncertain-verify`** crate, so `cargo test --workspace --release` is the
  single standard entry point and `cargo bench -p uncertain-verify` the single
  benchmark entry point.
- Duplicate `docs/release-0.2.0.md` was merged into this single release file.

### Smaller, focused kernel modules

| Crate | Modules | Responsibility |
|---|---|---|
| `uncertain-mc` | `random_field` | FFT-correlated 2-D Gaussian fields, deterministic per-iteration streams |
| | `welford` | one-pass Welford moments + Chan parallel merge |
| | `ops` | threshold, 3×3 erode/dilate, open |
| | `bounded` | logit-normal physical bounds |
| `uncertain-autodiff` | `dual` | `Dual<T, N>` algebra and transcendental chain rules |
| | `models` | Planck inverse, mono-window LST, gradient driver |
| `uncertain-py` | `propagation` | NDVI, calibration, LST, spatial and Monte-Carlo bindings |
| | `analytics` | blind noise, attribution, zonal, change, fusion, bounded MC |
| | `pipeline` | one-call single-image analysis |

Each `lib.rs` keeps the original `pub use` surface, so downstream code compiles
without changes.

### Typed Python package

- The extension now builds as `raster_uncertainty._core`; the documented import
  path `import raster_uncertainty as ru` is unchanged.
- `raster_uncertainty._core.pyi` provides complete `numpy.typing` annotations
  for all 14 bound functions, including array shapes and the
  variance-vs-standard-deviation conventions.
- `UncertainRaster` wraps a 2-D raster or `[B, H, W]` cube, converts `float32`
  to `float64`, normalises memory layout, and passes `transform`, `crs` and
  `nodata` through. Optional `from_rasterio` / `to_rasterio` helpers keep CRS
  and affine metadata intact.

```python
import numpy as np
import raster_uncertainty as ru
from raster_uncertainty import UncertainRaster

cube = np.random.default_rng(0).uniform(0.05, 0.5, (3, 256, 256))
variance = np.full_like(cube, 1e-4)

scene = UncertainRaster(cube, transform=None, crs="EPSG:32633")
ndvi, ndvi_var = scene.ndvi(variance, red_band=0, nir_band=1)

report = scene.pipeline(block=32, threshold=0.4)
print(report["global_sigma"], report["r0"], report["zones"])
```

### Python and Rust tests in CI

- `python/tests/test_python_api.py`: 14 pytest cases covering non-contiguous and
  transposed views, float32 conversion through the wrapper, diagonal vs full
  covariance, LST variance against finite differences, invalid stencils,
  Monte-Carlo determinism, noise estimation, attribution conservation, zonal
  and change analysis, cloud-aware fusion, bounded sampling and the pipeline.
- `extended_platform_verify.rs` gains temporal z-score/probability boundary
  checks and correlation-range fitting at `r0 = 2, 5, 8`.
- CI runs `cargo test --workspace --release`, clippy and rustfmt, then builds
  the extension with `maturin develop --release`, runs `pytest python/tests -q`
  and the Python demo.

## Verification

- `cargo test --workspace --release`: **47 passed, 0 failed, 1 ignored**
  (the 16384² memmap stress test remains opt-in).
- `pytest python/tests -q`: **14 passed**.
- `cargo clippy --workspace --all-targets`: zero warnings.
- `cargo fmt --all --check`: clean.
- `cargo bench -p uncertain-verify --no-run`: compiles.

## Install

```bash
pip install raster_uncertainty-0.2.1-cp312-cp312-<platform>.whl
# or from source
maturin develop --release
```

Wheels are attached below for CPython 3.10, 3.11 and 3.12 on Windows, Linux and
macOS, with `SHA256SUMS`.

## Compatibility

No public API was removed or renamed. The 0.2.0 analysis platform, the 0.1.0
forward kernels and all Python signatures keep working. Python requires
`numpy >= 1.20` and `python >= 3.8, < 3.14`.

## Full changelog

See [CHANGELOG.md](https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/blob/main/CHANGELOG.md).