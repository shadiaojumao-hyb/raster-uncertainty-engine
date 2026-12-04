# raster-uncertainty-engine

A full-stack spatial uncertainty analysis platform for raster and
remote-sensing workloads — eleven pure-Rust crates, from forward error
propagation to zero-prior blind estimation, attribution, zonal totals,
change confidence, multi-source fusion and bounded Monte-Carlo, exposed to
Python through a single zero-copy PyO3 module.

[![CI](https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![Rust](https://img.shields.io/badge/rust-stable-orange.svg)](https://www.rust-lang.org)

## Features

- **Band math** — fused radiometric calibration + NDVI + first-order
  covariance propagation in one pass, with no intermediate uncertainty arrays.
  Supports independent variance `[B, H, W]` and full covariance `[B, B, H, W]`.
- **Forward autodiff** — stack-only `Dual<T, const N: usize>`; the same generic
  mono-window LST inversion runs on `f64` for the nominal value and on
  `Dual<f64, 4>` for exact gradients and output variance.
- **Spatial correlation** — exponential, Gaussian and independent correlation
  models with a local covariance matrix assembled on the stack as
  `nalgebra::SMatrix<f64, M, M>` (`M = K²`, `K = 3` or `5`) for Gaussian
  smoothing, Sobel gradient magnitude and Horn terrain slope.
- **Streaming Monte-Carlo** — 2-D FFT random fields derived from
  `Xoshiro256PlusPlus`, Welford online statistics with Chan's parallel merge,
  and `O(H × W)` memory regardless of iteration count. Includes hard threshold,
  3×3 erode/dilate and morphological open.
- **Tiled / out-of-core engine** — zero-copy halo views for interior tiles,
  `rayon`-parallel tile execution and `memmap2` streaming for rasters larger
  than RAM.
- **Zero-prior estimation** — a single ordinary image is enough: Immerkaer
  noise sigma, a MAD-based local variance map, and an exponential
  autocorrelation fit for the correlation range `r0`.
- **Variance attribution** — exact dual-number gradients feed per-pixel
  variance shares `S_i = g_i (Σg)_i / (gᵀΣg)` and a `uint8` dominant-source map.
- **Correlated zonal totals** — `O(HW log HW)` 2-D FFT convolution replaces
  `O(M²)` pixel-pair enumeration, so a zone's true total standard deviation
  accounts for spatial correlation.
- **Change confidence** — dual-temporal `z`, two-sided `p`, and
  `P(|ΔX| > τ)` from a high-accuracy `erf` implementation.
- **Precision-weighted fusion** — inverse-variance fusion across sensors with
  automatic NaN/Inf cloud-mask handling.
- **Bounded Monte-Carlo** — logit-normal spatial fields keep every realisation
  inside `[0, 1]`, `[-1, 1]` or a custom physical interval.

## Install

### Python

Prebuilt wheels are produced by the release workflow (Windows, Linux, macOS).
Until the first PyPI release, build from source (requires a Rust toolchain):

```bash
pip install maturin
git clone https://github.com/shadiaojumao-hyb/raster-uncertainty-engine
cd raster-uncertainty-engine
maturin develop --release
```

Or build a wheel and install it:

```bash
maturin build --release --out dist
pip install dist/*.whl
```

### Rust

The crates are part of this workspace and are not published on crates.io yet;
use path dependencies for now:

```toml
[dependencies]
uncertain-core = { path = "crates/uncertain-core" }
uncertain-bandmath = { path = "crates/uncertain-bandmath" }
uncertain-autodiff = { path = "crates/uncertain-autodiff" }
uncertain-spatial = { path = "crates/uncertain-spatial" }
uncertain-mc = { path = "crates/uncertain-mc" }
uncertain-estimator = { path = "crates/uncertain-estimator" }
uncertain-attribution = { path = "crates/uncertain-attribution" }
uncertain-zonal = { path = "crates/uncertain-zonal" }
uncertain-temporal = { path = "crates/uncertain-temporal" }
uncertain-fusion = { path = "crates/uncertain-fusion" }
```

## Quick start (Python)

```python
import numpy as np
import raster_uncertainty as rue

rng = np.random.default_rng(0)
dn = np.empty((2, 512, 512), dtype=np.float64)
dn[0] = rng.uniform(0.2, 0.35, (512, 512))   # red
dn[1] = rng.uniform(0.45, 0.75, (512, 512))  # nir
dn_var = rng.uniform(1e-5, 4e-5, (2, 512, 512))

ndvi, ndvi_var = rue.ndvi(
    dn, dn_var,
    gain=[1.02, 0.98], offset=[0.01, -0.005],
    gain_std=[0.01, 0.01], offset_std=[0.002, 0.002],
    red_band=0, nir_band=1,
)
print(ndvi.shape, np.sqrt(ndvi_var).mean())
```

```python
# LST retrieval: variance comes from dual-number gradients
lst, lst_var = rue.lst(
    radiance, eps=0.985, tau=0.72, ta=291.0,
    sigma_radiance=0.095, sigma_eps=0.005, sigma_tau=0.01, sigma_ta=0.5,
)

# Spatial propagation: variance in, variance out
sm_nom, sm_var = rue.spatial(
    nominal, variance, r0=2.0,
    correlation="gaussian", operator="gaussian", window=5,
)

# Streaming Monte-Carlo: sigma in; returns mean, variance, flip rate, entropy
mean, var, flip, entropy = rue.monte_carlo(
    nominal, sigma, iterations=20_000, seed=42, range=2.0,
    operator="threshold", threshold=0.5,
)
```

```python
# Zero prior: one plain image in, the whole analysis chain out.
out = rue.analyze_single_image_pipeline(
    image,                      # [H, W] float64, nothing else required
    block=32, max_lag=5, flat_fraction=0.05,
    threshold=0.4,              # optional P(filtered > 0.4)
    zone_mask=zones,            # optional uint32 labels
)
print(out["global_sigma"], out["r0"])
print(out["smoothed"], out["smoothed_variance"])
print(out["flip_probability"])
for zone in out["zones"]:
    print(zone["zone_id"], zone["naive_std"], zone["correlated_std"])
```

```python
# Attribution, change confidence, fusion and bounded sampling.
shares, lst_var, dominant = rue.attribute_lst(
    radiance, eps=0.985, tau=0.72, ta=291.0,
    sigma_radiance=0.05, sigma_eps=0.005, sigma_tau=0.01, sigma_ta=0.5,
)
delta, dvar, z, p, p_change = rue.change(
    t1, t1_var, t2, t2_var, rho12=0.2, threshold=0.05,
)
fused, fvar, used, weights = rue.fuse_sources(
    [s2, l8, modis], [s2_var, l8_var, modis_var],
)
mean, var, flip, entropy = rue.monte_carlo_bounded(
    refl, refl_sigma, iterations=500, domain="unit",
)
```

## Quick start (Rust)

```rust
use uncertain_bandmath::{ndvi_propagate, CalibrationModel, CovarianceLayout};

let cal = CalibrationModel::identity(2, 0, 1);
let (ndvi, ndvi_var) = ndvi_propagate(
    dn.view(),                                  // Array3<f64>, [B, H, W]
    CovarianceLayout::Diagonal(sigma.view()),   // or Full(cov.view()), [B, B, H, W]
    &cal,
)?;
```

```rust
use uncertain_core::{execute_tiled_with, BoundaryPadding};
use uncertain_spatial::{Gaussian5, GaussianCorrelation, SpatialOp};

let kernel = Gaussian5::<GaussianCorrelation>::new(
    GaussianCorrelation { r0: 2.0 },
    SpatialOp::Gaussian,
);
let (nominal, variance) = execute_tiled_with(
    &kernel,
    nominal.view(),
    variance.view(),        // input variance, not sigma
    256,
    BoundaryPadding::Reflect,
)?;
```

## Python API

| Function | Returns |
|---|---|
| `ndvi(dn, variance, gain, offset, gain_std, offset_std, red_band, nir_band)` | `(ndvi, variance)` |
| `ndvi_full(dn, covariance, gain, offset, gain_std, offset_std, red_band, nir_band)` | `(ndvi, variance)`, `covariance` is `[B, B, H, W]` |
| `calibrate(dn, variance, gain, offset, gain_std, offset_std, red_band, nir_band)` | `(calibrated, variance)` per band |
| `lst(radiance, eps, tau, ta, sigma_radiance, sigma_eps, sigma_tau, sigma_ta, lambda_um=11.0)` | `(lst, variance)` |
| `spatial(nominal, variance, r0=2.0, correlation="gaussian", operator="gaussian", window=3, cellsize=30.0)` | `(nominal, variance)` |
| `monte_carlo(nominal, sigma, iterations=1000, seed=42, range=2.0, operator="linear", threshold=0.0)` | `(mean, variance, flip_rate, entropy)` |
| `monte_carlo_bounded(nominal, sigma, ..., domain="unbounded", lower=0.0, upper=1.0)` | `(mean, variance, flip_rate, entropy)`, samples stay in the domain |
| `estimate_noise(image, block=32, max_lag=5, flat_fraction=0.05)` | `(variance, global_sigma, r0, lag_correlations)` |
| `attribute_lst(radiance, eps, tau, ta, sigma_radiance, sigma_eps, sigma_tau, sigma_ta, lambda_um=11.0)` | `(shares [4,H,W], variance, dominant uint8 [H,W])` |
| `zonal(nominal, variance, zone_mask, r0=2.0, correlation="gaussian")` | `(zone_ids, pixel_counts, zone_sums, zone_means, naive_std, correlated_std)` |
| `change(first, first_variance, second, second_variance, rho12=0.0, threshold=0.0)` | `(delta, delta_variance, z_score, p_value, change_probability)` |
| `fuse_sources(observations, variances)` | `(fused, variance, sources_used uint8, weights [M,H,W])` |
| `analyze_single_image_pipeline(image, block=32, max_lag=5, flat_fraction=0.05, threshold=None, zone_mask=None)` | dict: `global_sigma, r0, variance, smoothed, smoothed_variance, flip_probability, zones` |

All array inputs are `float64`, C-contiguous NumPy arrays. They are borrowed,
not copied; the GIL is released for the duration of every kernel. `spatial`
takes a **variance** raster, while `monte_carlo` takes a **standard deviation**
raster. `operator` accepts `gaussian | sobel | slope` for `spatial` and
`linear | threshold | erode | dilate | open` for `monte_carlo`.

## Verification

`cargo test --workspace --release` — 45 tests pass, 1 `#[ignore]` stress test:

| Check | Result |
|---|---|
| Analytic vs Monte-Carlo (N = 50,000), NDVI | max per-pixel variance rel. err. `1.96e-2`; image-mean `8.5e-4`; aggregate std agrees to 3 significant digits |
| Dual vs finite differences (LST) | `2.2e-7` max rel. err. at `h = 1e-7`; `< 1e-9` with Richardson extrapolation |
| Spatial limits | `r0 → 0` → `Σwᵢ²σᵢ²`; `r0 → ∞` → std `Σwᵢσᵢ` |
| Prime-sized tiling | 1027 × 1031, tile 128 / halo 2: max abs. error exactly `0.0` |
| Thread determinism | 1 vs 8 threads: bit-identical statistics (`to_bits()`) |
| Out-of-core | 16384², 1024 tiles, halo 1, ~169 s (`-- --ignored`) |
| Blind noise (σ = 3.5 injected) | recovered relative error `< 3 %` |
| Attribution conservation (4-param LST) | `max |ΣSᵢ − 1| < 1e-12` |
| FFT zonal vs `O(M²)` oracle | 64×64, four irregular zones, absolute error `< 1e-9` |
| Three-source fusion with NaN/Inf clouds | `σ²_fused ≤ min σ²_m`, clouded pixels fall back to valid sources |
| Bounded Monte-Carlo | 500 iterations at `x̄ = 0.01, σ = 0.05`: every sample stays in `[0, 1]` |

The Monte-Carlo golden test also includes an LST pass at 0.01 % input sigma,
where the aggregate standard deviation matches the analytic result to three
significant digits; at 1 % sigma the delta-method truncation gap is ~1 % and is
covered by a wider tolerance.

## Limits

- LST is a single-window split-window-free retrieval with four uncertain inputs.
- Blind range estimation assumes an exponential autocorrelation and an
  identifiable flat subset; it returns `r0 ≈ 0` for white noise.
- Zonal totals require a `uint32` label mask; label `0` is treated as a zone
  like any other (use the mask to encode real regions).
- Delta-method variance is first order: at 1 % input sigma the second-order gap
  is ~1 %.
- Sobel and Horn slope use a 3×3 stencil; Gaussian supports 3×3 and 5×5.
- `execute_out_of_core` expects headerless little-endian `f64` rasters.
- The Python module is built per CPython version (e.g. `cp312`); an `abi3`
  wheel is not provided yet.

## Workspace

```
crates/uncertain-core      tiling, halo views, kernel trait, memmap streaming
crates/uncertain-bandmath  calibration + NDVI + covariance propagation
crates/uncertain-autodiff  Dual<T, N>, Planck/LST inversion, gradients
crates/uncertain-spatial   correlation models, local SMatrix covariance
crates/uncertain-mc        FFT fields, Welford/Chan Monte-Carlo, bounded domains
crates/uncertain-estimator single-image blind noise and range estimation
crates/uncertain-attribution variance shares and dominant-source mapping
crates/uncertain-zonal     FFT correlation-aware zonal totals
crates/uncertain-temporal  bi-temporal change significance
crates/uncertain-fusion    precision-weighted multi-source fusion
crates/uncertain-py        PyO3/rust-numpy bindings (raster_uncertainty._core)
crates/uncertain-verify    workspace acceptance suites and Criterion benches
python/raster_uncertainty  typed Python package, UncertainRaster, .pyi stubs
examples/python_demo.py           forward-kernel Python demo
examples/single_image_demo.py     zero-prior end-to-end Python demo
```

## Development

```bash
cargo fmt --all -- --check
cargo test --workspace --release
cargo test --workspace --release -- --ignored   # 16384² memmap stress
cargo bench -p uncertain-verify --bench engine_bench
python -m maturin develop --release
pytest python/tests -q
python examples/python_demo.py
python examples/single_image_demo.py
```

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE).
Contributions are accepted under the same terms.