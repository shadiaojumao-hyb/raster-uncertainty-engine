# raster-uncertainty-engine v0.2.0 — from propagation to an analysis platform

0.2.0 turns the forward error-propagation engine into a full-stack spatial
uncertainty analysis platform. Every new capability is pure Rust, works from a
single ordinary raster without prior error layers, and is exposed through the
same zero-copy `raster_uncertainty` Python module.

## Highlights

### Zero-prior blind estimation (`uncertain-estimator`)

- Parallel Immerkaer 3×3 Laplacian estimate of the global noise sigma.
- 32×32 MAD local variance map that mixes sensor floor noise with local
  texture heterogeneity.
- Exponential autocorrelation fit over the flattest 5 % of blocks, returning
  the correlation range `r0` and the lag-1…5 correlogram.

### Variance attribution (`uncertain-attribution`)

- Exact gradients from `Dual<f64, N>` feed
  `S_i = g_i (Σg)_i / (gᵀΣg)` per pixel, with `Σ S_i = 1`.
- Returns `[N, H, W]` shares, output variance and a `uint8` dominant-source map.
- Diagonal and full covariance layouts are supported.

### Correlation-aware zonal totals (`uncertain-zonal`)

- Uses the 2-D FFT convolution identity, `O(HW log HW)` instead of `O(M²)`
  pixel-pair enumeration.
- Reports per zone: id, pixel count, sum, mean, naive std (correlation ignored)
  and correlated std (true total uncertainty).
- A brute-force oracle is kept in-crate and checked to `< 1e-9`.

### Change confidence (`uncertain-temporal`)

- Delta variance with optional inter-date correlation:
  `σ²_Δ = σ₁² + σ₂² − 2ρσ₁σ₂`.
- High-accuracy `erf` (Lanczos `gammaln` + regularized incomplete gamma),
  z-score, two-sided p-value and `P(|ΔX| > τ)`.

### Multi-source fusion (`uncertain-fusion`)

- Precision-weighted fusion `X = ΣwₘXₘ`, `σ² = 1/Σ(1/σₘ²)`.
- NaN/Inf values and non-positive variances act as cloud masks; each pixel
  degrades gracefully to the remaining valid sources.

### Bounded Monte-Carlo (`uncertain-mc`)

- `BoundedDomain`: `Unbounded`, `UnitInterval`, `SymmetricUnit`,
  `Custom(a, b)`.
- A smooth logit-normal transform adds the correlated field in unbounded logit
  space and maps back, so reflectance never leaves `[0, 1]` and NDVI-style
  variables never leave `[-1, 1]`.

### One-call Python workflow

```python
import raster_uncertainty as ru

out = ru.analyze_single_image_pipeline(image, threshold=0.4, zone_mask=zones)
# -> global_sigma, r0, variance, smoothed, smoothed_variance,
#    flip_probability, zones (naive_std vs correlated_std)
```

New functions: `estimate_noise`, `attribute_lst`, `zonal`, `change`,
`fuse_sources`, `monte_carlo_bounded`, `analyze_single_image_pipeline`.
All inputs are `PyReadonlyArray` views and the GIL is released for every kernel.

## Verification

- `cargo test --release`: **45 passed, 0 failed, 1 ignored**.
- New acceptance suite (`tests/extended_platform_verify.rs`):
  - injected `σ = 3.5` recovered as `3.5043` (< 3 % relative error);
  - four-parameter LST attribution: `max |ΣSᵢ − 1| = 3.3e-16`;
  - 64×64 four-zone FFT variance vs brute force: `< 1e-9`, and
    `correlated_std > naive_std`;
  - three-source fusion with NaN/Inf clouds: `σ²_fused ≤ min σ²_m` and correct
    fallback;
  - 500 bounded samples at `0.01 ± 0.05`: all inside `[0, 1]`.
- `cargo fmt --check` clean, `cargo clippy --workspace --all-targets` zero
  warnings.

## Install

```bash
pip install raster_uncertainty-0.2.0-cp312-cp312-<platform>.whl
# or from source
maturin develop --release
```

Wheels are attached below for CPython 3.10, 3.11 and 3.12 on Windows, Linux and
macOS, with `SHA256SUMS`.

## Compatibility

No public API was removed and no existing test was modified. The 0.1.0 tiling,
band-math, autodiff, spatial and Monte-Carlo interfaces keep their signatures.
Python requires `numpy >= 1.20` and `python >= 3.8, < 3.14`.

## Full changelog

See [CHANGELOG.md](https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/blob/main/CHANGELOG.md).