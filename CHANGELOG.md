# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-01

### Added

- **`uncertain-estimator`** — zero-prior, single-image analysis:
  - parallel Immerkaer (3×3 Laplacian) global noise sigma;
  - 32×32 MAD local variance map with a global floor;
  - exponential autocorrelation fit over the flattest 5 % of blocks to recover
    the correlation range `r0`.
- **`uncertain-attribution`** — per-pixel variance attribution from exact
  dual-number gradients: shares `S_i = g_i (Σg)_i / (gᵀΣg)`, output variance,
  and a `uint8` dominant-source map. Supports diagonal and full covariance.
- **`uncertain-zonal`** — correlation-aware zonal totals via a 2-D FFT
  convolution identity (`O(HW log HW)`), including per-zone naive and
  correlated standard deviations. An `O(M²)` implementation is kept as the
  test oracle.
- **`uncertain-temporal`** — bi-temporal change significance: high-accuracy
  `erf` (Lanczos `gammaln` + incomplete gamma), delta variance with inter-date
  correlation, z-score, two-sided p-value and `P(|ΔX| > τ)`.
- **`uncertain-fusion`** — precision-weighted fusion of `M` sources with
  NaN/Inf cloud masking and per-pixel `sources_used` / weights output.
- **Bounded Monte-Carlo** in `uncertain-mc`: `BoundedDomain` for
  `[0, 1]`, `[-1, 1]` and custom intervals, with a smooth logit-normal spatial
  transform so every realisation stays physically valid.
- **Python API** (`raster_uncertainty`): `estimate_noise`,
  `attribute_lst`, `zonal`, `change`, `fuse_sources`, `monte_carlo_bounded`
  and the one-call `analyze_single_image_pipeline`.
- **`tests/extended_platform_verify.rs`** — five acceptance tests covering
  blind-noise accuracy, attribution conservation, FFT-vs-brute-force zonal
  variance, cloud-aware fusion, and physical bounds.
- `examples/single_image_demo.py` — zero-prior end-to-end demo.

### Changed

- Workspace now contains eleven crates; the Python module version is 0.2.0.
- README, facade docs and package descriptions describe the analysis platform.

### Compatibility

- No public API removed and no existing test changed; the 0.1.0 forward
  propagation kernels and signatures remain intact.
- Python: `requires-python = ">=3.8,<3.14"`, NumPy `>=1.20`; wheels for
  CPython 3.10–3.12 on Windows, Linux and macOS.

### Verification

- `cargo test --release`: **45 passed, 0 failed, 1 ignored** (16384² memmap
  stress).
- `cargo fmt --check` clean; `cargo clippy --workspace --all-targets` zero
  warnings.
- New checks: blind sigma 3.5043 vs injected 3.5 (<3 %); attribution share
  conservation max error 3.3e-16; FFT zonal vs brute force <1e-9; bounded
  500-iteration samples strictly inside `[0, 1]`.

## [0.1.0] - 2026-11-30

### Added

- Initial release: tiled/out-of-core engine, fused band math with covariance
  propagation, `Dual<T, N>` forward autodiff and mono-window LST inversion,
  spatial correlation kernels, streaming Monte-Carlo with FFT random fields,
  and the zero-copy PyO3 module.
- Cross-paradigm acceptance suite and criterion benchmarks.

[0.2.0]: https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/shadiaojumao-hyb/raster-uncertainty-engine/releases/tag/v0.1.0