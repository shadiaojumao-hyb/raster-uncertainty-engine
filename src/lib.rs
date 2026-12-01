//! # raster-uncertainty-engine
//!
//! Workspace facade: anchors the cross-crate acceptance tests
//! (`tests/cross_paradigm_verify.rs`, `tests/extended_platform_verify.rs`)
//! and the criterion benchmarks
//! (`benches/engine_bench.rs`) under a single package, so that
//! `cargo test --release` and `cargo bench` run from the workspace root.
//!
//! The numerical kernels live in their own crates:
//!
//! | crate | role |
//! |---|---|
//! | `uncertain-core` | tiling, zero-copy halo views, `TiledUncertainKernel`, memmap streaming |
//! | `uncertain-bandmath` | fused calibration + NDVI + first-order covariance |
//! | `uncertain-autodiff` | `Dual<T, N>` forward mode and the mono-window LST inversion |
//! | `uncertain-spatial` | local correlation models and `SMatrix<f64, M, M>` contraction |
//! | `uncertain-mc` | FFT random fields, Welford/Chan streaming Monte-Carlo, bounded domains |
//! | `uncertain-estimator` | single-image blind noise and correlation-range estimation |
//! | `uncertain-attribution` | per-pixel variance shares and dominant-source map |
//! | `uncertain-zonal` | FFT-based correlation-aware zonal totals |
//! | `uncertain-temporal` | bi-temporal change significance (`erf`, z, p, probability) |
//! | `uncertain-fusion` | precision-weighted multi-source fusion with cloud masks |
//! | `uncertain-py` | PyO3/rust-numpy bindings (`raster_uncertainty`, cdylib) |

/// Workspace version, shared by every member crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
