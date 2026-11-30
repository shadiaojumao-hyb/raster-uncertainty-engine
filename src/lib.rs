//! # raster-uncertainty-engine
//!
//! Workspace facade: anchors the cross-crate acceptance tests
//! (`tests/cross_paradigm_verify.rs`) and the criterion benchmarks
//! (`benches/engine_bench.rs`) under a single package, so that
//! `cargo test --release` and `cargo bench` run from the workspace root.
//!
//! The five numerical kernels live in their own crates:
//!
//! | crate | role |
//! |---|---|
//! | `uncertain-core` | tiling, zero-copy halo views, `TiledUncertainKernel`, memmap streaming |
//! | `uncertain-bandmath` | fused calibration + NDVI + first-order covariance |
//! | `uncertain-autodiff` | `Dual<T, N>` forward mode and the mono-window LST inversion |
//! | `uncertain-spatial` | local correlation models and `SMatrix<f64, M, M>` contraction |
//! | `uncertain-mc` | FFT random fields, Welford/Chan streaming Monte-Carlo |
//! | `uncertain-py` | PyO3/rust-numpy bindings (`raster_uncertainty`, cdylib) |

/// Workspace version, shared by every member crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
