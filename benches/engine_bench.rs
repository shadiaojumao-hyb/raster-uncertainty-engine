//! Multi-core throughput and memory benchmarks for the uncertainty engine.
//!
//! `cargo bench --bench engine_bench` (criterion, release profile).

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use ndarray::{Array2, Array3};
use std::hint::black_box;
use uncertain_autodiff::{invert_lst, Planck};
use uncertain_bandmath::{ndvi_propagate, CalibrationModel, CovarianceLayout};
use uncertain_core::{execute_tiled_with, BoundaryPadding};
use uncertain_mc::{run_monte_carlo, McConfig, McOp, SpectrumKind};
use uncertain_spatial::{Gaussian5, GaussianCorrelation, SpatialOp};

fn bench_bandmath(c: &mut Criterion) {
    let n = 1024usize;
    let dn = Array3::from_shape_fn((2, n, n), |(b, y, x)| {
        0.35 + 0.1 * b as f64 + 0.05 * ((y + x) as f64 * 0.001).sin()
    });
    let var = Array3::from_elem((2, n, n), 1.0e-4);
    let cal = CalibrationModel::identity(2, 0, 1);

    let mut g = c.benchmark_group("bandmath");
    g.throughput(Throughput::Elements((n * n) as u64));
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("ndvi_fused", n), |b| {
        b.iter(|| {
            let out =
                ndvi_propagate(dn.view(), CovarianceLayout::Diagonal(var.view()), &cal).unwrap();
            black_box(out);
        })
    });
    g.finish();
}

fn bench_spatial(c: &mut Criterion) {
    let n = 1024usize;
    let nominal = Array2::from_shape_fn((n, n), |(y, x)| {
        250.0 + 4.0 * (y as f64 * 0.01).sin() + 3.0 * (x as f64 * 0.013).cos()
    });
    let variance = Array2::from_elem((n, n), 0.64);
    let kernel =
        Gaussian5::<GaussianCorrelation>::new(GaussianCorrelation { r0: 2.0 }, SpatialOp::Gaussian);

    let mut g = c.benchmark_group("spatial");
    g.throughput(Throughput::Elements((n * n) as u64));
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("gaussian5x5_tiled256", n), |b| {
        b.iter(|| {
            let out = execute_tiled_with(
                &kernel,
                nominal.view(),
                variance.view(),
                256,
                BoundaryPadding::Reflect,
            )
            .unwrap();
            black_box(out);
        })
    });

    // Single-tile (no scheduler) baseline, to expose the scheduling overhead.
    g.bench_function(BenchmarkId::new("gaussian5x5_monolith", n), |b| {
        b.iter(|| {
            let out = execute_tiled_with(
                &kernel,
                nominal.view(),
                variance.view(),
                1 << 16,
                BoundaryPadding::Reflect,
            )
            .unwrap();
            black_box(out);
        })
    });
    g.finish();
}

fn bench_autodiff(c: &mut Criterion) {
    let n = 1024usize;
    let p = Planck::new(11.0);
    let mut g = c.benchmark_group("autodiff");
    g.throughput(Throughput::Elements((n * n) as u64));
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("lst_dual4", n), |b| {
        b.iter(|| {
            let mut acc = 0.0f64;
            for y in 0..n {
                for x in 0..n {
                    let l = 9.45 + 0.1 * (x as f64 * 0.001).sin() + 0.05 * (y as f64 * 0.002).cos();
                    acc += invert_lst(l, 0.985, 0.72, 291.0, &p);
                }
            }
            black_box(acc);
        })
    });
    g.finish();
}

fn bench_monte_carlo(c: &mut Criterion) {
    let n = 128usize;
    let nominal = Array2::from_shape_fn((n, n), |(y, x)| 0.5 + 0.1 * ((y + x) as f64 * 0.05).sin());
    let sigma = Array2::from_elem((n, n), 0.02);
    let cfg = McConfig {
        iterations: 64,
        seed: 42,
        range: 2.0,
        spectrum: SpectrumKind::Gaussian,
    };
    let mut g = c.benchmark_group("monte_carlo");
    g.throughput(Throughput::Elements((n * n * cfg.iterations) as u64));
    g.sample_size(10);
    g.bench_function(BenchmarkId::new("linear_64iter", n), |b| {
        b.iter(|| {
            let stats = run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap();
            black_box(stats);
        })
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_bandmath,
    bench_spatial,
    bench_autodiff,
    bench_monte_carlo
);
criterion_main!(benches);
