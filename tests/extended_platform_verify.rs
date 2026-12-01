//! Extended platform acceptance suite.
//!
//! Each test exercises a capability added on top of the original propagation
//! engine, using only the public crate APIs.

use ndarray::{Array2, Array3, ArrayView2};
use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use uncertain_attribution::{attribute, share_conservation_error, AttributionCovariance};
use uncertain_autodiff::{invert_lst, Dual, Planck};
use uncertain_estimator::{estimate, immerkaer_sigma, EstimatorConfig};
use uncertain_fusion::fuse;
use uncertain_mc::{run_monte_carlo_bounded, BoundedDomain, BoundedSampler, McConfig, McOp};
use uncertain_spatial::GaussianCorrelation;
use uncertain_zonal::{zonal_variance, zonal_variance_bruteforce};

fn gaussian(rng: &mut Xoshiro256PlusPlus) -> f64 {
    let u1 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
    let u2 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// 1. Blind noise estimation: inject known sigma = 3.5, recover within 3%.
#[test]
fn blind_noise_estimation_within_three_percent() {
    let (h, w) = (128, 128);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
    let clean = Array2::from_shape_fn((h, w), |(y, x)| {
        12.0 + 0.03 * y as f64 + (0.2 * x as f64).sin()
    });
    let noisy = clean.mapv(|v| v + 3.5 * gaussian(&mut rng));

    let direct = immerkaer_sigma(noisy.view());
    let rel = (direct - 3.5).abs() / 3.5;
    assert!(rel < 0.03, "Immerkaer sigma {direct}, relative error {rel}");

    let result = estimate(
        noisy.view(),
        EstimatorConfig {
            block: 32,
            max_lag: 5,
            flat_fraction: 0.05,
        },
    )
    .unwrap();
    let rel_full = (result.global_sigma - 3.5).abs() / 3.5;
    assert!(
        rel_full < 0.03,
        "estimate() sigma {}, relative error {rel_full}",
        result.global_sigma
    );
    assert!(result.r0.is_finite() && result.r0 >= 0.0);
    assert!(result.variance.iter().all(|v| v.is_finite() && *v > 0.0));
}

/// 2. Attribution conservation: per-pixel shares sum to 1 to 1e-12.
#[test]
fn variance_attribution_shares_conserve_unity() {
    let (h, w) = (16, 16);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
    let radiance = Array2::from_shape_fn((h, w), |_| 9.0 + 0.6 * rng.gen::<f64>());
    let eps = 0.985;
    let tau = 0.72;
    let ta = 291.0;
    let sigmas = [0.05, 0.005, 0.01, 0.5];

    let p = Planck::new(11.0);
    let stack = Array3::from_shape_fn((4, h, w), |(i, y, x)| match i {
        0 => radiance[[y, x]],
        1 => eps,
        2 => tau,
        _ => ta,
    });
    let views: Vec<ArrayView2<f64>> = (0..4)
        .map(|i| stack.slice(ndarray::s![i, .., ..]))
        .collect();
    let covariance = Array3::from_shape_fn((4, h, w), |(i, _, _)| sigmas[i] * sigmas[i]);
    let result = attribute::<4, _>(
        &views,
        AttributionCovariance::Diagonal(covariance.view()),
        |input: &[Dual<f64, 4>]| invert_lst(input[0], input[1], input[2], input[3], &p),
    )
    .unwrap();

    let (err, y, x) = share_conservation_error(result.shares.view());
    assert!(err < 1e-12, "share sum error {err} at ({y},{x})");
    // The variance must agree with the dual-number quadratic form.
    let input: [Dual<f64, 4>; 4] = std::array::from_fn(|i| Dual::variable(stack[[i, 5, 5]], i));
    let g = invert_lst(input[0], input[1], input[2], input[3], &p).eps;
    let expected: f64 = (0..4).map(|i| g[i] * g[i] * sigmas[i] * sigmas[i]).sum();
    let got = result.variance[[5, 5]];
    assert!(
        (got - expected).abs() / expected.abs() < 1e-12,
        "variance {got} vs {expected}"
    );
    assert!(result.dominant.iter().all(|d| (*d as usize) < 4));
}

/// 3. FFT zonal variance matches the O(M^2) pairwise oracle.
#[test]
fn fft_zonal_variance_matches_bruteforce() {
    let (h, w) = (64, 64);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let variance = Array2::from_shape_fn((h, w), |_| 1.0e-4 * rng.gen::<f64>());
    let nominal = Array2::from_shape_fn((h, w), |_| 20.0 + rng.gen::<f64>());
    // Four irregular polygons.
    let mask = Array2::from_shape_fn((h, w), |(y, x)| {
        let fy = y as f64 / h as f64;
        let fx = x as f64 / w as f64;
        if fy < 0.5 {
            if fx < 0.5 + 0.15 * (6.0 * fy).sin() {
                1
            } else {
                2
            }
        } else if fx < 0.4 + 0.2 * fy {
            3
        } else {
            4
        }
    });
    let model = GaussianCorrelation { r0: 6.0 };
    let fast = zonal_variance(nominal.view(), variance.view(), mask.view(), &model).unwrap();
    let slow = zonal_variance_bruteforce(variance.view(), mask.view(), &model).unwrap();
    assert_eq!(fast.zones.len(), 4);
    for zone in &fast.zones {
        let expected = slow
            .iter()
            .find(|(id, _)| *id == zone.zone_id)
            .map(|(_, v)| *v)
            .unwrap();
        let got = zone.correlated_std * zone.correlated_std;
        assert!(
            (got - expected).abs() < 1e-9,
            "zone {}: FFT {got} vs brute {expected}",
            zone.zone_id
        );
        assert!(
            zone.correlated_std > zone.naive_std,
            "zone {}: correlation must inflate the std ({} vs {})",
            zone.zone_id,
            zone.correlated_std,
            zone.naive_std
        );
    }
}

/// 4. Fusion reduces variance and degrades gracefully under cloud masks.
#[test]
fn fusion_is_precision_optimal_and_cloud_aware() {
    let (h, w) = (24, 24);
    let base = Array2::from_shape_fn((h, w), |(y, x)| 0.4 + 0.01 * (y + x) as f64);
    let mut a = base.clone();
    let mut b = base.clone();
    let c = base.clone();
    // NaN cloud in source A, infinity cloud in source B.
    for y in 0..6 {
        for x in 0..6 {
            a[[y, x]] = f64::NAN;
            b[[y, x]] = f64::INFINITY;
        }
    }
    let va = Array2::from_elem((h, w), 0.04);
    let vb = Array2::from_elem((h, w), 0.01);
    let vc = Array2::from_elem((h, w), 0.0025);
    let fused = fuse(
        &[a.view(), b.view(), c.view()],
        &[va.view(), vb.view(), vc.view()],
    )
    .unwrap();

    // Every fused variance is at most the precision-weighted combination and
    // never exceeds the best *available* single source.
    for y in 0..h {
        for x in 0..w {
            let mut precision = 0.0;
            let mut best = f64::INFINITY;
            for (obs, var) in [(&a, &va), (&b, &vb), (&c, &vc)] {
                let v = var[[y, x]];
                if obs[[y, x]].is_finite() && v > 0.0 {
                    precision += 1.0 / v;
                    best = best.min(v);
                }
            }
            assert!((fused.variance[[y, x]] - 1.0 / precision).abs() < 1e-14);
            assert!(fused.variance[[y, x]] <= best + 1e-15);
        }
    }
    // Clouded corner falls back to the only valid source (C).
    assert_eq!(fused.sources_used[[0, 0]], 1);
    assert!((fused.fused[[0, 0]] - c[[0, 0]]).abs() < 1e-15);
    assert!((fused.variance[[0, 0]] - 0.0025).abs() < 1e-15);
    // Clear pixel uses all three.
    assert_eq!(fused.sources_used[[12, 12]], 3);
}

/// 5. Physical bounds: every sample and summary stays inside [0, 1].
#[test]
fn bounded_monte_carlo_never_leaves_unit_interval() {
    let nominal = Array2::from_elem((32, 32), 0.01);
    let sigma = Array2::from_elem((32, 32), 0.05);
    let cfg = McConfig {
        iterations: 500,
        seed: 2026,
        range: 2.0,
        spectrum: uncertain_mc::SpectrumKind::Gaussian,
    };
    let sampler = BoundedSampler::new(
        nominal.view(),
        sigma.view(),
        BoundedDomain::UnitInterval,
        &cfg,
    )
    .unwrap();
    for k in 0..cfg.iterations {
        let sample = sampler.sample(k);
        assert!(
            sample.iter().all(|v| *v >= 0.0 && *v <= 1.0),
            "sample {k} escaped [0,1]"
        );
    }
    let stats = run_monte_carlo_bounded(
        nominal.view(),
        sigma.view(),
        McOp::HardThreshold { threshold: 0.05 },
        &cfg,
        BoundedDomain::UnitInterval,
    )
    .unwrap();
    assert!(stats.mean.iter().all(|v| *v >= 0.0 && *v <= 1.0));
    assert!(stats.variance.iter().all(|v| *v >= 0.0 && v.is_finite()));
    assert!(stats.flip_rate.iter().all(|v| *v >= 0.0 && *v <= 1.0));
}
