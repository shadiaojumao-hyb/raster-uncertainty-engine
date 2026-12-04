//! Streaming, deterministic spatial Monte-Carlo propagation.
//!
//! Perturbation fields are synthesised with a 2-D FFT whose amplitude filter is
//! the square root of the power spectrum of the requested correlation model, so
//! a field with range `r0` costs `O(H W log(H W))` and only `O(H W)` memory.
//!
//! Statistics are accumulated with Welford's single-pass algorithm, and row
//! strips are combined with Chan's parallel variance merge. Every pixel's
//! update sequence is independent of the thread count, so the bit pattern of the
//! output is identical for one or many threads.

mod bounded;
mod ops;
mod random_field;
mod welford;

pub use bounded::{BoundedDomain, BoundedSampler};
pub use ops::McOp;
pub use random_field::{SpatialFieldGenerator, SpectrumKind};

use ndarray::{ArrayView2, Zip};
use rayon::prelude::*;
use uncertain_core::{CoreError, Result};

use random_field::splitmix64;
use welford::{merge_strips, summarise, Acc};

/// Number of independent row strips used for parallel accumulation. Fixed so the
/// merge order — and therefore the bit pattern — never depends on the number of
/// rayon worker threads.
const STRIP_COUNT: usize = 64;

/// Monte-Carlo configuration.
#[derive(Clone, Copy, Debug)]
pub struct McConfig {
    /// Number of realisations.
    pub iterations: usize,
    /// Master seed for the deterministic per-iteration streams.
    pub seed: u64,
    /// Correlation range in pixels.
    pub range: f64,
    /// Correlation model / spectrum shape.
    pub spectrum: SpectrumKind,
}

impl Default for McConfig {
    fn default() -> Self {
        Self {
            iterations: 1_000,
            seed: 0x5EED_1234,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        }
    }
}

/// Monte-Carlo summary rasters.
pub struct McStats {
    /// Ensemble mean.
    pub mean: ndarray::Array2<f64>,
    /// Ensemble variance (biased, `M2 / N`).
    pub variance: ndarray::Array2<f64>,
    /// Fraction of realisations whose class differs from the nominal class.
    pub flip_rate: ndarray::Array2<f64>,
    /// Binary entropy of `P(class = 1)`.
    pub entropy: ndarray::Array2<f64>,
    /// Realisations actually used.
    pub iterations: usize,
}

/// Number of strips and their row bounds for an `h`-row raster.
fn strip_bounds(h: usize) -> Vec<(usize, usize)> {
    let strips = STRIP_COUNT.min(h.max(1));
    (0..strips)
        .map(|s| {
            let y0 = s * h / strips;
            let y1 = (s + 1) * h / strips;
            (y0, y1)
        })
        .collect()
}

/// Joint Monte-Carlo propagation for an arbitrary pointwise model of several
/// independently perturbed input rasters.
///
/// Each input gets its own deterministic correlated-field stream (seeded from
/// `cfg.seed` and the input index), so the empirical variance reproduces the
/// diagonal covariance propagation of the analytic engines. Memory stays
/// `O(H W)` per input plus the per-strip accumulators.
pub fn run_monte_carlo_joint<F>(
    nominals: &[ArrayView2<f64>],
    sigmas: &[ArrayView2<f64>],
    map: F,
    cfg: &McConfig,
) -> Result<McStats>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    if nominals.is_empty() || nominals.len() != sigmas.len() {
        return Err(CoreError::InvalidGeometry(
            "joint monte-carlo needs one sigma per nominal input".into(),
        ));
    }
    let (h, w) = nominals[0].dim();
    for (n, s) in nominals.iter().zip(sigmas.iter()) {
        if n.dim() != (h, w) || s.dim() != (h, w) {
            return Err(CoreError::ShapeMismatch {
                expected: format!("input rasters [{h}, {w}]"),
                got: format!("nominal {:?}, sigma {:?}", n.dim(), s.dim()),
            });
        }
    }
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }

    let gens: Vec<SpatialFieldGenerator> = (0..nominals.len())
        .map(|i| {
            SpatialFieldGenerator::new(
                h,
                w,
                cfg.range,
                cfg.spectrum,
                cfg.seed ^ splitmix64(0xA5A5_0000 + i as u64),
            )
        })
        .collect();
    let nominal_owned: Vec<ndarray::Array2<f64>> = nominals.iter().map(|a| a.to_owned()).collect();
    let sigma_owned: Vec<ndarray::Array2<f64>> = sigmas.iter().map(|a| a.to_owned()).collect();
    let n_inputs = nominal_owned.len();
    let bounds = strip_bounds(h);
    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    for k in 0..cfg.iterations {
        let fields: Vec<ndarray::Array2<f64>> = gens.iter().map(|g| g.field(k)).collect();
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                let mut vals = vec![0.0f64; n_inputs];
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        for i in 0..n_inputs {
                            vals[i] = nominal_owned[i][[y, x]]
                                + sigma_owned[i][[y, x]] * fields[i][[y, x]];
                        }
                        let v = map(&vals);
                        acc[row + x].push(v, false, false);
                    }
                }
            });
    }

    let total = merge_strips(&bounds, &strip_accs, h, w);
    let (mean, variance, _, _) = summarise(&total, h, w, false);
    Ok(McStats {
        mean,
        variance,
        flip_rate: ndarray::Array2::<f64>::zeros((h, w)),
        entropy: ndarray::Array2::<f64>::zeros((h, w)),
        iterations: cfg.iterations,
    })
}

/// Run the Monte-Carlo engine.
pub fn run_monte_carlo(
    nominal: ArrayView2<f64>,
    sigma: ArrayView2<f64>,
    op: McOp,
    cfg: &McConfig,
) -> Result<McStats> {
    let (h, w) = nominal.dim();
    if sigma.dim() != (h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("sigma [{h}, {w}]"),
            got: format!("{:?}", sigma.dim()),
        });
    }
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }
    let gen = SpatialFieldGenerator::new(h, w, cfg.range, cfg.spectrum, cfg.seed);
    let bounds = strip_bounds(h);
    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    let nominal_owned = nominal.to_owned();
    let sigma_owned = sigma.to_owned();
    let nominal_class: ndarray::Array2<u8> = nominal_owned.mapv(|v| op.class_of(v));

    for k in 0..cfg.iterations {
        let field = gen.field(k);
        // Perturbed realisation, computed in one fused pass.
        let mut real = ndarray::Array2::<f64>::zeros((h, w));
        Zip::from(&mut real)
            .and(&nominal_owned)
            .and(&sigma_owned)
            .and(&field)
            .par_for_each(|r, n, s, z| *r = n + s * z);
        let realised = op.apply(&real);
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        let v = realised[[y, x]];
                        let class = op.class_of(v);
                        let (positive, flipped) = match op {
                            McOp::HardThreshold { .. } => {
                                (class == 1, class != nominal_class[[y, x]])
                            }
                            _ => (false, false),
                        };
                        acc[row + x].push(v, positive, flipped);
                    }
                }
            });
    }

    // Deterministic merge in strip order.
    let total = merge_strips(&bounds, &strip_accs, h, w);
    let (mean, variance, flip_rate, entropy) = summarise(&total, h, w, op.is_thresholded());
    Ok(McStats {
        mean,
        variance,
        flip_rate,
        entropy,
        iterations: cfg.iterations,
    })
}

/// Monte-Carlo propagation restricted to a physical domain.
///
/// The operator and statistics are identical to [`run_monte_carlo`]; only the
/// perturbation sampling changes (logit-normal inside [`BoundedDomain`]).
pub fn run_monte_carlo_bounded(
    nominal: ArrayView2<f64>,
    sigma: ArrayView2<f64>,
    op: McOp,
    cfg: &McConfig,
    domain: BoundedDomain,
) -> Result<McStats> {
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }
    let sampler = BoundedSampler::new(nominal, sigma, domain, cfg)?;
    let nominal_owned = nominal.to_owned();
    let (h, w) = nominal_owned.dim();
    let nominal_class: ndarray::Array2<u8> = nominal_owned.mapv(|v| op.class_of(v));

    let bounds = strip_bounds(h);
    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    for k in 0..cfg.iterations {
        let real = sampler.sample(k);
        let realised = op.apply(&real);
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        let v = realised[[y, x]];
                        let class = op.class_of(v);
                        let (positive, flipped) = match op {
                            McOp::HardThreshold { .. } => {
                                (class == 1, class != nominal_class[[y, x]])
                            }
                            _ => (false, false),
                        };
                        acc[row + x].push(v, positive, flipped);
                    }
                }
            });
    }

    let total = merge_strips(&bounds, &strip_accs, h, w);
    let (mean, variance, flip_rate, entropy) = summarise(&total, h, w, op.is_thresholded());
    Ok(McStats {
        mean,
        variance,
        flip_rate,
        entropy,
        iterations: cfg.iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn field_is_zero_mean_unit_variance() {
        let g = SpatialFieldGenerator::new(64, 64, 4.0, SpectrumKind::Gaussian, 42);
        let f = g.field(0);
        let mean = f.mean().unwrap();
        let var = f.mapv(|v| (v - mean) * (v - mean)).mean().unwrap();
        assert!(mean.abs() < 1e-12);
        assert!((var - 1.0).abs() < 1e-10);
        let f1 = g.field(0);
        assert_eq!(f, f1, "field generation must be deterministic");
        let f2 = g.field(1);
        assert_ne!(f, f2);
    }

    #[test]
    fn field_is_spatially_correlated() {
        let g = SpatialFieldGenerator::new(256, 256, 8.0, SpectrumKind::Gaussian, 7);
        let f = g.field(0);
        let mut num = 0.0;
        let mut n = 0.0;
        for y in 0..200 {
            for x in 0..200 {
                num += f[[y, x]] * f[[y, x + 8]];
                n += 1.0;
            }
        }
        let rho = num / n;
        assert!(rho > 0.25, "lag-8 correlation too low: {rho}");
    }

    #[test]
    fn linear_operator_recovers_moments() {
        let nominal = Array2::from_elem((8, 8), 2.0);
        let sigma = Array2::from_elem((8, 8), 0.5);
        let cfg = McConfig {
            iterations: 2_000,
            seed: 99,
            range: 1.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let s = run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap();
        for v in s.mean.iter() {
            assert!((v - 2.0).abs() < 0.05, "mean {v}");
        }
        for v in s.variance.iter() {
            assert!((v - 0.25).abs() < 0.05, "variance {v}");
        }
    }

    #[test]
    fn thread_count_does_not_change_bits() {
        let nominal = Array2::from_shape_fn((16, 16), |(y, x)| 10.0 + 0.1 * (y + x) as f64);
        let sigma = Array2::from_elem((16, 16), 0.01);
        let cfg = McConfig {
            iterations: 300,
            seed: 123,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap());
        let eight = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap());
        assert_eq!(
            one.mean.mapv(f64::to_bits),
            eight.mean.mapv(f64::to_bits),
            "mean differs"
        );
        assert_eq!(
            one.variance.mapv(f64::to_bits),
            eight.variance.mapv(f64::to_bits),
            "variance differs"
        );
    }

    #[test]
    fn threshold_flip_rate_and_entropy() {
        let nominal = Array2::from_elem((8, 8), 0.5);
        let sigma = Array2::from_elem((8, 8), 0.2);
        let cfg = McConfig {
            iterations: 4_000,
            seed: 5,
            range: 1.0,
            spectrum: SpectrumKind::Exponential,
        };
        let s = run_monte_carlo(
            nominal.view(),
            sigma.view(),
            McOp::HardThreshold { threshold: 0.5 },
            &cfg,
        )
        .unwrap();
        for v in s.flip_rate.iter() {
            assert!((*v - 0.5).abs() < 0.06, "flip rate {v}");
        }
        for v in s.entropy.iter() {
            assert!((*v - std::f64::consts::LN_2).abs() < 0.15, "entropy {v}");
        }
    }

    #[test]
    fn bounded_sampling_stays_inside_physical_interval() {
        let nominal = Array2::from_elem((16, 16), 0.01);
        let sigma = Array2::from_elem((16, 16), 0.05);
        let cfg = McConfig {
            iterations: 500,
            seed: 7,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let sampler = BoundedSampler::new(
            nominal.view(),
            sigma.view(),
            BoundedDomain::UnitInterval,
            &cfg,
        )
        .unwrap();
        for k in 0..500 {
            let sample = sampler.sample(k);
            for v in sample.iter() {
                assert!(*v >= 0.0 && *v <= 1.0, "realisation {k} left [0,1]: {v}");
            }
        }
        let stats = run_monte_carlo_bounded(
            nominal.view(),
            sigma.view(),
            McOp::HardThreshold { threshold: 0.05 },
            &cfg,
            BoundedDomain::UnitInterval,
        )
        .unwrap();
        for v in stats.mean.iter() {
            assert!(v.is_finite() && *v >= 0.0 && *v <= 1.0);
        }
        for v in stats.variance.iter() {
            assert!(v.is_finite() && *v >= 0.0);
        }

        // Symmetric and custom domains are honoured as well.
        let sym = BoundedSampler::new(
            Array2::from_elem((4, 4), 0.2).view(),
            Array2::from_elem((4, 4), 0.3).view(),
            BoundedDomain::SymmetricUnit,
            &cfg,
        )
        .unwrap();
        for v in sym.sample(3).iter() {
            assert!(*v >= -1.0 && *v <= 1.0);
        }
        let custom = BoundedSampler::new(
            Array2::from_elem((4, 4), 10.0).view(),
            Array2::from_elem((4, 4), 2.0).view(),
            BoundedDomain::Custom(9.0, 11.0),
            &cfg,
        )
        .unwrap();
        for v in custom.sample(4).iter() {
            assert!(*v >= 9.0 && *v <= 11.0);
        }
    }
}
