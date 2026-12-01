//! Variance attribution: turn a propagated output variance into a per-input
//! share map plus a dominant-source map.
//!
//! For a model `y = f(x)` with gradient `g = df/dx` and input covariance
//! `Sigma`, the delta-method variance is `g^T Sigma g`. The contribution of
//! input `i` is defined as
//!
//! ```text
//! S_i = g_i (Sigma g)_i / (g^T Sigma g),   sum_i S_i = 1.
//! ```
//!
//! Each pixel is evaluated with a stack-allocated `Dual<f64, N>`, so the exact
//! gradient is available without finite differences and without heap traffic in
//! the inner loop.

use ndarray::{Array2, Array3, ArrayView2, ArrayView3, ArrayView4};
use rayon::prelude::*;
use uncertain_autodiff::Dual;
use uncertain_core::{CoreError, Result};

/// Covariance description for [`attribute`].
#[derive(Clone, Copy)]
pub enum AttributionCovariance<'a> {
    /// Marginal variances only, shape `[N, H, W]`. Inputs are independent.
    Diagonal(ArrayView3<'a, f64>),
    /// Full local covariance, shape `[N, N, H, W]`.
    Full(ArrayView4<'a, f64>),
}

/// Result of [`attribute`].
pub struct AttributionResult {
    /// Contribution shares, shape `[N, H, W]`; sums to `1.0` per pixel.
    pub shares: Array3<f64>,
    /// Delta-method output variance, shape `[H, W]`.
    pub variance: Array2<f64>,
    /// Index of the largest share per pixel, shape `[H, W]` (`u8`).
    pub dominant: Array2<u8>,
}

/// Attribute output variance to `N` inputs with an exact forward-mode gradient.
///
/// `nominals` must contain exactly `N` rasters of equal shape. The model is
/// evaluated once per pixel with seeded dual numbers, which yields both the
/// nominal output and the gradient in one pass.
pub fn attribute<const N: usize, F>(
    nominals: &[ArrayView2<f64>],
    covariance: AttributionCovariance<'_>,
    model: F,
) -> Result<AttributionResult>
where
    F: Fn(&[Dual<f64, N>]) -> Dual<f64, N> + Sync,
{
    if N == 0 {
        return Err(CoreError::InvalidGeometry(
            "attribution needs at least one input".into(),
        ));
    }
    if N > u8::MAX as usize {
        return Err(CoreError::InvalidGeometry(
            "dominant source map supports at most 255 inputs".into(),
        ));
    }
    if nominals.len() != N {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{N} input rasters"),
            got: format!("{}", nominals.len()),
        });
    }
    let (h, w) = nominals[0].dim();
    if h == 0 || w == 0 {
        return Err(CoreError::InvalidGeometry("empty raster".into()));
    }
    for raster in nominals {
        if raster.dim() != (h, w) {
            return Err(CoreError::ShapeMismatch {
                expected: format!("{h}x{w}"),
                got: format!("{:?}", raster.dim()),
            });
        }
    }
    match covariance {
        AttributionCovariance::Diagonal(v) => {
            if v.dim() != (N, h, w) {
                return Err(CoreError::ShapeMismatch {
                    expected: format!("{N}x{h}x{w} diagonal variance"),
                    got: format!("{:?}", v.dim()),
                });
            }
            if v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(CoreError::InvalidGeometry(
                    "variances must be finite and non-negative".into(),
                ));
            }
        }
        AttributionCovariance::Full(v) => {
            if v.dim() != (N, N, h, w) {
                return Err(CoreError::ShapeMismatch {
                    expected: format!("{N}x{N}x{h}x{w} covariance"),
                    got: format!("{:?}", v.dim()),
                });
            }
            if v.iter().any(|x| !x.is_finite()) {
                return Err(CoreError::InvalidGeometry(
                    "covariance entries must be finite".into(),
                ));
            }
        }
    }

    // One row at a time in parallel: each row owns its output slice, so the
    // assembly stays deterministic and allocation free in the pixel loop.
    type RowOut = (Vec<f64>, Vec<f64>, Vec<u8>);
    let rows: Vec<RowOut> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut shares = vec![0.0f64; N * w];
            let mut variance = vec![0.0f64; w];
            let mut dominant = vec![0u8; w];
            let mut grad = [0.0f64; N];
            let mut sigma_g = [0.0f64; N];
            for x in 0..w {
                let input: [Dual<f64, N>; N] =
                    std::array::from_fn(|i| Dual::variable(nominals[i][[y, x]], i));
                let out = model(&input);
                grad[..N].copy_from_slice(&out.eps[..N]);
                for i in 0..N {
                    let acc = match covariance {
                        AttributionCovariance::Diagonal(v) => v[[i, y, x]] * grad[i],
                        AttributionCovariance::Full(v) => {
                            let mut acc = 0.0;
                            for j in 0..N {
                                acc += v[[i, j, y, x]] * grad[j];
                            }
                            acc
                        }
                    };
                    sigma_g[i] = acc;
                }
                let total: f64 = (0..N).map(|i| grad[i] * sigma_g[i]).sum();
                let total = if total > 0.0 && total.is_finite() {
                    total
                } else {
                    0.0
                };
                let mut best = 0usize;
                let mut best_share = f64::NEG_INFINITY;
                for i in 0..N {
                    let s = if total > 0.0 {
                        grad[i] * sigma_g[i] / total
                    } else {
                        1.0 / N as f64
                    };
                    shares[i * w + x] = s;
                    if s > best_share {
                        best_share = s;
                        best = i;
                    }
                }
                variance[x] = total;
                dominant[x] = best as u8;
            }
            (shares, variance, dominant)
        })
        .collect();

    let mut out_shares = Array3::<f64>::zeros((N, h, w));
    let mut out_variance = Array2::<f64>::zeros((h, w));
    let mut out_dominant = Array2::<u8>::zeros((h, w));
    for (y, (shares, variance, dominant)) in rows.into_iter().enumerate() {
        for x in 0..w {
            out_variance[[y, x]] = variance[x];
            out_dominant[[y, x]] = dominant[x];
            for i in 0..N {
                out_shares[[i, y, x]] = shares[i * w + x];
            }
        }
    }
    Ok(AttributionResult {
        shares: out_shares,
        variance: out_variance,
        dominant: out_dominant,
    })
}

/// Convenience wrapper for a diagonal (independent-input) covariance.
pub fn attribute_independent<const N: usize, F>(
    nominals: &[ArrayView2<f64>],
    variances: ArrayView3<f64>,
    model: F,
) -> Result<AttributionResult>
where
    F: Fn(&[Dual<f64, N>]) -> Dual<f64, N> + Sync,
{
    attribute(nominals, AttributionCovariance::Diagonal(variances), model)
}

/// Validate that per-pixel shares sum to one and locate the worst pixel.
///
/// Returns `(max_abs_error, y, x)`. Intended for tests and QA tooling.
pub fn share_conservation_error(shares: ArrayView3<f64>) -> (f64, usize, usize) {
    let (n, h, w) = shares.dim();
    let mut worst = 0.0;
    let mut loc = (0, 0);
    for y in 0..h {
        for x in 0..w {
            let sum: f64 = (0..n).map(|i| shares[[i, y, x]]).sum();
            let err = (sum - 1.0).abs();
            if err > worst {
                worst = err;
                loc = (y, x);
            }
        }
    }
    (worst, loc.0, loc.1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::Float;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn model(x: &[Dual<f64, 4>]) -> Dual<f64, 4> {
        x[0] * x[1] + x[2].sin() + (0.5 * x[3]).exp()
    }

    struct Fixture {
        nominals: Vec<Array2<f64>>,
        variances: Array3<f64>,
        covariance: ndarray::Array4<f64>,
    }

    fn fixture(h: usize, w: usize) -> Fixture {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
        let nominals: Vec<Array2<f64>> = (0..4)
            .map(|_| Array2::from_shape_fn((h, w), |_| 0.5 + rng.gen::<f64>()))
            .collect();
        let mut variances = Array3::<f64>::zeros((4, h, w));
        let mut covariance = ndarray::Array4::<f64>::zeros((4, 4, h, w));
        for y in 0..h {
            for x in 0..w {
                let s: Vec<f64> = (0..4).map(|_| 0.01 + 0.02 * rng.gen::<f64>()).collect();
                for i in 0..4 {
                    variances[[i, y, x]] = s[i] * s[i];
                    for j in 0..4 {
                        // Strong off-diagonal terms exercise the full path.
                        let rho = if i == j { 1.0 } else { 0.3 };
                        covariance[[i, j, y, x]] = rho * s[i] * s[j];
                    }
                }
            }
        }
        Fixture {
            nominals,
            variances,
            covariance,
        }
    }

    #[test]
    fn shares_sum_to_one_exactly() {
        let f = fixture(16, 12);
        let views: Vec<_> = f.nominals.iter().map(|a| a.view()).collect();
        let result = attribute(
            &views,
            AttributionCovariance::Full(f.covariance.view()),
            model,
        )
        .unwrap();
        let (err, y, x) = share_conservation_error(result.shares.view());
        assert!(err < 1e-12, "share sum error {err} at ({y},{x})");
    }

    #[test]
    fn variance_matches_quadratic_form() {
        let f = fixture(8, 8);
        let views: Vec<_> = f.nominals.iter().map(|a| a.view()).collect();
        let result = attribute(
            &views,
            AttributionCovariance::Full(f.covariance.view()),
            model,
        )
        .unwrap();
        for y in 0..8 {
            for x in 0..8 {
                let input: [Dual<f64, 4>; 4] =
                    std::array::from_fn(|i| Dual::variable(f.nominals[i][[y, x]], i));
                let g = model(&input).eps;
                let mut expected = 0.0;
                for i in 0..4 {
                    for j in 0..4 {
                        expected += g[i] * f.covariance[[i, j, y, x]] * g[j];
                    }
                }
                let got = result.variance[[y, x]];
                let rel = (got - expected).abs() / expected.abs().max(1e-30);
                assert!(rel < 1e-12, "variance mismatch {got} vs {expected}");
                let mut best = 0;
                for i in 1..4 {
                    if result.shares[[i, y, x]] > result.shares[[best, y, x]] {
                        best = i;
                    }
                }
                assert_eq!(result.dominant[[y, x]] as usize, best);
            }
        }
    }

    #[test]
    fn diagonal_mode_matches_full_with_zero_offdiag() {
        let f = fixture(6, 9);
        let views: Vec<_> = f.nominals.iter().map(|a| a.view()).collect();
        let diag = attribute(
            &views,
            AttributionCovariance::Diagonal(f.variances.view()),
            model,
        )
        .unwrap();
        let mut full = f.covariance.clone();
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    full.slice_mut(ndarray::s![i, j, .., ..]).fill(0.0);
                }
            }
        }
        let dense = attribute(&views, AttributionCovariance::Full(full.view()), model).unwrap();
        let mut max_diff = 0.0f64;
        for (a, b) in diag.variance.iter().zip(dense.variance.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-15, "diagonal/full mismatch {max_diff}");
    }
}
