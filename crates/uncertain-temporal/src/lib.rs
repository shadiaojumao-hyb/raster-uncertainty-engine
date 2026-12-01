//! Bi-temporal change significance.
//!
//! Given two observations `(X1, s1^2)` and `(X2, s2^2)` with optional inter-date
//! error correlation `rho12`, the difference propagates as
//! `s_d^2 = s1^2 + s2^2 - 2 rho12 s1 s2`. The module reports the difference,
//! its variance, the null z-score, the two-sided p-value and the probability
//! that the true change exceeds a threshold.
//!
//! `erf` is implemented in pure Rust from the regularized incomplete gamma
//! function (series + continued fraction), accurate to roughly 1e-15.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use uncertain_core::{CoreError, Result};

const EPS: f64 = 3.0e-16;
const FPMIN: f64 = 1.0e-300;
const MAX_ITER: usize = 300;

/// Lanczos approximation of `ln Gamma(x)` (g = 7, n = 9).
fn gammaln(x: f64) -> f64 {
    const COF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection formula; not used by erf (x = 0.5), kept for completeness.
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - gammaln(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = COF[0];
    let t = x + 7.5;
    for (i, c) in COF.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Regularized lower incomplete gamma `P(a, x)`.
fn gammp(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        // Series representation.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..MAX_ITER {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        sum * (-x + a * x.ln() - gammaln(a)).exp()
    } else {
        // Continued fraction for Q(a, x) = 1 - P(a, x).
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=MAX_ITER {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        1.0 - (-x + a * x.ln() - gammaln(a)).exp() * h
    }
}

/// Error function, `erf(0) = 0`, `erf(inf) = 1`.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 0.0 {
        gammp(0.5, x * x)
    } else {
        -gammp(0.5, x * x)
    }
}

/// Standard normal CDF.
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// Standard normal survival function `1 - Phi(z)` without cancellation.
fn norm_sf(z: f64) -> f64 {
    if z < 0.0 {
        1.0 - norm_cdf(z)
    } else {
        0.5 * erfc(z / std::f64::consts::SQRT_2)
    }
}

fn erfc(x: f64) -> f64 {
    1.0 - erf(x)
}

/// Result of [`detect_change`].
pub struct ChangeResult {
    /// `X2 - X1`.
    pub delta: Array2<f64>,
    /// Propagated variance of the difference.
    pub delta_variance: Array2<f64>,
    /// Null z-score `delta / sigma_delta`.
    pub z_score: Array2<f64>,
    /// Two-sided p-value for "no change".
    pub p_value: Array2<f64>,
    /// `P(|delta| > threshold)` under the propagated Gaussian.
    pub change_probability: Array2<f64>,
}

/// Change statistics for two co-registered dates.
///
/// `rho12` is the correlation between the two dates' errors (use `0.0` for
/// independent acquisitions). `threshold` is in the units of the raster.
pub fn detect_change(
    first: ArrayView2<f64>,
    first_variance: ArrayView2<f64>,
    second: ArrayView2<f64>,
    second_variance: ArrayView2<f64>,
    rho12: f64,
    threshold: f64,
) -> Result<ChangeResult> {
    let (h, w) = first.dim();
    if first_variance.dim() != (h, w) || second.dim() != (h, w) || second_variance.dim() != (h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{h}x{w}"),
            got: format!(
                "{:?} / {:?} / {:?}",
                first_variance.dim(),
                second.dim(),
                second_variance.dim()
            ),
        });
    }
    if !(-1.0..=1.0).contains(&rho12) {
        return Err(CoreError::InvalidGeometry(
            "inter-date error correlation must lie in [-1, 1]".into(),
        ));
    }
    if threshold < 0.0 || !threshold.is_finite() {
        return Err(CoreError::InvalidGeometry(
            "change threshold must be finite and non-negative".into(),
        ));
    }
    if first_variance.iter().any(|x| !x.is_finite() || *x < 0.0)
        || second_variance.iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(CoreError::InvalidGeometry(
            "variances must be finite and non-negative".into(),
        ));
    }

    type Row = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
    let rows: Vec<Row> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut delta = vec![0.0; w];
            let mut var = vec![0.0; w];
            let mut z = vec![0.0; w];
            let mut p = vec![0.0; w];
            let mut prob = vec![0.0; w];
            for x in 0..w {
                let d = second[[y, x]] - first[[y, x]];
                let s1 = first_variance[[y, x]].max(0.0).sqrt();
                let s2 = second_variance[[y, x]].max(0.0).sqrt();
                let v = (s1 * s1 + s2 * s2 - 2.0 * rho12 * s1 * s2).max(0.0);
                let sigma = v.sqrt();
                delta[x] = d;
                var[x] = v;
                if sigma > 0.0 {
                    let zz = d / sigma;
                    z[x] = zz;
                    p[x] = 2.0 * norm_sf(zz.abs());
                    let hi = (threshold - d) / sigma;
                    let lo = (-threshold - d) / sigma;
                    prob[x] = (1.0 - (norm_cdf(hi) - norm_cdf(lo))).clamp(0.0, 1.0);
                } else {
                    z[x] = if d == 0.0 {
                        0.0
                    } else {
                        d.signum() * f64::INFINITY
                    };
                    p[x] = if d.abs() > threshold { 0.0 } else { 1.0 };
                    prob[x] = if d.abs() > threshold { 1.0 } else { 0.0 };
                }
            }
            (delta, var, z, p, prob)
        })
        .collect();

    let mut out = ChangeResult {
        delta: Array2::<f64>::zeros((h, w)),
        delta_variance: Array2::<f64>::zeros((h, w)),
        z_score: Array2::<f64>::zeros((h, w)),
        p_value: Array2::<f64>::zeros((h, w)),
        change_probability: Array2::<f64>::zeros((h, w)),
    };
    for (y, (delta, var, z, p, prob)) in rows.into_iter().enumerate() {
        for x in 0..w {
            out.delta[[y, x]] = delta[x];
            out.delta_variance[[y, x]] = var[x];
            out.z_score[[y, x]] = z[x];
            out.p_value[[y, x]] = p[x];
            out.change_probability[[y, x]] = prob[x];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn erf_matches_reference_values() {
        let cases = [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.0, 0.999_977_909_503_001_4),
            (-1.0, -0.842_700_792_949_714_9),
        ];
        for (x, expected) in cases {
            let got = erf(x);
            assert!(
                (got - expected).abs() < 1e-14,
                "erf({x}) = {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn change_probability_and_pvalue_are_consistent() {
        let first = Array2::from_elem((4, 4), 0.2);
        let second = Array2::from_elem((4, 4), 0.5);
        let var = Array2::from_elem((4, 4), 0.01);
        let result = detect_change(
            first.view(),
            var.view(),
            second.view(),
            var.view(),
            0.0,
            0.0,
        )
        .unwrap();
        let z = 0.3 / (0.02f64).sqrt();
        assert!((result.z_score[[0, 0]] - z).abs() < 1e-12);
        assert!((result.p_value[[0, 0]] - 2.0 * norm_sf(z)).abs() < 1e-15);
        // With a zero threshold, P(|d| > 0) = 1 for a nonzero difference.
        assert!((result.change_probability[[0, 0]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn correlation_reduces_difference_variance() {
        let a = Array2::from_elem((3, 3), 1.0);
        let var = Array2::from_elem((3, 3), 0.04);
        let indep = detect_change(a.view(), var.view(), a.view(), var.view(), 0.0, 0.0).unwrap();
        let corr = detect_change(a.view(), var.view(), a.view(), var.view(), 0.5, 0.0).unwrap();
        assert!((indep.delta_variance[[0, 0]] - 0.08).abs() < 1e-15);
        assert!((corr.delta_variance[[0, 0]] - 0.04).abs() < 1e-15);
    }
}
