//! Precision-weighted fusion of co-located raster observations.
//!
//! For `M` sources observing the same quantity,
//!
//! ```text
//! w_m = (1 / s_m^2) / sum_j (1 / s_j^2)
//! X   = sum_m w_m X_m
//! s^2 = 1 / sum_j (1 / s_j^2)
//! ```
//!
//! A source is treated as missing at a pixel when its value is `NaN` or
//! infinite, or when its variance is non-finite/non-positive. This covers cloud
//! masks encoded as `NaN` or `f64::INFINITY`, as well as zero-filled gaps.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use uncertain_core::{CoreError, Result};

/// Result of [`fuse`].
pub struct FusionResult {
    /// Fused nominal value (`NaN` where every source is missing).
    pub fused: Array2<f64>,
    /// Fused variance (`NaN` where every source is missing).
    pub variance: Array2<f64>,
    /// Number of valid sources that contributed to each pixel.
    pub sources_used: Array2<u8>,
    /// Per-source weights, shape `[M, H, W]` (`0` where the source is missing).
    pub weights: ndarray::Array3<f64>,
}

/// Fuse an arbitrary number of observations. `observations[m]` and
/// `variances[m]` must share one `[H, W]` shape.
pub fn fuse(
    observations: &[ArrayView2<f64>],
    variances: &[ArrayView2<f64>],
) -> Result<FusionResult> {
    if observations.is_empty() {
        return Err(CoreError::InvalidGeometry(
            "fusion needs at least one source".into(),
        ));
    }
    if observations.len() != variances.len() {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{} variance rasters", observations.len()),
            got: format!("{}", variances.len()),
        });
    }
    if observations.len() > u8::MAX as usize {
        return Err(CoreError::InvalidGeometry(
            "fusion supports at most 255 sources".into(),
        ));
    }
    let (h, w) = observations[0].dim();
    for (i, obs) in observations.iter().enumerate() {
        if obs.dim() != (h, w) || variances[i].dim() != (h, w) {
            return Err(CoreError::ShapeMismatch {
                expected: format!("{h}x{w}"),
                got: format!("source {i}: {:?} / {:?}", obs.dim(), variances[i].dim()),
            });
        }
    }

    let m = observations.len();
    type Row = (Vec<f64>, Vec<f64>, Vec<u8>, Vec<f64>);
    let rows: Vec<Row> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut fused = vec![f64::NAN; w];
            let mut variance = vec![f64::NAN; w];
            let mut used = vec![0u8; w];
            let mut weights = vec![0.0f64; m * w];
            for x in 0..w {
                let mut precision = 0.0;
                let mut weighted = 0.0;
                let mut count = 0u8;
                for i in 0..m {
                    let value = observations[i][[y, x]];
                    let var = variances[i][[y, x]];
                    if !value.is_finite() || !var.is_finite() || var <= 0.0 {
                        continue;
                    }
                    let p = 1.0 / var;
                    precision += p;
                    weighted += p * value;
                    weights[i * w + x] = p;
                    count += 1;
                }
                if precision > 0.0 {
                    fused[x] = weighted / precision;
                    variance[x] = 1.0 / precision;
                    used[x] = count;
                    for i in 0..m {
                        weights[i * w + x] /= precision;
                    }
                }
            }
            (fused, variance, used, weights)
        })
        .collect();

    let mut out = FusionResult {
        fused: Array2::<f64>::zeros((h, w)),
        variance: Array2::<f64>::zeros((h, w)),
        sources_used: Array2::<u8>::zeros((h, w)),
        weights: ndarray::Array3::<f64>::zeros((m, h, w)),
    };
    for (y, (fused, variance, used, weights)) in rows.into_iter().enumerate() {
        for x in 0..w {
            out.fused[[y, x]] = fused[x];
            out.variance[[y, x]] = variance[x];
            out.sources_used[[y, x]] = used[x];
            for i in 0..m {
                out.weights[[i, y, x]] = weights[i * w + x];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn variance_never_exceeds_best_single_source() {
        let h = 12;
        let w = 15;
        let a = Array2::from_shape_fn((h, w), |(y, x)| 100.0 + y as f64 + x as f64);
        let mut b = a.clone();
        let mut c = a.clone();
        // Inject clouds: NaN in source 0, infinity in source 1.
        for y in 0..4 {
            for x in 0..4 {
                b[[y, x]] = f64::NAN;
                c[[y, x]] = f64::INFINITY;
            }
        }
        let va = Array2::from_elem((h, w), 4.0);
        let vb = Array2::from_elem((h, w), 1.0);
        let vc = Array2::from_elem((h, w), 0.25);
        let result = fuse(
            &[a.view(), b.view(), c.view()],
            &[va.view(), vb.view(), vc.view()],
        )
        .unwrap();

        for y in 0..h {
            for x in 0..w {
                if result.sources_used[[y, x]] > 0 {
                    let mut precision = 0.0;
                    let mut best = f64::INFINITY;
                    for (obs, var) in [(&a, &va), (&b, &vb), (&c, &vc)] {
                        let value = obs[[y, x]];
                        let v = var[[y, x]];
                        if value.is_finite() && v.is_finite() && v > 0.0 {
                            precision += 1.0 / v;
                            best = best.min(v);
                        }
                    }
                    assert!(
                        (result.variance[[y, x]] - 1.0 / precision).abs() < 1e-14,
                        "variance at ({y},{x})"
                    );
                    assert!(result.variance[[y, x]] <= best + 1e-15);
                }
            }
        }
        // Clouded corner: only source 0 survives (sources 1 and 2 are masked).
        assert_eq!(result.sources_used[[0, 0]], 1);
        assert!((result.fused[[0, 0]] - a[[0, 0]]).abs() < 1e-15);
        assert!((result.variance[[0, 0]] - 4.0).abs() < 1e-15);
        // Clear pixel: all three, weights proportional to precision.
        assert_eq!(result.sources_used[[8, 8]], 3);
        assert!((result.weights[[0, 8, 8]] - (1.0 / 4.0) / (1.0 / 4.0 + 1.0 + 4.0)).abs() < 1e-15);
    }

    #[test]
    fn all_missing_yields_nan() {
        let a = Array2::from_elem((2, 2), f64::NAN);
        let v = Array2::from_elem((2, 2), 1.0);
        let result = fuse(&[a.view()], &[v.view()]).unwrap();
        assert!(result.fused.iter().all(|x| x.is_nan()));
        assert_eq!(result.sources_used[[0, 0]], 0);
    }
}
