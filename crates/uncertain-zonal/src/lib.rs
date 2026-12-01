//! Spatially correlated zonal totals.
//!
//! For a zone `Z` the variance of its total is
//!
//! ```text
//! Var(sum_{p in Z} X_p) = v^T R v = sum_p v_p (v * K_R)(p)
//! ```
//!
//! with `v = sigma * 1(zone)` and `K_R(d) = rho(d)`. The convolution is
//! evaluated with a zero-padded 2D FFT, so the cost is `O(HW log HW)` instead
//! of enumerating `O(M^2)` pixel pairs.

use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::ArrayView2;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use uncertain_core::{CoreError, Result};
use uncertain_spatial::SpatialCorrelationModel;

/// One zone's aggregate statistics.
#[derive(Clone, Debug)]
pub struct ZoneRecord {
    pub zone_id: u32,
    pub pixel_count: usize,
    /// Sum of the nominal values inside the zone.
    pub zone_sum: f64,
    /// `zone_sum / pixel_count`.
    pub zone_mean: f64,
    /// Standard deviation ignoring spatial correlation.
    pub naive_std: f64,
    /// True standard deviation with the full correlation matrix.
    pub correlated_std: f64,
}

/// Output of [`zonal_variance`].
#[derive(Clone, Debug)]
pub struct ZonalResult {
    pub zones: Vec<ZoneRecord>,
    pub width: usize,
    pub height: usize,
}

fn fft2(
    buf: &mut [Complex<f64>],
    n1: usize,
    n2: usize,
    row: &Arc<dyn Fft<f64>>,
    col: &Arc<dyn Fft<f64>>,
    column: &mut [Complex<f64>],
) {
    for y in 0..n1 {
        row.process(&mut buf[y * n2..(y + 1) * n2]);
    }
    for x in 0..n2 {
        for y in 0..n1 {
            column[y] = buf[y * n2 + x];
        }
        col.process(column);
        for y in 0..n1 {
            buf[y * n2 + x] = column[y];
        }
    }
}

/// Correlated zonal totals. `variance` holds per-pixel variances; `zone_mask`
/// holds arbitrary `u32` labels (every label is a zone).
pub fn zonal_variance<M: SpatialCorrelationModel>(
    nominal: ArrayView2<f64>,
    variance: ArrayView2<f64>,
    zone_mask: ArrayView2<u32>,
    model: &M,
) -> Result<ZonalResult> {
    let (h, w) = nominal.dim();
    if variance.dim() != (h, w) || zone_mask.dim() != (h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{h}x{w}"),
            got: format!("{:?}", variance.dim()),
        });
    }
    if h < 2 || w < 2 {
        return Err(CoreError::InvalidGeometry(
            "zonal variance needs at least a 2x2 raster".into(),
        ));
    }
    if variance.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(CoreError::InvalidGeometry(
            "variances must be finite and non-negative".into(),
        ));
    }
    if nominal.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::InvalidGeometry(
            "nominal values must be finite".into(),
        ));
    }

    let mut members: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut sums: BTreeMap<u32, f64> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            let id = zone_mask[[y, x]];
            members.entry(id).or_default().push(y * w + x);
            *sums.entry(id).or_insert(0.0) += nominal[[y, x]];
        }
    }

    // Zero-pad to at least twice the image so that circular correlation does
    // not alias across the wrap-around border.
    let n1 = (2 * h).next_power_of_two();
    let n2 = (2 * w).next_power_of_two();
    let n = n1 * n2;

    let mut planner = FftPlanner::<f64>::new();
    let fwd_row = planner.plan_fft_forward(n2);
    let fwd_col = planner.plan_fft_forward(n1);
    let inv_row = planner.plan_fft_inverse(n2);
    let inv_col = planner.plan_fft_inverse(n1);
    let mut column = vec![Complex::new(0.0, 0.0); n1.max(n2)];

    // Correlation kernel in the spatial domain, then its spectrum.
    let mut filter = vec![Complex::new(0.0, 0.0); n];
    for y in 0..n1 {
        let dy = if y <= n1 / 2 {
            y as f64
        } else {
            y as f64 - n1 as f64
        };
        for x in 0..n2 {
            let dx = if x <= n2 / 2 {
                x as f64
            } else {
                x as f64 - n2 as f64
            };
            filter[y * n2 + x] = Complex::new(model.correlation(dy.hypot(dx)), 0.0);
        }
    }
    fft2(&mut filter, n1, n2, &fwd_row, &fwd_col, &mut column);

    let mut zone_vector = vec![Complex::new(0.0, 0.0); n];
    let mut zones = Vec::with_capacity(members.len());
    let scale = 1.0 / n as f64;
    for (id, pixels) in members {
        zone_vector.fill(Complex::new(0.0, 0.0));
        let mut naive_sq = 0.0;
        for &p in &pixels {
            let y = p / w;
            let x = p % w;
            let sigma = variance[[y, x]].max(0.0).sqrt();
            zone_vector[y * n2 + x] = Complex::new(sigma, 0.0);
            naive_sq += variance[[y, x]];
        }
        fft2(&mut zone_vector, n1, n2, &fwd_row, &fwd_col, &mut column);
        for (v, f) in zone_vector.iter_mut().zip(filter.iter()) {
            *v *= *f;
        }
        fft2(&mut zone_vector, n1, n2, &inv_row, &inv_col, &mut column);
        let mut total = 0.0;
        for &p in &pixels {
            let y = p / w;
            let x = p % w;
            let sigma = variance[[y, x]].max(0.0).sqrt();
            total += sigma * zone_vector[y * n2 + x].re * scale;
        }
        let count = pixels.len();
        let sum = *sums.get(&id).unwrap_or(&0.0);
        zones.push(ZoneRecord {
            zone_id: id,
            pixel_count: count,
            zone_sum: sum,
            zone_mean: sum / count as f64,
            naive_std: naive_sq.sqrt(),
            correlated_std: total.max(0.0).sqrt(),
        });
    }
    Ok(ZonalResult {
        zones,
        width: w,
        height: h,
    })
}

/// Brute-force `O(M^2)` zonal variance, provided as a reference oracle for
/// tests and for small rasters where simplicity beats asymptotics.
pub fn zonal_variance_bruteforce<M: SpatialCorrelationModel>(
    variance: ArrayView2<f64>,
    zone_mask: ArrayView2<u32>,
    model: &M,
) -> Result<Vec<(u32, f64)>> {
    let (h, w) = variance.dim();
    if zone_mask.dim() != (h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{h}x{w}"),
            got: format!("{:?}", zone_mask.dim()),
        });
    }
    let mut ids: BTreeMap<u32, Vec<(usize, usize)>> = BTreeMap::new();
    for y in 0..h {
        for x in 0..w {
            ids.entry(zone_mask[[y, x]]).or_default().push((y, x));
        }
    }
    let mut out = Vec::with_capacity(ids.len());
    for (id, pixels) in ids {
        let mut total = 0.0;
        for &(y1, x1) in &pixels {
            let s1 = variance[[y1, x1]].max(0.0).sqrt();
            for &(y2, x2) in &pixels {
                let s2 = variance[[y2, x2]].max(0.0).sqrt();
                let dy = y1 as f64 - y2 as f64;
                let dx = x1 as f64 - x2 as f64;
                total += s1 * s2 * model.correlation(dy.hypot(dx));
            }
        }
        out.push((id, total.max(0.0)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;
    use uncertain_spatial::GaussianCorrelation;

    fn mask(h: usize, w: usize) -> Array2<u32> {
        Array2::from_shape_fn((h, w), |(y, x)| {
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
        })
    }

    #[test]
    fn fft_matches_pairwise_sum() {
        let (h, w) = (64, 64);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let variance = Array2::from_shape_fn((h, w), |_| 1.0e-4 * rng.gen::<f64>());
        let nominal = Array2::from_shape_fn((h, w), |_| 10.0 + rng.gen::<f64>());
        let zones = mask(h, w);
        let model = GaussianCorrelation { r0: 6.0 };
        let fast = zonal_variance(nominal.view(), variance.view(), zones.view(), &model).unwrap();
        let slow = zonal_variance_bruteforce(variance.view(), zones.view(), &model).unwrap();
        assert_eq!(fast.zones.len(), 4);
        for record in &fast.zones {
            let expected = slow
                .iter()
                .find(|(id, _)| *id == record.zone_id)
                .map(|(_, v)| *v)
                .unwrap();
            let got = record.correlated_std * record.correlated_std;
            let diff = (got - expected).abs();
            assert!(
                diff < 1e-9,
                "zone {}: fft {got}, brute {expected}, diff {diff}",
                record.zone_id
            );
            assert!(
                record.correlated_std > record.naive_std,
                "zone {} correlation should inflate the std",
                record.zone_id
            );
        }
    }

    #[test]
    fn independent_model_reduces_to_naive() {
        let (h, w) = (16, 16);
        let variance = Array2::from_elem((h, w), 0.25);
        let zones = mask(h, w);
        let model = uncertain_spatial::IndependentCorrelation;
        let result = zonal_variance(
            Array2::<f64>::zeros((h, w)).view(),
            variance.view(),
            zones.view(),
            &model,
        )
        .unwrap();
        for zone in result.zones {
            let expected = (zone.pixel_count as f64 * 0.25).sqrt();
            assert!((zone.correlated_std - expected).abs() < 1e-10);
        }
    }
}
