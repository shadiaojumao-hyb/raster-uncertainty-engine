//! Band-math uncertainty kernel.
//!
//! Fused, single-pass evaluation of
//!
//! ```text
//! DN --(linear radiometric calibration)--> x --(NDVI)--> y
//! ```
//!
//! together with first-order covariance propagation
//! `sigma_y^2 = g^T Sigma_x g`, where
//!
//! `Sigma_x = diag(gain) Sigma_DN diag(gain) + diag(DN^2 var_gain + var_offset)`
//!
//! No intermediate per-pixel uncertainty array is allocated: the calibrated
//! covariance, the NDVI gradient and the quadratic form are evaluated inside a
//! single `ndarray::Zip` traversal.

use ndarray::{Array2, Array3, ArrayView3, ArrayView4, Axis, Zip};
use uncertain_core::{CoreError, Result};

/// Per-band radiometric calibration `x_b = gain_b * DN_b + offset_b` together
/// with the (independent) uncertainty of the calibration coefficients
/// themselves.
#[derive(Clone, Debug)]
pub struct CalibrationModel {
    /// Multiplicative coefficient per band.
    pub gain: Vec<f64>,
    /// Additive coefficient per band.
    pub offset: Vec<f64>,
    /// Standard deviation of `gain` per band.
    pub gain_std: Vec<f64>,
    /// Standard deviation of `offset` per band.
    pub offset_std: Vec<f64>,
    /// Index of the red band used by NDVI.
    pub red_band: usize,
    /// Index of the near-infrared band used by NDVI.
    pub nir_band: usize,
}

impl CalibrationModel {
    /// Unit calibration with zero coefficient uncertainty.
    pub fn identity(bands: usize, red_band: usize, nir_band: usize) -> Self {
        Self {
            gain: vec![1.0; bands],
            offset: vec![0.0; bands],
            gain_std: vec![0.0; bands],
            offset_std: vec![0.0; bands],
            red_band,
            nir_band,
        }
    }

    /// Build a model from per-band vectors.
    pub fn new(
        gain: Vec<f64>,
        offset: Vec<f64>,
        gain_std: Vec<f64>,
        offset_std: Vec<f64>,
        red_band: usize,
        nir_band: usize,
    ) -> Result<Self> {
        let model = Self {
            gain,
            offset,
            gain_std,
            offset_std,
            red_band,
            nir_band,
        };
        model.validate()?;
        Ok(model)
    }

    /// Check internal consistency.
    pub fn validate(&self) -> Result<()> {
        let b = self.gain.len();
        if b == 0
            || self.offset.len() != b
            || self.gain_std.len() != b
            || self.offset_std.len() != b
        {
            return Err(CoreError::ShapeMismatch {
                expected: format!("{b} calibration entries per vector"),
                got: format!(
                    "gain={}, offset={}, gain_std={}, offset_std={}",
                    self.gain.len(),
                    self.offset.len(),
                    self.gain_std.len(),
                    self.offset_std.len()
                ),
            });
        }
        if self.red_band >= b || self.nir_band >= b || self.red_band == self.nir_band {
            return Err(CoreError::ShapeMismatch {
                expected: format!("distinct band indices < {b}"),
                got: format!("red={}, nir={}", self.red_band, self.nir_band),
            });
        }
        Ok(())
    }

    /// Number of bands.
    #[inline]
    pub fn bands(&self) -> usize {
        self.gain.len()
    }
}

/// Input covariance layout for multi-band stacks.
#[derive(Clone, Copy)]
pub enum CovarianceLayout<'a> {
    /// Independent per-band variance, shape `[B, H, W]`.
    Diagonal(ArrayView3<'a, f64>),
    /// Full per-pixel band covariance, shape `[B, B, H, W]`.
    Full(ArrayView4<'a, f64>),
}

impl CovarianceLayout<'_> {
    /// Number of bands described by the layout.
    pub fn bands(&self) -> usize {
        match self {
            CovarianceLayout::Diagonal(v) => v.shape()[0],
            CovarianceLayout::Full(v) => v.shape()[0],
        }
    }

    fn check(&self, bands: usize, h: usize, w: usize) -> Result<()> {
        let ok = match self {
            CovarianceLayout::Diagonal(v) => v.shape() == [bands, h, w],
            CovarianceLayout::Full(v) => v.shape() == [bands, bands, h, w],
        };
        if ok {
            Ok(())
        } else {
            let got = match self {
                CovarianceLayout::Diagonal(v) => {
                    format!("[{},{},{}]", v.shape()[0], v.shape()[1], v.shape()[2])
                }
                CovarianceLayout::Full(v) => format!(
                    "[{},{},{},{}]",
                    v.shape()[0],
                    v.shape()[1],
                    v.shape()[2],
                    v.shape()[3]
                ),
            };
            Err(CoreError::ShapeMismatch {
                expected: format!("covariance for B={bands}, H={h}, W={w}"),
                got,
            })
        }
    }
}

/// NDVI value and variance for a single calibrated pixel.
///
/// `var_red` / `var_nir` are calibrated-scale variances and `cov_rn` their
/// covariance.
#[inline]
pub fn ndvi_point(red: f64, nir: f64, var_red: f64, var_nir: f64, cov_rn: f64) -> (f64, f64) {
    let denom = red + nir;
    if denom.abs() < 1.0e-12 {
        return (0.0, 0.0);
    }
    let val = (nir - red) / denom;
    let jr = -2.0 * nir / (denom * denom);
    let jn = 2.0 * red / (denom * denom);
    let vv = jr * jr * var_red + 2.0 * jr * jn * cov_rn + jn * jn * var_nir;
    (val, vv.max(0.0))
}

/// Fused calibration + NDVI + first-order propagation.
///
/// Returns `(ndvi, ndvi_variance)`, both `[H, W]`. One traversal, no temporary
/// uncertainty arrays.
pub fn ndvi_propagate(
    dn: ArrayView3<f64>,
    covariance: CovarianceLayout<'_>,
    cal: &CalibrationModel,
) -> Result<(Array2<f64>, Array2<f64>)> {
    cal.validate()?;
    let (bands, h, w) = dn.dim();
    if bands != cal.bands() {
        return Err(CoreError::ShapeMismatch {
            expected: format!("{} DN bands", cal.bands()),
            got: format!("{bands}"),
        });
    }
    covariance.check(bands, h, w)?;

    let r = cal.red_band;
    let n = cal.nir_band;
    let g_r = cal.gain[r];
    let g_n = cal.gain[n];
    let o_r = cal.offset[r];
    let o_n = cal.offset[n];
    let vg_r = cal.gain_std[r] * cal.gain_std[r];
    let vg_n = cal.gain_std[n] * cal.gain_std[n];
    let vo_r = cal.offset_std[r] * cal.offset_std[r];
    let vo_n = cal.offset_std[n] * cal.offset_std[n];

    let mut ndvi = Array2::<f64>::zeros((h, w));
    let mut var = Array2::<f64>::zeros((h, w));

    match covariance {
        CovarianceLayout::Diagonal(var_dn) => {
            let dr_view = dn.index_axis(Axis(0), r);
            let dn_view = dn.index_axis(Axis(0), n);
            let vr_view = var_dn.index_axis(Axis(0), r);
            let vn_view = var_dn.index_axis(Axis(0), n);
            Zip::from(&mut ndvi)
                .and(&mut var)
                .and(&dr_view)
                .and(&dn_view)
                .and(&vr_view)
                .and(&vn_view)
                .par_for_each(|out, out_v, dr, dnr, vr, vn| {
                    let xr = g_r * dr + o_r;
                    let xn = g_n * dnr + o_n;
                    // Fold coefficient uncertainty into the calibrated variance.
                    let cr = g_r * g_r * vr + dr * dr * vg_r + vo_r;
                    let cn = g_n * g_n * vn + dnr * dnr * vg_n + vo_n;
                    let (val, vv) = ndvi_point(xr, xn, cr, cn, 0.0);
                    *out = val;
                    *out_v = vv;
                });
        }
        CovarianceLayout::Full(cov) => {
            // Random-access full covariance: still one pass, no temporaries.
            Zip::indexed(&mut ndvi)
                .and(&mut var)
                .par_for_each(|(x, y), out, out_v| {
                    let dr = dn[[r, x, y]];
                    let dnr = dn[[n, x, y]];
                    let xr = g_r * dr + o_r;
                    let xn = g_n * dnr + o_n;
                    let cr = g_r * g_r * cov[[r, r, x, y]] + dr * dr * vg_r + vo_r;
                    let cn = g_n * g_n * cov[[n, n, x, y]] + dnr * dnr * vg_n + vo_n;
                    let crn = g_r * g_n * cov[[r, n, x, y]];
                    let (val, vv) = ndvi_point(xr, xn, cr, cn, crn);
                    *out = val;
                    *out_v = vv;
                });
        }
    }

    Ok((ndvi, var))
}

/// Linear radiometric calibration with diagonal uncertainty.
///
/// Returns `(nominal [B,H,W], variance [B,H,W])`. The variance includes both the
/// propagated DN variance and the gain/offset coefficient uncertainty.
pub fn calibrate(
    dn: ArrayView3<f64>,
    variance: ArrayView3<f64>,
    cal: &CalibrationModel,
) -> Result<(Array3<f64>, Array3<f64>)> {
    cal.validate()?;
    let (b, h, w) = dn.dim();
    if b != cal.bands() || variance.dim() != (b, h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("[{}, {h}, {w}]", cal.bands()),
            got: format!("dn {:?}, var {:?}", dn.dim(), variance.dim()),
        });
    }
    let mut nom = Array3::<f64>::zeros((b, h, w));
    let mut var = Array3::<f64>::zeros((b, h, w));
    for band in 0..b {
        let gain = cal.gain[band];
        let offset = cal.offset[band];
        let vg = cal.gain_std[band] * cal.gain_std[band];
        let vo = cal.offset_std[band] * cal.offset_std[band];
        let dn_b = dn.index_axis(Axis(0), band);
        let v_b = variance.index_axis(Axis(0), band);
        let mut nom_b = nom.index_axis_mut(Axis(0), band);
        let mut var_b = var.index_axis_mut(Axis(0), band);
        Zip::from(&mut nom_b)
            .and(&mut var_b)
            .and(&dn_b)
            .and(&v_b)
            .par_for_each(|n, v, d, vd| {
                *n = gain * d + offset;
                *v = gain * gain * vd + d * d * vg + vo;
            });
    }
    Ok((nom, var))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn ndvi_matches_closed_form() {
        let red = 0.2;
        let nir = 0.6;
        let (v, var) = ndvi_point(red, nir, 1e-6, 4e-6, 0.0);
        assert!((v - 0.5).abs() < 1e-15);
        let jr = -2.0 * nir / (red + nir).powi(2);
        let jn = 2.0 * red / (red + nir).powi(2);
        let expected = jr * jr * 1e-6 + jn * jn * 4e-6;
        assert!((var - expected).abs() < 1e-18);
    }

    #[test]
    fn fused_pipeline_matches_pointwise() {
        let dn = Array3::from_shape_fn((2, 4, 5), |(b, y, x)| {
            0.1 + 0.05 * b as f64 + 0.01 * (y * 5 + x) as f64
        });
        let var = Array3::from_shape_fn((2, 4, 5), |(b, _, _)| 1e-4 * (b + 1) as f64);
        let cal = CalibrationModel::identity(2, 0, 1);
        let (ndvi, v) =
            ndvi_propagate(dn.view(), CovarianceLayout::Diagonal(var.view()), &cal).unwrap();
        for y in 0..4 {
            for x in 0..5 {
                let expected = (dn[[1, y, x]] - dn[[0, y, x]]) / (dn[[1, y, x]] + dn[[0, y, x]]);
                assert!((ndvi[[y, x]] - expected).abs() < 1e-15);
                let (_, vv) = ndvi_point(
                    dn[[0, y, x]],
                    dn[[1, y, x]],
                    var[[0, y, x]],
                    var[[1, y, x]],
                    0.0,
                );
                assert!((v[[y, x]] - vv).abs() < 1e-18);
            }
        }
    }

    #[test]
    fn calibration_errors_are_included() {
        let dn = Array3::from_elem((2, 1, 1), 1.0);
        let var = Array3::from_elem((2, 1, 1), 0.0);
        let cal = CalibrationModel::new(
            vec![2.0, 2.0],
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.5, 0.5],
            0,
            1,
        )
        .unwrap();
        let (_, v) =
            ndvi_propagate(dn.view(), CovarianceLayout::Diagonal(var.view()), &cal).unwrap();
        // red = nir = 2.0 -> NDVI 0, gradients (-1/4, +1/4);
        // per-band calibrated var = 1^2*0.01 + 0.5^2 = 0.26
        let expected = 0.0625 * 0.26 + 0.0625 * 0.26;
        assert!((v[[0, 0]] - expected).abs() < 1e-14);
    }

    #[test]
    fn full_covariance_matches_diagonal_when_uncorrelated() {
        let dn = Array3::from_shape_fn((2, 3, 3), |(b, y, x)| {
            0.2 + 0.1 * b as f64 + 0.01 * (y + x) as f64
        });
        let var = Array3::from_shape_fn((2, 3, 3), |(_, y, x)| 1e-4 * (1 + y + x) as f64);
        let mut full = ArrayView4::from_shape((2, 2, 3, 3), &[0.0; 36])
            .unwrap()
            .to_owned();
        for y in 0..3 {
            for x in 0..3 {
                full[[0, 0, y, x]] = var[[0, y, x]];
                full[[1, 1, y, x]] = var[[1, y, x]];
            }
        }
        let cal = CalibrationModel::identity(2, 0, 1);
        let (_, vd) =
            ndvi_propagate(dn.view(), CovarianceLayout::Diagonal(var.view()), &cal).unwrap();
        let (_, vf) = ndvi_propagate(dn.view(), CovarianceLayout::Full(full.view()), &cal).unwrap();
        for y in 0..3 {
            for x in 0..3 {
                assert!((vd[[y, x]] - vf[[y, x]]).abs() < 1e-15);
            }
        }
    }
}
