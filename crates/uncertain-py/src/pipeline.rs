//! One-click single-image analysis pipeline.

use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::Bound;
use uncertain_core::{execute_tiled, BoundaryPadding, CoreError};
use uncertain_estimator::{estimate, EstimatorConfig};
use uncertain_spatial::{GaussianCorrelation, SpatialKernel, SpatialOp};
use uncertain_temporal::erf;
use uncertain_zonal::zonal_variance;

use crate::py_err;

/// One-click single-image workflow.
///
/// `image` is the only required input. The pipeline
/// 1. estimates the noise variance and correlation range from that image,
/// 2. propagates it through a 3x3 Gaussian filter with spatial correlation,
/// 3. optionally computes `P(filtered > threshold)` and zonal totals.
///
/// Returns a dict with `global_sigma`, `r0`, `variance`, `smoothed`,
/// `smoothed_variance`, `flip_probability` and `zones`.
#[pyfunction]
#[pyo3(signature = (image, block=32, max_lag=5, flat_fraction=0.05, threshold=None, zone_mask=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_single_image_pipeline<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    block: usize,
    max_lag: usize,
    flat_fraction: f64,
    threshold: Option<f64>,
    zone_mask: Option<PyReadonlyArray2<'py, u32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let image = image.as_array();
    let mask_owned = zone_mask.as_ref().map(|m| m.as_array().to_owned());
    let computed = py
        .allow_threads(|| {
            let est = estimate(
                image,
                EstimatorConfig {
                    block,
                    max_lag,
                    flat_fraction,
                },
            )?;
            let (h, w) = image.dim();
            let model = GaussianCorrelation { r0: est.r0 };
            let kernel = SpatialKernel::<_, 3, 9>::new(model, SpatialOp::Gaussian);
            let (smoothed, smoothed_variance, _) = execute_tiled(
                &kernel,
                image,
                est.variance.view(),
                BoundaryPadding::Reflect,
            )?;
            let flip = threshold.map(|t| {
                let mut p = ndarray::Array2::<f64>::zeros((h, w));
                let sqrt2 = std::f64::consts::SQRT_2;
                for y in 0..h {
                    for x in 0..w {
                        let var = smoothed_variance[[y, x]].max(0.0);
                        let sigma = var.sqrt();
                        p[[y, x]] = if sigma > 0.0 {
                            0.5 * (1.0 - erf((t - smoothed[[y, x]]) / (sigma * sqrt2)))
                        } else if smoothed[[y, x]] > t {
                            1.0
                        } else {
                            0.0
                        };
                    }
                }
                p
            });
            let mask = mask_owned
                .clone()
                .unwrap_or_else(|| ndarray::Array2::<u32>::zeros((h, w)));
            if mask.dim() != (h, w) {
                return Err(CoreError::ShapeMismatch {
                    expected: format!("zone mask [{h}, {w}]"),
                    got: format!("{:?}", mask.dim()),
                });
            }
            let zones = zonal_variance(
                smoothed.view(),
                smoothed_variance.view(),
                mask.view(),
                &model,
            )?;
            Ok::<_, CoreError>((est, smoothed, smoothed_variance, flip, zones))
        })
        .map_err(py_err)?;
    let (est, smoothed, smoothed_variance, flip, zones) = computed;
    let dict = PyDict::new_bound(py);
    dict.set_item("global_sigma", est.global_sigma)?;
    dict.set_item("r0", est.r0)?;
    dict.set_item("variance", est.variance.into_pyarray_bound(py))?;
    dict.set_item("smoothed", smoothed.into_pyarray_bound(py))?;
    dict.set_item(
        "smoothed_variance",
        smoothed_variance.into_pyarray_bound(py),
    )?;
    match flip {
        Some(p) => dict.set_item("flip_probability", p.into_pyarray_bound(py))?,
        None => dict.set_item("flip_probability", py.None())?,
    }
    let zone_list = PyList::empty_bound(py);
    for zone in zones.zones {
        let item = PyDict::new_bound(py);
        item.set_item("zone_id", zone.zone_id)?;
        item.set_item("pixel_count", zone.pixel_count)?;
        item.set_item("zone_sum", zone.zone_sum)?;
        item.set_item("zone_mean", zone.zone_mean)?;
        item.set_item("naive_std", zone.naive_std)?;
        item.set_item("correlated_std", zone.correlated_std)?;
        zone_list.append(item)?;
    }
    dict.set_item("zones", zone_list)?;
    Ok(dict)
}
