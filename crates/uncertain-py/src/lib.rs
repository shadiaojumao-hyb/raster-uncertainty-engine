//! Python bindings (`raster_uncertainty`) for the whole engine.
//!
//! Every function takes `numpy` readonly views (zero-copy) and releases the GIL
//! with [`pyo3::Python::allow_threads`] before running the numeric kernels.

// `#[pyfunction]` expands to an `Into<PyErr>` conversion that clippy 1.100
// reports as a no-op conversion to the same type; it is macro-generated code.
#![allow(clippy::useless_conversion)]
#![allow(clippy::type_complexity)]

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3::Bound;
use uncertain_attribution::{attribute, AttributionCovariance};
use uncertain_autodiff::{invert_lst, Dual, Planck};
use uncertain_bandmath::{ndvi_propagate, CalibrationModel, CovarianceLayout};
use uncertain_core::{execute_tiled, BoundaryPadding, CoreError};
use uncertain_estimator::{estimate, EstimatorConfig};
use uncertain_fusion::fuse;
use uncertain_mc::{
    run_monte_carlo, run_monte_carlo_bounded, BoundedDomain, McConfig, McOp, SpectrumKind,
};
use uncertain_spatial::{
    ExponentialCorrelation, GaussianCorrelation, IndependentCorrelation, SpatialCorrelationModel,
    SpatialKernel, SpatialOp,
};
use uncertain_temporal::{detect_change, erf};
use uncertain_zonal::zonal_variance;

type NominalVariance2<'py> = PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)>;
type NominalVariance3<'py> = PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)>;
type MonteCarloOutput<'py> = PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)>;

fn py_err(e: CoreError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// Crate version.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Fused calibration + NDVI + first-order covariance propagation.
///
/// All per-band vectors must have `dn.shape[0]` entries.
#[pyfunction]
#[pyo3(signature = (dn, variance, gain, offset, gain_std, offset_std, red_band, nir_band))]
#[allow(clippy::too_many_arguments)]
fn ndvi<'py>(
    py: Python<'py>,
    dn: PyReadonlyArray3<'py, f64>,
    variance: PyReadonlyArray3<'py, f64>,
    gain: Vec<f64>,
    offset: Vec<f64>,
    gain_std: Vec<f64>,
    offset_std: Vec<f64>,
    red_band: usize,
    nir_band: usize,
) -> NominalVariance2<'py> {
    let cal = CalibrationModel::new(gain, offset, gain_std, offset_std, red_band, nir_band)
        .map_err(py_err)?;
    let dn = dn.as_array();
    let variance = variance.as_array();
    let (nom, var) = py
        .allow_threads(|| ndvi_propagate(dn, CovarianceLayout::Diagonal(variance), &cal))
        .map_err(py_err)?;
    Ok((nom.into_pyarray_bound(py), var.into_pyarray_bound(py)))
}

/// Fused calibration + NDVI with a full per-pixel band covariance cube
/// (`covariance` is `[B, B, H, W]`, row-major C layout).
#[pyfunction]
#[pyo3(signature = (dn, covariance, gain, offset, gain_std, offset_std, red_band, nir_band))]
#[allow(clippy::too_many_arguments)]
fn ndvi_full<'py>(
    py: Python<'py>,
    dn: PyReadonlyArray3<'py, f64>,
    covariance: PyReadonlyArray4<'py, f64>,
    gain: Vec<f64>,
    offset: Vec<f64>,
    gain_std: Vec<f64>,
    offset_std: Vec<f64>,
    red_band: usize,
    nir_band: usize,
) -> NominalVariance2<'py> {
    let cal = CalibrationModel::new(gain, offset, gain_std, offset_std, red_band, nir_band)
        .map_err(py_err)?;
    let dn = dn.as_array();
    let covariance = covariance.as_array();
    let (nom, var) = py
        .allow_threads(|| ndvi_propagate(dn, CovarianceLayout::Full(covariance), &cal))
        .map_err(py_err)?;
    Ok((nom.into_pyarray_bound(py), var.into_pyarray_bound(py)))
}

/// Linear radiometric calibration with coefficient uncertainty.
#[pyfunction]
#[pyo3(signature = (dn, variance, gain, offset, gain_std, offset_std, red_band=0, nir_band=1))]
#[allow(clippy::too_many_arguments)]
fn calibrate<'py>(
    py: Python<'py>,
    dn: PyReadonlyArray3<'py, f64>,
    variance: PyReadonlyArray3<'py, f64>,
    gain: Vec<f64>,
    offset: Vec<f64>,
    gain_std: Vec<f64>,
    offset_std: Vec<f64>,
    red_band: usize,
    nir_band: usize,
) -> NominalVariance3<'py> {
    let cal = CalibrationModel::new(gain, offset, gain_std, offset_std, red_band, nir_band)
        .map_err(py_err)?;
    let dn = dn.as_array();
    let variance = variance.as_array();
    let (nom, var) = py
        .allow_threads(|| uncertain_bandmath::calibrate(dn, variance, &cal))
        .map_err(py_err)?;
    Ok((nom.into_pyarray_bound(py), var.into_pyarray_bound(py)))
}

/// Single-window LST retrieval with forward-mode (dual number) uncertainty.
///
/// `radiance` is `[H, W]`; `eps`, `tau`, `ta` and their standard deviations are
/// scalars. Returns `(lst, variance)`.
#[pyfunction]
#[pyo3(signature = (radiance, eps, tau, ta, sigma_radiance, sigma_eps, sigma_tau, sigma_ta, lambda_um=11.0))]
#[allow(clippy::too_many_arguments)]
fn lst<'py>(
    py: Python<'py>,
    radiance: PyReadonlyArray2<'py, f64>,
    eps: f64,
    tau: f64,
    ta: f64,
    sigma_radiance: f64,
    sigma_eps: f64,
    sigma_tau: f64,
    sigma_ta: f64,
    lambda_um: f64,
) -> NominalVariance2<'py> {
    let radiance = radiance.as_array();
    let (nom, var) = py.allow_threads(|| {
        let p = Planck::new(lambda_um);
        let mut nom = ndarray::Array2::<f64>::zeros(radiance.dim());
        let mut var = ndarray::Array2::<f64>::zeros(radiance.dim());
        let sig = [sigma_radiance, sigma_eps, sigma_tau, sigma_ta];
        for ((y, x), value) in radiance.indexed_iter() {
            let duals = [
                Dual::<f64, 4>::variable(*value, 0),
                Dual::<f64, 4>::variable(eps, 1),
                Dual::<f64, 4>::variable(tau, 2),
                Dual::<f64, 4>::variable(ta, 3),
            ];
            let out = invert_lst(duals[0], duals[1], duals[2], duals[3], &p);
            nom[[y, x]] = out.val;
            var[[y, x]] = (0..4).map(|i| (out.eps[i] * sig[i]).powi(2)).sum();
        }
        (nom, var)
    });
    Ok((nom.into_pyarray_bound(py), var.into_pyarray_bound(py)))
}

enum CorrelationKind {
    Gaussian,
    Exponential,
    Independent,
}

fn parse_correlation(kind: &str, r0: f64) -> PyResult<CorrelationKind> {
    match kind.to_ascii_lowercase().as_str() {
        "gaussian" => Ok(CorrelationKind::Gaussian),
        "exponential" => Ok(CorrelationKind::Exponential),
        "independent" => Ok(CorrelationKind::Independent),
        other => Err(PyValueError::new_err(format!(
            "unknown correlation model {other:?} (expected gaussian|exponential|independent, r0={r0})"
        ))),
    }
}

fn spatial_run<'py, C: SpatialCorrelationModel>(
    py: Python<'py>,
    nominal: ndarray::ArrayView2<'_, f64>,
    variance: ndarray::ArrayView2<'_, f64>,
    model: C,
    op: SpatialOp,
    window: usize,
) -> NominalVariance2<'py> {
    let result = py.allow_threads(|| {
        if window == 5 {
            let kernel = SpatialKernel::<C, 5, 25>::new(model, op);
            execute_tiled(&kernel, nominal, variance, BoundaryPadding::Reflect)
        } else {
            let kernel = SpatialKernel::<C, 3, 9>::new(model, op);
            execute_tiled(&kernel, nominal, variance, BoundaryPadding::Reflect)
        }
    });
    let (nom, var, _report) = result.map_err(py_err)?;
    Ok((nom.into_pyarray_bound(py), var.into_pyarray_bound(py)))
}

/// Spatial-autocorrelation propagation for Gaussian smoothing / Sobel / Horn
/// slope.
#[pyfunction]
#[pyo3(signature = (nominal, variance, r0=2.0, correlation="gaussian", operator="gaussian", window=3, cellsize=30.0))]
#[allow(clippy::too_many_arguments)]
fn spatial<'py>(
    py: Python<'py>,
    nominal: PyReadonlyArray2<'py, f64>,
    variance: PyReadonlyArray2<'py, f64>,
    r0: f64,
    correlation: &str,
    operator: &str,
    window: usize,
    cellsize: f64,
) -> NominalVariance2<'py> {
    let nominal = nominal.as_array();
    let variance = variance.as_array();
    let op = match operator.to_ascii_lowercase().as_str() {
        "gaussian" => SpatialOp::Gaussian,
        "sobel" => SpatialOp::Sobel,
        "slope" => SpatialOp::HornSlope { cellsize },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown operator {other:?} (expected gaussian|sobel|slope)"
            )))
        }
    };
    if window != 3 && window != 5 {
        return Err(PyValueError::new_err(format!(
            "window must be 3 or 5, got {window}"
        )));
    }
    // Sobel and Horn slope are defined on the 3x3 first-order neighbourhood.
    if !matches!(op, SpatialOp::Gaussian) && window != 3 {
        return Err(PyValueError::new_err(
            "sobel/slope require window=3 (first-order 3x3 stencil)",
        ));
    }
    match parse_correlation(correlation, r0)? {
        CorrelationKind::Gaussian => spatial_run(
            py,
            nominal,
            variance,
            GaussianCorrelation { r0 },
            op,
            window,
        ),
        CorrelationKind::Exponential => spatial_run(
            py,
            nominal,
            variance,
            ExponentialCorrelation { r0 },
            op,
            window,
        ),
        CorrelationKind::Independent => {
            spatial_run(py, nominal, variance, IndependentCorrelation, op, window)
        }
    }
}

/// Streaming spatial Monte-Carlo propagation.
///
/// Returns `(mean, variance, flip_rate, entropy)`.
#[pyfunction]
#[pyo3(signature = (nominal, sigma, iterations=1000, seed=42, range=2.0, operator="linear", threshold=0.0))]
#[allow(clippy::too_many_arguments)]
fn monte_carlo<'py>(
    py: Python<'py>,
    nominal: PyReadonlyArray2<'py, f64>,
    sigma: PyReadonlyArray2<'py, f64>,
    iterations: usize,
    seed: u64,
    range: f64,
    operator: &str,
    threshold: f64,
) -> MonteCarloOutput<'py> {
    let op = match operator.to_ascii_lowercase().as_str() {
        "linear" => McOp::Linear,
        "threshold" => McOp::HardThreshold { threshold },
        "erode" => McOp::Erode,
        "dilate" => McOp::Dilate,
        "open" => McOp::Open,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown operator {other:?} (expected linear|threshold|erode|dilate|open)"
            )))
        }
    };
    let cfg = McConfig {
        iterations,
        seed,
        range,
        spectrum: SpectrumKind::Gaussian,
    };
    let nominal = nominal.as_array();
    let sigma = sigma.as_array();
    let stats = py
        .allow_threads(|| run_monte_carlo(nominal, sigma, op, &cfg))
        .map_err(py_err)?;
    Ok((
        stats.mean.into_pyarray_bound(py),
        stats.variance.into_pyarray_bound(py),
        stats.flip_rate.into_pyarray_bound(py),
        stats.entropy.into_pyarray_bound(py),
    ))
}

/// Single-image blind noise estimation and correlation-range retrieval.
///
/// Returns `(variance, global_sigma, r0, lag_correlations)`. `variance` is the
/// per-pixel heterogeneity map that feeds the analytic or Monte-Carlo engines.
#[pyfunction]
#[pyo3(signature = (image, block=32, max_lag=5, flat_fraction=0.05))]
fn estimate_noise<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, f64>,
    block: usize,
    max_lag: usize,
    flat_fraction: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
)> {
    let image = image.as_array();
    let cfg = EstimatorConfig {
        block,
        max_lag,
        flat_fraction,
    };
    let result = py.allow_threads(|| estimate(image, cfg)).map_err(py_err)?;
    let lags = ndarray::Array1::from_vec(result.lag_correlations);
    Ok((
        result.variance.into_pyarray_bound(py),
        result.global_sigma,
        result.r0,
        lags.into_pyarray_bound(py),
    ))
}

/// Per-pixel variance attribution for the 4-parameter mono-window LST model.
///
/// Returns `(shares [4,H,W], variance [H,W], dominant [H,W] uint8)`.
#[pyfunction]
#[pyo3(signature = (radiance, eps, tau, ta, sigma_radiance, sigma_eps, sigma_tau, sigma_ta, lambda_um=11.0))]
#[allow(clippy::too_many_arguments)]
fn attribute_lst<'py>(
    py: Python<'py>,
    radiance: PyReadonlyArray2<'py, f64>,
    eps: f64,
    tau: f64,
    ta: f64,
    sigma_radiance: f64,
    sigma_eps: f64,
    sigma_tau: f64,
    sigma_ta: f64,
    lambda_um: f64,
) -> PyResult<(
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<u8>>,
)> {
    let radiance = radiance.as_array();
    let attribution = py
        .allow_threads(|| {
            let (h, w) = radiance.dim();
            let p = Planck::new(lambda_um);
            let mut stack = ndarray::Array3::<f64>::zeros((4, h, w));
            for y in 0..h {
                for x in 0..w {
                    stack[[0, y, x]] = radiance[[y, x]];
                    stack[[1, y, x]] = eps;
                    stack[[2, y, x]] = tau;
                    stack[[3, y, x]] = ta;
                }
            }
            let views: Vec<ndarray::ArrayView2<f64>> = (0..4)
                .map(|i| stack.slice(ndarray::s![i, .., ..]))
                .collect();
            let sigmas = [sigma_radiance, sigma_eps, sigma_tau, sigma_ta];
            let covariance =
                ndarray::Array3::from_shape_fn((4, h, w), |(i, _, _)| sigmas[i] * sigmas[i]);
            attribute::<4, _>(
                &views,
                AttributionCovariance::Diagonal(covariance.view()),
                |input: &[Dual<f64, 4>]| invert_lst(input[0], input[1], input[2], input[3], &p),
            )
        })
        .map_err(py_err)?;
    Ok((
        attribution.shares.into_pyarray_bound(py),
        attribution.variance.into_pyarray_bound(py),
        attribution.dominant.into_pyarray_bound(py),
    ))
}

/// Spatially correlated zonal totals.
///
/// `zone_mask` is a `uint32` label image. Returns
/// `(zone_ids, pixel_counts, zone_sums, zone_means, naive_std, correlated_std)`.
#[pyfunction]
#[pyo3(signature = (nominal, variance, zone_mask, r0=2.0, correlation="gaussian"))]
fn zonal<'py>(
    py: Python<'py>,
    nominal: PyReadonlyArray2<'py, f64>,
    variance: PyReadonlyArray2<'py, f64>,
    zone_mask: PyReadonlyArray2<'py, u32>,
    r0: f64,
    correlation: &str,
) -> PyResult<(
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<u32>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let nominal = nominal.as_array();
    let variance = variance.as_array();
    let mask = zone_mask.as_array();
    let kind = parse_correlation(correlation, r0)?;
    let result = py.allow_threads(|| match kind {
        CorrelationKind::Gaussian => {
            zonal_variance(nominal, variance, mask, &GaussianCorrelation { r0 })
        }
        CorrelationKind::Exponential => {
            zonal_variance(nominal, variance, mask, &ExponentialCorrelation { r0 })
        }
        CorrelationKind::Independent => {
            zonal_variance(nominal, variance, mask, &IndependentCorrelation)
        }
    });
    let result = result.map_err(py_err)?;
    let mut ids = Vec::with_capacity(result.zones.len());
    let mut counts = Vec::with_capacity(result.zones.len());
    let mut sums = Vec::with_capacity(result.zones.len());
    let mut means = Vec::with_capacity(result.zones.len());
    let mut naive = Vec::with_capacity(result.zones.len());
    let mut correlated = Vec::with_capacity(result.zones.len());
    for zone in result.zones {
        ids.push(zone.zone_id);
        counts.push(zone.pixel_count as u32);
        sums.push(zone.zone_sum);
        means.push(zone.zone_mean);
        naive.push(zone.naive_std);
        correlated.push(zone.correlated_std);
    }
    Ok((
        ndarray::Array1::from_vec(ids).into_pyarray_bound(py),
        ndarray::Array1::from_vec(counts).into_pyarray_bound(py),
        ndarray::Array1::from_vec(sums).into_pyarray_bound(py),
        ndarray::Array1::from_vec(means).into_pyarray_bound(py),
        ndarray::Array1::from_vec(naive).into_pyarray_bound(py),
        ndarray::Array1::from_vec(correlated).into_pyarray_bound(py),
    ))
}

/// Bi-temporal change significance and confidence.
///
/// Returns `(delta, delta_variance, z_score, p_value, change_probability)`.
#[pyfunction]
#[pyo3(signature = (first, first_variance, second, second_variance, rho12=0.0, threshold=0.0))]
#[allow(clippy::too_many_arguments)]
fn change<'py>(
    py: Python<'py>,
    first: PyReadonlyArray2<'py, f64>,
    first_variance: PyReadonlyArray2<'py, f64>,
    second: PyReadonlyArray2<'py, f64>,
    second_variance: PyReadonlyArray2<'py, f64>,
    rho12: f64,
    threshold: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let a = first.as_array();
    let va = first_variance.as_array();
    let b = second.as_array();
    let vb = second_variance.as_array();
    let result = py
        .allow_threads(|| detect_change(a, va, b, vb, rho12, threshold))
        .map_err(py_err)?;
    Ok((
        result.delta.into_pyarray_bound(py),
        result.delta_variance.into_pyarray_bound(py),
        result.z_score.into_pyarray_bound(py),
        result.p_value.into_pyarray_bound(py),
        result.change_probability.into_pyarray_bound(py),
    ))
}

/// Precision-weighted fusion of several observations of the same quantity.
///
/// A source is skipped per pixel when its value is non-finite (NaN/Inf cloud
/// mask) or its variance is non-positive. Returns
/// `(fused, variance, sources_used uint8, weights [M,H,W])`.
#[pyfunction]
#[pyo3(signature = (observations, variances))]
fn fuse_sources<'py>(
    py: Python<'py>,
    observations: Vec<PyReadonlyArray2<'py, f64>>,
    variances: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyArray3<f64>>,
)> {
    if observations.len() != variances.len() {
        return Err(PyValueError::new_err(format!(
            "need one variance raster per observation ({} vs {})",
            observations.len(),
            variances.len()
        )));
    }
    let obs_views: Vec<ndarray::ArrayView2<f64>> =
        observations.iter().map(|a| a.as_array()).collect();
    let var_views: Vec<ndarray::ArrayView2<f64>> = variances.iter().map(|a| a.as_array()).collect();
    let result = py
        .allow_threads(|| fuse(&obs_views, &var_views))
        .map_err(py_err)?;
    Ok((
        result.fused.into_pyarray_bound(py),
        result.variance.into_pyarray_bound(py),
        result.sources_used.into_pyarray_bound(py),
        result.weights.into_pyarray_bound(py),
    ))
}

fn parse_domain(kind: &str, lower: f64, upper: f64) -> PyResult<BoundedDomain> {
    match kind.to_ascii_lowercase().as_str() {
        "unbounded" | "none" => Ok(BoundedDomain::Unbounded),
        "unit" | "unitinterval" | "unit_interval" => Ok(BoundedDomain::UnitInterval),
        "symmetric" | "symmetricunit" | "symmetric_unit" => Ok(BoundedDomain::SymmetricUnit),
        "custom" => Ok(BoundedDomain::Custom(lower, upper)),
        other => Err(PyValueError::new_err(format!(
            "unknown domain {other:?} (expected unbounded|unit|symmetric|custom)"
        ))),
    }
}

/// Monte-Carlo propagation with an optional physical domain.
#[pyfunction]
#[pyo3(signature = (nominal, sigma, iterations=1000, seed=42, range=2.0, operator="linear", threshold=0.0, domain="unbounded", lower=0.0, upper=1.0))]
#[allow(clippy::too_many_arguments)]
fn monte_carlo_bounded<'py>(
    py: Python<'py>,
    nominal: PyReadonlyArray2<'py, f64>,
    sigma: PyReadonlyArray2<'py, f64>,
    iterations: usize,
    seed: u64,
    range: f64,
    operator: &str,
    threshold: f64,
    domain: &str,
    lower: f64,
    upper: f64,
) -> MonteCarloOutput<'py> {
    let op = parse_mc_op(operator, threshold)?;
    let domain = parse_domain(domain, lower, upper)?;
    let cfg = McConfig {
        iterations,
        seed,
        range,
        spectrum: SpectrumKind::Gaussian,
    };
    let nominal = nominal.as_array();
    let sigma = sigma.as_array();
    let stats = py
        .allow_threads(|| run_monte_carlo_bounded(nominal, sigma, op, &cfg, domain))
        .map_err(py_err)?;
    Ok((
        stats.mean.into_pyarray_bound(py),
        stats.variance.into_pyarray_bound(py),
        stats.flip_rate.into_pyarray_bound(py),
        stats.entropy.into_pyarray_bound(py),
    ))
}

fn parse_mc_op(operator: &str, threshold: f64) -> PyResult<McOp> {
    match operator.to_ascii_lowercase().as_str() {
        "linear" => Ok(McOp::Linear),
        "threshold" => Ok(McOp::HardThreshold { threshold }),
        "erode" => Ok(McOp::Erode),
        "dilate" => Ok(McOp::Dilate),
        "open" => Ok(McOp::Open),
        other => Err(PyValueError::new_err(format!(
            "unknown operator {other:?} (expected linear|threshold|erode|dilate|open)"
        ))),
    }
}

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
fn analyze_single_image_pipeline<'py>(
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

/// Unified Python module.
#[pymodule]
fn raster_uncertainty(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(ndvi, m)?)?;
    m.add_function(wrap_pyfunction!(ndvi_full, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate, m)?)?;
    m.add_function(wrap_pyfunction!(lst, m)?)?;
    m.add_function(wrap_pyfunction!(spatial, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_noise, m)?)?;
    m.add_function(wrap_pyfunction!(attribute_lst, m)?)?;
    m.add_function(wrap_pyfunction!(zonal, m)?)?;
    m.add_function(wrap_pyfunction!(change, m)?)?;
    m.add_function(wrap_pyfunction!(fuse_sources, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_single_image_pipeline, m)?)?;
    Ok(())
}
