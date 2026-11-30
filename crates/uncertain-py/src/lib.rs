//! Python bindings (`raster_uncertainty`) for the whole engine.
//!
//! Every function takes `numpy` readonly views (zero-copy) and releases the GIL
//! with [`pyo3::Python::allow_threads`] before running the numeric kernels.

// `#[pyfunction]` expands to an `Into<PyErr>` conversion that clippy 1.100
// reports as a no-op conversion to the same type; it is macro-generated code.
#![allow(clippy::useless_conversion)]

use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;
use uncertain_autodiff::{invert_lst, Dual, Planck};
use uncertain_bandmath::{ndvi_propagate, CalibrationModel, CovarianceLayout};
use uncertain_core::{execute_tiled, BoundaryPadding, CoreError};
use uncertain_mc::{run_monte_carlo, McConfig, McOp, SpectrumKind};
use uncertain_spatial::{
    ExponentialCorrelation, GaussianCorrelation, IndependentCorrelation, SpatialCorrelationModel,
    SpatialKernel, SpatialOp,
};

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
    Ok(())
}
