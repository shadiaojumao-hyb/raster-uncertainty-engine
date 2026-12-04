//! Python bindings (`raster_uncertainty._core`) for the whole engine.
//!
//! Every function takes `numpy` readonly views (zero-copy) and releases the GIL
//! with [`pyo3::Python::allow_threads`] before running the numeric kernels.
//!
//! The crate is split by domain:
//! - [`propagation`] — calibration, NDVI, LST, spatial filters, Monte-Carlo;
//! - [`analytics`] — blind estimation, attribution, zonal, change, fusion;
//! - [`pipeline`] — the one-click single-image workflow.

// `#[pyfunction]` expands to an `Into<PyErr>` conversion that clippy 1.100
// reports as a no-op conversion to the same type; it is macro-generated code.
#![allow(clippy::useless_conversion)]
#![allow(clippy::type_complexity)]

mod analytics;
mod pipeline;
mod propagation;

use numpy::{PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;
use uncertain_core::CoreError;
use uncertain_mc::McOp;

/// `(nominal, variance)` pair of 2-D float64 arrays.
pub(crate) type NominalVariance2<'py> =
    PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)>;
/// `(nominal, variance)` pair of 3-D float64 arrays.
pub(crate) type NominalVariance3<'py> =
    PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)>;
/// `(mean, variance, flip_rate, entropy)` Monte-Carlo outputs.
pub(crate) type MonteCarloOutput<'py> = PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)>;

pub(crate) fn py_err(e: CoreError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(crate) fn parse_mc_op(operator: &str, threshold: f64) -> PyResult<McOp> {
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

/// Unified Python module.
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(propagation::version, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::ndvi, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::ndvi_full, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::calibrate, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::lst, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::spatial, m)?)?;
    m.add_function(wrap_pyfunction!(propagation::monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::estimate_noise, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::attribute_lst, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::zonal, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::change, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::fuse_sources, m)?)?;
    m.add_function(wrap_pyfunction!(analytics::monte_carlo_bounded, m)?)?;
    m.add_function(wrap_pyfunction!(
        pipeline::analyze_single_image_pipeline,
        m
    )?)?;
    Ok(())
}
