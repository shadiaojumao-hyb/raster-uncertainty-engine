//! Platform analytics: blind noise estimation, variance attribution, zonal
//! aggregation, change detection, fusion and bounded Monte-Carlo.

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Bound;
use uncertain_attribution::{attribute, AttributionCovariance};
use uncertain_autodiff::{invert_lst, Dual, Planck};
use uncertain_estimator::{estimate, EstimatorConfig};
use uncertain_fusion::fuse;
use uncertain_mc::{run_monte_carlo_bounded, BoundedDomain, McConfig, SpectrumKind};
use uncertain_spatial::{ExponentialCorrelation, GaussianCorrelation, IndependentCorrelation};
use uncertain_temporal::detect_change;
use uncertain_zonal::zonal_variance;

use crate::propagation::{parse_correlation, CorrelationKind};
use crate::{parse_mc_op, py_err, MonteCarloOutput};

/// Single-image blind noise estimation and correlation-range retrieval.
///
/// Returns `(variance, global_sigma, r0, lag_correlations)`. `variance` is the
/// per-pixel heterogeneity map that feeds the analytic or Monte-Carlo engines.
#[pyfunction]
#[pyo3(signature = (image, block=32, max_lag=5, flat_fraction=0.05))]
pub(crate) fn estimate_noise<'py>(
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
pub(crate) fn attribute_lst<'py>(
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
pub(crate) fn zonal<'py>(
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
pub(crate) fn change<'py>(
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
pub(crate) fn fuse_sources<'py>(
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
pub(crate) fn monte_carlo_bounded<'py>(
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
