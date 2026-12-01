//! Single-image blind noise estimation and empirical spatial-range retrieval.
//!
//! No prior error layer is required: the engines below work on one ordinary
//! raster and recover
//!
//! 1. a global noise standard deviation with Immerkaer's Laplacian estimator,
//! 2. a spatially heterogeneous variance map from block-wise MAD statistics,
//! 3. an exponential correlation range `r0` fitted to the empirical
//!    autocorrelation of the flattest blocks in the scene.
//!
//! The three products plug directly into the analytic propagation and Monte
//! Carlo engines, so an image-only workflow becomes possible.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use uncertain_core::{CoreError, Result};

/// Configuration for [`estimate`].
#[derive(Clone, Copy, Debug)]
pub struct EstimatorConfig {
    /// Side of the square blocks used for the local noise and range statistics.
    pub block: usize,
    /// Largest lag (in pixels) used to fit the correlation range.
    pub max_lag: usize,
    /// Fraction of the flattest blocks used for the range fit.
    pub flat_fraction: f64,
}

impl Default for EstimatorConfig {
    fn default() -> Self {
        Self {
            block: 32,
            max_lag: 5,
            flat_fraction: 0.05,
        }
    }
}

/// Result of [`estimate`].
pub struct EstimatorResult {
    /// Global Immerkaer noise standard deviation.
    pub global_sigma: f64,
    /// Per-pixel variance map: global sensor floor plus local texture.
    pub variance: Array2<f64>,
    /// Fitted exponential correlation range in pixels (`0` means independent).
    pub r0: f64,
    /// Empirical autocorrelation at lags `1..=max_lag`.
    pub lag_correlations: Vec<f64>,
}

/// Immerkaer's fast global noise standard deviation.
///
/// ```text
/// sigma = sqrt(pi/2) * sum |I * K| / (6 (W-2)(H-2))
/// K = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]
/// ```
pub fn immerkaer_sigma(image: ArrayView2<f64>) -> f64 {
    let (h, w) = image.dim();
    if h < 3 || w < 3 {
        return 0.0;
    }
    // Per-row partial sums are collected in order and reduced sequentially so
    // the estimate does not depend on the rayon scheduling.
    let rows: Vec<f64> = (1..h - 1)
        .into_par_iter()
        .map(|y| {
            let mut acc = 0.0;
            for x in 1..w - 1 {
                let v = image[[y - 1, x - 1]] - 2.0 * image[[y - 1, x]] + image[[y - 1, x + 1]]
                    - 2.0 * image[[y, x - 1]]
                    + 4.0 * image[[y, x]]
                    - 2.0 * image[[y, x + 1]]
                    + image[[y + 1, x - 1]]
                    - 2.0 * image[[y + 1, x]]
                    + image[[y + 1, x + 1]];
                acc += v.abs();
            }
            acc
        })
        .collect();
    let total: f64 = rows.iter().sum();
    (std::f64::consts::PI / 2.0).sqrt() * total / (6.0 * (w - 2) as f64 * (h - 2) as f64)
}

/// Laplacian high-pass residual with clamped borders, scaled so that its
/// standard deviation equals the input noise standard deviation.
fn high_pass(image: ArrayView2<f64>) -> Array2<f64> {
    let (h, w) = image.dim();
    let mut out = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let get = |yy: usize, xx: usize| image[[yy, xx]];
            let v = get(y0, x0) - 2.0 * get(y0, x) + get(y0, x1) - 2.0 * get(y, x0)
                + 4.0 * get(y, x)
                - 2.0 * get(y, x1)
                + get(y1, x0)
                - 2.0 * get(y1, x)
                + get(y1, x1);
            // The Laplacian kernel has squared gain 36 = 6^2.
            out[[y, x]] = v / 6.0;
        }
    }
    out
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

/// Block-wise robust noise variance map.
///
/// Each block's residual MAD is converted to a Gaussian sigma with the
/// `1.4826` consistency factor. Blocks that are perfectly flat fall back to the
/// global Immerkaer floor, and estimates below a quarter of that floor are
/// raised to it so that homogeneous water/desert blocks do not claim
/// unrealistically low noise.
pub fn local_variance_map(image: ArrayView2<f64>, block: usize, global_sigma: f64) -> Array2<f64> {
    let (h, w) = image.dim();
    let residual = high_pass(image);
    let mut out = Array2::<f64>::zeros((h, w));
    let block = block.max(4);
    let floor = (0.25 * global_sigma).max(1e-9);
    let mut by = 0;
    while by < h {
        let y1 = (by + block).min(h);
        let mut bx = 0;
        while bx < w {
            let x1 = (bx + block).min(w);
            let mut values = Vec::with_capacity((y1 - by) * (x1 - bx));
            for y in by..y1 {
                for x in bx..x1 {
                    values.push(residual[[y, x]]);
                }
            }
            let center = median(&mut values);
            for v in values.iter_mut() {
                *v = (*v - center).abs();
            }
            let mad = median(&mut values);
            let sigma = if mad > 0.0 {
                (1.4826 * mad).max(floor)
            } else {
                global_sigma.max(floor)
            };
            let var = sigma * sigma;
            for y in by..y1 {
                for x in bx..x1 {
                    out[[y, x]] = var;
                }
            }
            bx += block;
        }
        by += block;
    }
    out
}

/// Empirical autocorrelation at lags `1..=max_lag`, fitted on the flattest
/// `flat_fraction` of the image blocks.
///
/// Returns `(r0, rho)` where `rho[h-1]` is the correlation at lag `h`. The
/// exponential model `rho(h) = exp(-h / r0)` is fitted by least squares through
/// the origin in `(h, ln rho)` space. `r0 = 0` means no detectable correlation.
pub fn estimate_range(
    image: ArrayView2<f64>,
    block: usize,
    max_lag: usize,
    flat_fraction: f64,
) -> (f64, Vec<f64>) {
    let (h, w) = image.dim();
    if h < 3 || w < 3 || max_lag == 0 {
        return (0.0, Vec::new());
    }
    let block = block.max(4).min(h.min(w));
    let max_lag = max_lag.min(block.saturating_sub(1)).max(1);
    let mut corr = vec![0.0f64; max_lag];

    // Collect complete blocks with their variance.
    let mut blocks: Vec<(usize, usize, f64)> = Vec::new();
    let mut by = 0;
    while by + block <= h {
        let mut bx = 0;
        while bx + block <= w {
            let mut mean = 0.0;
            for y in by..by + block {
                for x in bx..bx + block {
                    mean += image[[y, x]];
                }
            }
            let n = (block * block) as f64;
            mean /= n;
            let mut var = 0.0;
            for y in by..by + block {
                for x in bx..bx + block {
                    let d = image[[y, x]] - mean;
                    var += d * d;
                }
            }
            blocks.push((by, bx, var / n));
            bx += block;
        }
        by += block;
    }
    if blocks.is_empty() {
        return (0.0, corr);
    }
    let keep = ((blocks.len() as f64) * flat_fraction.clamp(0.0, 1.0))
        .ceil()
        .max(1.0) as usize;
    blocks.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let selected = &blocks[..keep.min(blocks.len())];

    let mut denom = 0.0f64;
    let mut num = vec![0.0f64; max_lag + 1];
    for &(y0, x0, _) in selected {
        let mut mean = 0.0;
        for y in y0..y0 + block {
            for x in x0..x0 + block {
                mean += image[[y, x]];
            }
        }
        mean /= (block * block) as f64;
        let mut detrended = vec![0.0f64; block * block];
        for y in 0..block {
            for x in 0..block {
                let v = image[[y0 + y, x0 + x]] - mean;
                detrended[y * block + x] = v;
                denom += v * v;
            }
        }
        for lag in 1..=max_lag {
            let mut acc = 0.0;
            for y in 0..block {
                for x in 0..block - lag {
                    acc += detrended[y * block + x] * detrended[y * block + x + lag];
                }
            }
            for y in 0..block - lag {
                for x in 0..block {
                    acc += detrended[y * block + x] * detrended[(y + lag) * block + x];
                }
            }
            num[lag] += acc;
        }
    }
    if denom > 0.0 {
        for lag in 1..=max_lag {
            corr[lag - 1] = (num[lag] / denom).clamp(-1.0, 1.0);
        }
    }

    // Least squares through the origin: ln rho(h) = -(1/r0) h.
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for (i, rho) in corr.iter().enumerate() {
        if *rho > 0.02 {
            let h = (i + 1) as f64;
            sxy += h * rho.ln();
            sxx += h * h;
        }
    }
    let mut r0 = 0.0;
    if sxx > 0.0 {
        let slope = sxy / sxx;
        if slope < 0.0 {
            r0 = -1.0 / slope;
        }
    }
    if r0 <= 0.0 {
        // Fall back to the first usable lag.
        if let Some((_, rho)) = corr.iter().enumerate().find(|(_, r)| **r > 0.02) {
            let ln = rho.ln();
            if ln < 0.0 {
                r0 = -1.0 / ln;
            }
        }
    }
    (r0.clamp(0.0, 1.0e6), corr)
}

/// Full single-image estimation: global sigma, local variance map and range.
pub fn estimate(image: ArrayView2<f64>, cfg: EstimatorConfig) -> Result<EstimatorResult> {
    let (h, w) = image.dim();
    if h < 3 || w < 3 {
        return Err(CoreError::InvalidGeometry(
            "noise estimation needs at least a 3x3 image".into(),
        ));
    }
    if cfg.block < 4 {
        return Err(CoreError::InvalidGeometry(
            "estimator block size must be at least 4".into(),
        ));
    }
    if cfg.max_lag == 0 {
        return Err(CoreError::InvalidGeometry(
            "estimator max_lag must be at least 1".into(),
        ));
    }
    if !image.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidGeometry(
            "noise estimation requires a finite image".into(),
        ));
    }
    let global_sigma = immerkaer_sigma(image);
    let variance = local_variance_map(image, cfg.block, global_sigma);
    let (r0, lag_correlations) = estimate_range(image, cfg.block, cfg.max_lag, cfg.flat_fraction);
    Ok(EstimatorResult {
        global_sigma,
        variance,
        r0,
        lag_correlations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn gaussian(rng: &mut Xoshiro256PlusPlus) -> f64 {
        let u1 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
        let u2 = rng.gen::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn smooth(h: usize, w: usize) -> Array2<f64> {
        Array2::from_shape_fn((h, w), |(y, x)| {
            10.0 + 0.02 * y as f64 + (0.15 * x as f64).sin()
        })
    }

    #[test]
    fn immerkaer_recovers_injected_sigma() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let base = smooth(96, 96);
        let noisy = base.mapv(|v| v + 3.5 * gaussian(&mut rng));
        let sigma = immerkaer_sigma(noisy.view());
        let rel = (sigma - 3.5).abs() / 3.5;
        assert!(rel < 0.03, "estimated {sigma}, relative error {rel}");
    }

    #[test]
    fn variance_map_tracks_local_texture() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let base = smooth(64, 64);
        let noisy = base.mapv(|v| v + 2.0 * gaussian(&mut rng));
        let sigma = immerkaer_sigma(noisy.view());
        let var = local_variance_map(noisy.view(), 16, sigma);
        assert!(var.iter().all(|v| v.is_finite() && *v > 0.0));
        let mean_sigma = var.mapv(f64::sqrt).mean().unwrap();
        assert!((mean_sigma - 2.0).abs() < 0.6, "mean sigma {mean_sigma}");
    }

    #[test]
    fn range_fit_recovers_correlation_length() {
        // Separable AR(1) field with lag-1 correlation exp(-1/4).
        let rho = (-1.0f64 / 4.0).exp();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(23);
        let (h, w) = (160, 160);
        let mut field = Array2::<f64>::zeros((h, w));
        for y in 0..h {
            for x in 0..w {
                let prev = if x > 0 { field[[y, x - 1]] } else { 0.0 };
                let v = rho * prev + (1.0 - rho * rho).sqrt() * gaussian(&mut rng);
                field[[y, x]] = v;
            }
        }
        for y in 1..h {
            for x in 0..w {
                let v = rho * field[[y - 1, x]] + (1.0 - rho * rho).sqrt() * gaussian(&mut rng);
                field[[y, x]] = v;
            }
        }
        let (r0, corr) = estimate_range(field.view(), 32, 5, 0.05);
        assert!(r0 > 1.5 && r0 < 10.0, "r0 = {r0}, lags = {corr:?}");
        assert!(corr[0] > 0.5, "lag-1 correlation {} too low", corr[0]);
    }
}
