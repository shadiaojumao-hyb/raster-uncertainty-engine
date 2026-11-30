//! Local spatial-autocorrelation propagation kernel.
//!
//! A moving window of `K x K` pixels is described by a heterogeneous local
//! covariance matrix
//!
//! ```text
//! (Sigma_local)_ij = sigma_i sigma_j R_ij,   R_ij = rho(||p_i - p_j||)
//! ```
//!
//! which is assembled on the stack as `nalgebra::SMatrix<f64, M, M>` with
//! `M = K * K` and contracted with the linearised operator weights:
//! `sigma_y^2 = w^T Sigma_local w`. No heap allocation happens per pixel.

use nalgebra::SMatrix;
use ndarray::{ArrayView2, ArrayViewMut2};
use uncertain_core::{BoundaryPadding, TiledUncertainKernel};

/// Isotropic spatial correlation function `rho(d)`.
pub trait SpatialCorrelationModel: Send + Sync {
    /// Correlation at Euclidean pixel distance `d >= 0`.
    fn correlation(&self, d: f64) -> f64;
    /// Correlation range `r0` in pixels (used for reporting).
    fn range(&self) -> f64;
}

/// Exponential decay `rho(d) = exp(-d / r0)`.
#[derive(Clone, Copy, Debug)]
pub struct ExponentialCorrelation {
    /// Correlation range in pixels.
    pub r0: f64,
}

impl SpatialCorrelationModel for ExponentialCorrelation {
    fn correlation(&self, d: f64) -> f64 {
        if d <= 0.0 {
            return 1.0;
        }
        if self.r0.is_infinite() {
            return 1.0;
        }
        if self.r0 <= 0.0 {
            return 0.0;
        }
        (-d / self.r0).exp()
    }
    fn range(&self) -> f64 {
        self.r0
    }
}

/// Gaussian decay `rho(d) = exp(-(d / r0)^2)`.
#[derive(Clone, Copy, Debug)]
pub struct GaussianCorrelation {
    /// Correlation range in pixels.
    pub r0: f64,
}

impl SpatialCorrelationModel for GaussianCorrelation {
    fn correlation(&self, d: f64) -> f64 {
        if d <= 0.0 {
            return 1.0;
        }
        if !self.r0.is_finite() {
            return if self.r0.is_infinite() { 1.0 } else { 0.0 };
        }
        if self.r0 <= 0.0 {
            return 0.0;
        }
        let q = d / self.r0;
        (-q * q).exp()
    }
    fn range(&self) -> f64 {
        self.r0
    }
}

/// Independent pixels `rho(d) = delta_{d,0}`.
#[derive(Clone, Copy, Debug, Default)]
pub struct IndependentCorrelation;

impl SpatialCorrelationModel for IndependentCorrelation {
    fn correlation(&self, d: f64) -> f64 {
        if d <= 0.0 {
            1.0
        } else {
            0.0
        }
    }
    fn range(&self) -> f64 {
        0.0
    }
}

/// Operator applied to the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpatialOp {
    /// Gaussian (binomial) smoothing.
    Gaussian,
    /// Sobel gradient magnitude (requires `K = 3`).
    Sobel,
    /// Horn terrain slope in radians (requires `K = 3`).
    HornSlope {
        /// Ground sampling distance in metres.
        cellsize: f64,
    },
}

/// Tiled spatial kernel. `M` must equal `K * K`; the constructor asserts this so
/// that the covariance matrix has a compile-time size.
pub struct SpatialKernel<C: SpatialCorrelationModel, const K: usize, const M: usize> {
    model: C,
    op: SpatialOp,
    /// Flattened linearisation weights (white-box Jacobian of the operator).
    weights: [f64; M],
    /// 1D binomial smoothing kernel.
    binomial: [f64; K],
}

impl<C: SpatialCorrelationModel, const K: usize, const M: usize> SpatialKernel<C, K, M> {
    /// Build a kernel. Panics if `M != K * K`, `K` is even, or a gradient
    /// operator is requested with `K != 3`.
    pub fn new(model: C, op: SpatialOp) -> Self {
        assert_eq!(M, K * K, "M must equal K * K");
        assert!(K >= 3 && K % 2 == 1, "K must be odd and >= 3");
        match op {
            SpatialOp::Sobel | SpatialOp::HornSlope { .. } => {
                assert_eq!(K, 3, "Sobel / HornSlope require a 3x3 window")
            }
            SpatialOp::Gaussian => {}
        }
        let mut binomial = [0.0f64; K];
        // Pascal row K-1.
        let mut c = 1.0f64;
        for (i, slot) in binomial.iter_mut().enumerate() {
            *slot = c;
            c = c * (K - 1 - i) as f64 / (i + 1) as f64;
        }
        let norm = binomial.iter().sum::<f64>();
        for slot in binomial.iter_mut() {
            *slot /= norm;
        }
        let weights = build_weights::<K, M>(op, &binomial);
        Self {
            model,
            op,
            weights,
            binomial,
        }
    }

    /// The correlation model.
    pub fn model(&self) -> &C {
        &self.model
    }

    /// The operator.
    pub fn op(&self) -> SpatialOp {
        self.op
    }

    /// Halo radius in pixels.
    pub fn radius(&self) -> usize {
        K / 2
    }

    /// Per-pixel weights for the window, possibly state dependent (Sobel/Horn
    /// linearise around the local gradient).
    #[inline]
    fn local_weights(&self, window: &[f64; M]) -> [f64; M] {
        match self.op {
            SpatialOp::Gaussian => self.weights,
            SpatialOp::Sobel => {
                let (gx, gy) = sobel_grad::<K, M>(window, &self.binomial);
                let mag = (gx * gx + gy * gy).sqrt();
                let mut w = [0.0f64; M];
                if mag > 0.0 {
                    let (wx, wy) = sobel_kernels::<K, M>();
                    for i in 0..M {
                        w[i] = (gx * wx[i] + gy * wy[i]) / mag;
                    }
                }
                w
            }
            SpatialOp::HornSlope { cellsize } => {
                let (gx, gy) = horn_grad::<K, M>(window, cellsize);
                let m = (gx * gx + gy * gy).sqrt();
                let mut w = [0.0f64; M];
                if m > 0.0 {
                    let (wx, wy) = horn_kernels::<K, M>(cellsize);
                    let k = 1.0 / (1.0 + (m / (8.0 * cellsize)).powi(2));
                    for i in 0..M {
                        w[i] = k * (gx * wx[i] + gy * wy[i]) / m;
                    }
                }
                w
            }
        }
    }

    /// Evaluate one window: nominal output, weight vector and output variance.
    fn eval(&self, window: &[f64; M], variances: &[f64; M]) -> (f64, f64) {
        let w = self.local_weights(window);
        let nominal = match self.op {
            SpatialOp::Gaussian => window.iter().zip(w.iter()).map(|(z, w)| z * w).sum(),
            SpatialOp::Sobel => {
                let (gx, gy) = sobel_grad::<K, M>(window, &self.binomial);
                (gx * gx + gy * gy).sqrt()
            }
            SpatialOp::HornSlope { cellsize } => {
                let (gx, gy) = horn_grad::<K, M>(window, cellsize);
                (gx * gx + gy * gy).sqrt().atan()
            }
        };
        // Stack covariance contraction: sigma_y^2 = sum_ij w_i sigma_i sigma_j R_ij w_j.
        let mut sigma = SMatrix::<f64, M, M>::zeros();
        for i in 0..M {
            let (ri, ci) = (i / K, i % K);
            for j in 0..M {
                let (rj, cj) = (j / K, j % K);
                let dr = ri as f64 - rj as f64;
                let dc = ci as f64 - cj as f64;
                let d = (dr * dr + dc * dc).sqrt();
                let rho = if i == j {
                    1.0
                } else {
                    self.model.correlation(d)
                };
                sigma[(i, j)] = variances[i].max(0.0).sqrt() * variances[j].max(0.0).sqrt() * rho;
            }
        }
        let mut var = 0.0;
        for i in 0..M {
            for j in 0..M {
                var += w[i] * sigma[(i, j)] * w[j];
            }
        }
        (nominal, var.max(0.0))
    }
}

fn build_weights<const K: usize, const M: usize>(op: SpatialOp, binomial: &[f64; K]) -> [f64; M] {
    let mut w = [0.0f64; M];
    match op {
        SpatialOp::Gaussian => {
            for r in 0..K {
                for c in 0..K {
                    w[r * K + c] = binomial[r] * binomial[c];
                }
            }
        }
        SpatialOp::Sobel => {
            let (wx, wy) = sobel_kernels::<K, M>();
            // Magnitude weights are state dependent; store the x-kernel as a
            // placeholder so `weights` is never used for Sobel.
            let _ = wx;
            let _ = wy;
        }
        SpatialOp::HornSlope { .. } => {}
    }
    w
}

fn sobel_kernels<const K: usize, const M: usize>() -> ([f64; M], [f64; M]) {
    let mut wx = [0.0f64; M];
    let mut wy = [0.0f64; M];
    // Only meaningful for K = 3.
    let gx = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let gy = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let n = M.min(9);
    wx[..n].copy_from_slice(&gx[..n]);
    wy[..n].copy_from_slice(&gy[..n]);
    (wx, wy)
}

fn sobel_grad<const K: usize, const M: usize>(window: &[f64; M], _b: &[f64; K]) -> (f64, f64) {
    let (wx, wy) = sobel_kernels::<K, M>();
    let mut gx = 0.0;
    let mut gy = 0.0;
    for i in 0..M {
        gx += wx[i] * window[i];
        gy += wy[i] * window[i];
    }
    (gx, gy)
}

fn horn_kernels<const K: usize, const M: usize>(cellsize: f64) -> ([f64; M], [f64; M]) {
    let mut wx = [0.0f64; M];
    let mut wy = [0.0f64; M];
    let gx = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
    let gy = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
    let k = 1.0 / (8.0 * cellsize);
    for i in 0..M.min(9) {
        wx[i] = gx[i] * k;
        wy[i] = gy[i] * k;
    }
    (wx, wy)
}

fn horn_grad<const K: usize, const M: usize>(window: &[f64; M], cellsize: f64) -> (f64, f64) {
    let (wx, wy) = horn_kernels::<K, M>(cellsize);
    let mut gx = 0.0;
    let mut gy = 0.0;
    for i in 0..M {
        gx += wx[i] * window[i];
        gy += wy[i] * window[i];
    }
    (gx, gy)
}

impl<C: SpatialCorrelationModel, const K: usize, const M: usize> TiledUncertainKernel
    for SpatialKernel<C, K, M>
{
    fn halo_radius(&self) -> usize {
        K / 2
    }

    fn process_tile(
        &self,
        nominal_in: ArrayView2<f64>,
        variance_in: ArrayView2<f64>,
        mut nominal_out: ArrayViewMut2<f64>,
        mut variance_out: ArrayViewMut2<f64>,
    ) {
        let (th, tw) = nominal_out.dim();
        let mut win = [0.0f64; M];
        let mut var = [0.0f64; M];
        for y in 0..th {
            for x in 0..tw {
                for ky in 0..K {
                    for kx in 0..K {
                        let idx = ky * K + kx;
                        win[idx] = nominal_in[[y + ky, x + kx]];
                        var[idx] = variance_in[[y + ky, x + kx]];
                    }
                }
                let (nom, v) = self.eval(&win, &var);
                nominal_out[[y, x]] = nom;
                variance_out[[y, x]] = v;
            }
        }
    }

    fn name(&self) -> &'static str {
        match self.op {
            SpatialOp::Gaussian => "spatial-gaussian",
            SpatialOp::Sobel => "spatial-sobel",
            SpatialOp::HornSlope { .. } => "spatial-horn-slope",
        }
    }
}

/// Convenience alias for a 3x3 Gaussian-smoothing kernel.
pub type Gaussian3<C> = SpatialKernel<C, 3, 9>;
/// Convenience alias for a 5x5 Gaussian-smoothing kernel.
pub type Gaussian5<C> = SpatialKernel<C, 5, 25>;

/// Run the spatial kernel on an already padded tile (single tile, halo-aware).
/// Mostly useful for unit tests; the executor normally calls
/// [`TiledUncertainKernel::process_tile`].
pub fn process_padded<C: SpatialCorrelationModel, const K: usize, const M: usize>(
    kernel: &SpatialKernel<C, K, M>,
    nominal: ArrayView2<f64>,
    variance: ArrayView2<f64>,
) -> (ndarray::Array2<f64>, ndarray::Array2<f64>) {
    use ndarray::Array2;
    let (h, w) = nominal.dim();
    let r = K / 2;
    let core_h = h - 2 * r;
    let core_w = w - 2 * r;
    let mut out = Array2::<f64>::zeros((core_h, core_w));
    let mut var = Array2::<f64>::zeros((core_h, core_w));
    kernel.process_tile(nominal, variance, out.view_mut(), var.view_mut());
    (out, var)
}

/// Padding used when the executor feeds boundary tiles.
pub const DEFAULT_SPATIAL_PADDING: BoundaryPadding = BoundaryPadding::Reflect;

/// Helper used by the tests: the number of tiles covering a raster.
pub fn tile_count(width: usize, height: usize, tile: usize, halo: usize) -> usize {
    uncertain_core::TileGrid::new(width, height, tile, halo)
        .expect("valid grid")
        .tiles()
        .len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn smooth_input(h: usize, w: usize) -> (Array2<f64>, Array2<f64>) {
        let nom =
            Array2::from_shape_fn((h, w), |(y, x)| 10.0 + 0.5 * (y as f64) + 0.25 * (x as f64));
        let var = Array2::from_shape_fn((h, w), |(y, x)| 0.01 + 0.001 * ((y + 2 * x) % 5) as f64);
        (nom, var)
    }

    #[test]
    fn independent_limit_is_weighted_quadrature() {
        let (nom, var) = smooth_input(7, 7);
        let k = SpatialKernel::<IndependentCorrelation, 3, 9>::new(
            IndependentCorrelation,
            SpatialOp::Gaussian,
        );
        let w = k.weights;
        let (_, out_var) = process_padded(&k, nom.view(), var.view());
        for y in 0..5 {
            for x in 0..5 {
                let mut expected = 0.0;
                for ky in 0..3 {
                    for kx in 0..3 {
                        let wi = w[ky * 3 + kx];
                        expected += wi * wi * var[[y + ky, x + kx]];
                    }
                }
                assert!((out_var[[y, x]] - expected).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn long_range_limit_is_linear_sum() {
        let (nom, var) = smooth_input(9, 9);
        let k = SpatialKernel::<GaussianCorrelation, 3, 9>::new(
            GaussianCorrelation { r0: 1.0e9 },
            SpatialOp::Gaussian,
        );
        let w = k.weights;
        let (_, out_var) = process_padded(&k, nom.view(), var.view());
        for y in 0..7 {
            for x in 0..7 {
                let mut s = 0.0;
                for ky in 0..3 {
                    for kx in 0..3 {
                        s += w[ky * 3 + kx] * var[[y + ky, x + kx]].sqrt();
                    }
                }
                assert!((out_var[[y, x]].sqrt() - s).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn five_by_five_gaussian_is_normalised() {
        let k = SpatialKernel::<ExponentialCorrelation, 5, 25>::new(
            ExponentialCorrelation { r0: 2.0 },
            SpatialOp::Gaussian,
        );
        assert!((k.weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert_eq!(k.halo_radius(), 2);
        let (nom, var) = smooth_input(11, 11);
        let (out, _) = process_padded(&k, nom.view(), var.view());
        // A plane is reproduced by a normalised symmetric smoother.
        for y in 0..7 {
            for x in 0..7 {
                assert!((out[[y, x]] - nom[[y + 2, x + 2]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn sobel_and_slope_are_finite() {
        let (nom, var) = smooth_input(6, 6);
        let k = SpatialKernel::<IndependentCorrelation, 3, 9>::new(
            IndependentCorrelation,
            SpatialOp::Sobel,
        );
        let (out, v) = process_padded(&k, nom.view(), var.view());
        assert!(out.iter().all(|x| x.is_finite()));
        assert!(v.iter().all(|x| *x >= 0.0 && x.is_finite()));

        let s = SpatialKernel::<IndependentCorrelation, 3, 9>::new(
            IndependentCorrelation,
            SpatialOp::HornSlope { cellsize: 30.0 },
        );
        let (slope, sv) = process_padded(&s, nom.view(), var.view());
        assert!(slope.iter().all(|x| x.is_finite() && *x >= 0.0));
        assert!(sv.iter().all(|x| x.is_finite() && *x >= 0.0));
    }
}
