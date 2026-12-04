//! Deterministic two-dimensional correlated random fields.
//!
//! A white-noise field is shaped in the frequency domain by the square root of
//! the target power spectrum, so a realisation with range `r0` costs
//! `O(H W log(H W))` and only `O(H W)` memory.

use std::sync::Arc;

use ndarray::Array2;
use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// Correlation model for the synthetic field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpectrumKind {
    /// Gaussian correlation `rho(d) = exp(-(d/r0)^2)`.
    Gaussian,
    /// Exponential correlation `rho(d) = exp(-d/r0)`.
    Exponential,
}

/// Deterministic 2-D correlated-field generator.
pub struct SpatialFieldGenerator {
    h: usize,
    w: usize,
    row_fwd: Arc<dyn Fft<f64>>,
    row_inv: Arc<dyn Fft<f64>>,
    col_fwd: Arc<dyn Fft<f64>>,
    col_inv: Arc<dyn Fft<f64>>,
    filter: Array2<f64>,
    seed: u64,
}

impl SpatialFieldGenerator {
    /// Build a generator for an `h x w` field with correlation range `r0`.
    pub fn new(h: usize, w: usize, r0: f64, spectrum: SpectrumKind, seed: u64) -> Self {
        assert!(h > 0 && w > 0, "field must be non-empty");
        let mut planner = FftPlanner::<f64>::new();
        let row_fwd = planner.plan_fft_forward(w);
        let row_inv = planner.plan_fft_inverse(w);
        let col_fwd = planner.plan_fft_forward(h);
        let col_inv = planner.plan_fft_inverse(h);

        let mut filter = Array2::<f64>::zeros((h, w));
        for fy in 0..h {
            let f = signed_freq(fy, h);
            for fx in 0..w {
                let fx_c = signed_freq(fx, w);
                // Amplitude = sqrt(power spectrum); normalisation is applied to
                // the realised field, so only the shape matters.
                let r = (fx_c * fx_c + f * f).sqrt();
                let amp = match spectrum {
                    SpectrumKind::Gaussian => {
                        (-0.5 * (std::f64::consts::PI * r0 * r).powi(2)).exp()
                    }
                    SpectrumKind::Exponential => {
                        1.0 / (1.0 + (2.0 * std::f64::consts::PI * r0 * r).powi(2)).powf(0.75)
                    }
                };
                filter[[fy, fx]] = amp;
            }
        }
        // Remove the DC component so every realisation has exactly zero mean.
        filter[[0, 0]] = 0.0;

        Self {
            h,
            w,
            row_fwd,
            row_inv,
            col_fwd,
            col_inv,
            filter,
            seed,
        }
    }

    /// Deterministic seed for realisation `k` (splitmix64 mixing).
    pub fn iteration_seed(&self, k: usize) -> u64 {
        splitmix64(self.seed ^ splitmix64(k as u64).wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    /// Generate realisation `k`: a zero-mean, unit-variance, correlated field.
    pub fn field(&self, k: usize) -> Array2<f64> {
        let (h, w) = (self.h, self.w);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(self.iteration_seed(k));
        let mut buf: Vec<Complex<f64>> = Vec::with_capacity(h * w);
        for _ in 0..h * w {
            buf.push(Complex::new(normal(&mut rng), normal(&mut rng)));
        }

        // Forward 2-D FFT: rows, then columns.
        let mut row = vec![Complex::new(0.0, 0.0); w];
        for y in 0..h {
            row.copy_from_slice(&buf[y * w..(y + 1) * w]);
            self.row_fwd.process(&mut row);
            buf[y * w..(y + 1) * w].copy_from_slice(&row);
        }
        let mut col = vec![Complex::new(0.0, 0.0); h];
        for x in 0..w {
            for y in 0..h {
                col[y] = buf[y * w + x];
            }
            self.col_fwd.process(&mut col);
            for y in 0..h {
                buf[y * w + x] = col[y];
            }
        }

        // Apply the spectral filter.
        for y in 0..h {
            for x in 0..w {
                buf[y * w + x] *= self.filter[[y, x]];
            }
        }

        // Inverse 2-D FFT: rows, then columns.
        for y in 0..h {
            row.copy_from_slice(&buf[y * w..(y + 1) * w]);
            self.row_inv.process(&mut row);
            buf[y * w..(y + 1) * w].copy_from_slice(&row);
        }
        for x in 0..w {
            for y in 0..h {
                col[y] = buf[y * w + x];
            }
            self.col_inv.process(&mut col);
            for y in 0..h {
                buf[y * w + x] = col[y];
            }
        }

        let norm = 1.0 / (h * w) as f64;
        let mut out = Array2::<f64>::zeros((h, w));
        let mut ss = 0.0;
        for y in 0..h {
            for x in 0..w {
                let v = buf[y * w + x].re * norm;
                out[[y, x]] = v;
                ss += v * v;
            }
        }
        let rms = (ss / (h * w) as f64).sqrt();
        if rms > 0.0 {
            out.mapv_inplace(|v| v / rms);
        }
        out
    }
}

#[inline]
fn signed_freq(i: usize, n: usize) -> f64 {
    let i = i as isize;
    let n = n as isize;
    let s = if i <= n / 2 { i } else { i - n };
    s as f64 / n as f64
}

#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    // Box-Muller; `gen::<f64>()` is uniform in [0, 1).
    let u1 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
    let u2 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
