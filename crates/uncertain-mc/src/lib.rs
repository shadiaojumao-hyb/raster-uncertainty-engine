//! Streaming, deterministic spatial Monte-Carlo propagation.
//!
//! Perturbation fields are synthesised with a 2-D FFT whose amplitude filter is
//! the square root of the power spectrum of the requested correlation model, so
//! a field with range `r0` costs `O(H W log(H W))` and only `O(H W)` memory.
//!
//! Statistics are accumulated with Welford's single-pass algorithm, and row
//! strips are combined with Chan's parallel variance merge. Every pixel's
//! update sequence is independent of the thread count, so the bit pattern of the
//! output is identical for one or many threads.

use std::sync::Arc;

use ndarray::{Array2, ArrayView2, Zip};
use rand::Rng;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use uncertain_core::{CoreError, Result};

/// Correlation model for the synthetic field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpectrumKind {
    /// Gaussian correlation `rho(d) = exp(-(d/r0)^2)`.
    Gaussian,
    /// Exponential correlation `rho(d) = exp(-d/r0)`.
    Exponential,
}

/// Non-differentiable operators supported by the Monte-Carlo engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum McOp {
    /// Identity (useful for variance validation).
    Linear,
    /// Hard threshold segmentation at `threshold`.
    HardThreshold {
        /// Segmentation threshold.
        threshold: f64,
    },
    /// 3x3 morphological erosion.
    Erode,
    /// 3x3 morphological dilation.
    Dilate,
    /// 3x3 morphological opening (erode then dilate).
    Open,
}

impl McOp {
    fn apply(&self, img: &Array2<f64>) -> Array2<f64> {
        match self {
            McOp::Linear => img.clone(),
            McOp::HardThreshold { threshold } => {
                img.mapv(|v| if v > *threshold { 1.0 } else { 0.0 })
            }
            McOp::Erode => morph(img, false),
            McOp::Dilate => morph(img, true),
            McOp::Open => morph(&morph(img, false), true),
        }
    }

    /// Class label used for flip-rate accounting.
    fn class_of(&self, value: f64) -> u8 {
        match self {
            McOp::HardThreshold { threshold } => u8::from(value > *threshold),
            _ => 0,
        }
    }
}

fn morph(img: &Array2<f64>, dilate: bool) -> Array2<f64> {
    let (h, w) = img.dim();
    let mut out = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let mut acc = img[[y, x]];
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    let v = img[[yy, xx]];
                    acc = if dilate { acc.max(v) } else { acc.min(v) };
                }
            }
            out[[y, x]] = acc;
        }
    }
    out
}

/// Monte-Carlo configuration.
#[derive(Clone, Copy, Debug)]
pub struct McConfig {
    /// Number of realisations.
    pub iterations: usize,
    /// Master seed for the deterministic per-iteration streams.
    pub seed: u64,
    /// Correlation range in pixels.
    pub range: f64,
    /// Correlation model / spectrum shape.
    pub spectrum: SpectrumKind,
}

impl Default for McConfig {
    fn default() -> Self {
        Self {
            iterations: 1_000,
            seed: 0x5EED_1234,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        }
    }
}

/// Monte-Carlo summary rasters.
pub struct McStats {
    /// Ensemble mean.
    pub mean: Array2<f64>,
    /// Ensemble variance (biased, `M2 / N`).
    pub variance: Array2<f64>,
    /// Fraction of realisations whose class differs from the nominal class.
    pub flip_rate: Array2<f64>,
    /// Binary entropy of `P(class = 1)`.
    pub entropy: Array2<f64>,
    /// Realisations actually used.
    pub iterations: usize,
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
fn splitmix64(mut x: u64) -> u64 {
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

#[derive(Clone, Copy, Debug, Default)]
struct Acc {
    n: f64,
    mean: f64,
    m2: f64,
    positives: u64,
    flips: u64,
}

impl Acc {
    #[inline]
    fn push(&mut self, v: f64, positive: bool, flipped: bool) {
        self.n += 1.0;
        let delta = v - self.mean;
        self.mean += delta / self.n;
        self.m2 += delta * (v - self.mean);
        if positive {
            self.positives += 1;
        }
        if flipped {
            self.flips += 1;
        }
    }

    /// Chan's parallel variance merge.
    fn merge(&mut self, other: &Acc) {
        if other.n == 0.0 {
            return;
        }
        if self.n == 0.0 {
            *self = *other;
            return;
        }
        let n = self.n + other.n;
        let delta = other.mean - self.mean;
        self.mean += delta * other.n / n;
        self.m2 += other.m2 + delta * delta * self.n * other.n / n;
        self.n = n;
        self.positives += other.positives;
        self.flips += other.flips;
    }
}

/// Joint Monte-Carlo propagation for an arbitrary pointwise model of several
/// independently perturbed input rasters.
///
/// Each input gets its own deterministic correlated-field stream (seeded from
/// `cfg.seed` and the input index), so the empirical variance reproduces the
/// diagonal covariance propagation of the analytic engines. Memory stays
/// `O(H W)` per input plus the per-strip accumulators.
pub fn run_monte_carlo_joint<F>(
    nominals: &[ArrayView2<f64>],
    sigmas: &[ArrayView2<f64>],
    map: F,
    cfg: &McConfig,
) -> Result<McStats>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    if nominals.is_empty() || nominals.len() != sigmas.len() {
        return Err(CoreError::InvalidGeometry(
            "joint monte-carlo needs one sigma per nominal input".into(),
        ));
    }
    let (h, w) = nominals[0].dim();
    for (n, s) in nominals.iter().zip(sigmas.iter()) {
        if n.dim() != (h, w) || s.dim() != (h, w) {
            return Err(CoreError::ShapeMismatch {
                expected: format!("input rasters [{h}, {w}]"),
                got: format!("nominal {:?}, sigma {:?}", n.dim(), s.dim()),
            });
        }
    }
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }

    let gens: Vec<SpatialFieldGenerator> = (0..nominals.len())
        .map(|i| {
            SpatialFieldGenerator::new(
                h,
                w,
                cfg.range,
                cfg.spectrum,
                cfg.seed ^ splitmix64(0xA5A5_0000 + i as u64),
            )
        })
        .collect();
    let nominal_owned: Vec<Array2<f64>> = nominals.iter().map(|a| a.to_owned()).collect();
    let sigma_owned: Vec<Array2<f64>> = sigmas.iter().map(|a| a.to_owned()).collect();
    let n_inputs = nominal_owned.len();

    let strips = STRIP_COUNT.min(h.max(1));
    let bounds: Vec<(usize, usize)> = (0..strips)
        .map(|s| {
            let y0 = s * h / strips;
            let y1 = (s + 1) * h / strips;
            (y0, y1)
        })
        .collect();
    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    for k in 0..cfg.iterations {
        let fields: Vec<Array2<f64>> = gens.iter().map(|g| g.field(k)).collect();
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                let mut vals = vec![0.0f64; n_inputs];
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        for i in 0..n_inputs {
                            vals[i] = nominal_owned[i][[y, x]]
                                + sigma_owned[i][[y, x]] * fields[i][[y, x]];
                        }
                        let v = map(&vals);
                        acc[row + x].push(v, false, false);
                    }
                }
            });
    }

    let mut total = vec![Acc::default(); h * w];
    for (s, &(y0, y1)) in bounds.iter().enumerate() {
        for y in y0..y1 {
            let row = (y - y0) * w;
            for x in 0..w {
                total[y * w + x].merge(&strip_accs[s][row + x]);
            }
        }
    }
    let mut mean = Array2::<f64>::zeros((h, w));
    let mut variance = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let a = total[y * w + x];
            mean[[y, x]] = a.mean;
            variance[[y, x]] = if a.n > 0.0 { a.m2 / a.n } else { 0.0 };
        }
    }
    Ok(McStats {
        mean,
        variance,
        flip_rate: Array2::<f64>::zeros((h, w)),
        entropy: Array2::<f64>::zeros((h, w)),
        iterations: cfg.iterations,
    })
}

/// Number of independent row strips used for parallel accumulation. Fixed so the
/// merge order — and therefore the bit pattern — never depends on the number of
/// rayon worker threads.
const STRIP_COUNT: usize = 64;

/// Run the Monte-Carlo engine.
pub fn run_monte_carlo(
    nominal: ArrayView2<f64>,
    sigma: ArrayView2<f64>,
    op: McOp,
    cfg: &McConfig,
) -> Result<McStats> {
    let (h, w) = nominal.dim();
    if sigma.dim() != (h, w) {
        return Err(CoreError::ShapeMismatch {
            expected: format!("sigma [{h}, {w}]"),
            got: format!("{:?}", sigma.dim()),
        });
    }
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }
    let gen = SpatialFieldGenerator::new(h, w, cfg.range, cfg.spectrum, cfg.seed);

    let strips = STRIP_COUNT.min(h.max(1));
    let bounds: Vec<(usize, usize)> = (0..strips)
        .map(|s| {
            let y0 = s * h / strips;
            let y1 = (s + 1) * h / strips;
            (y0, y1)
        })
        .collect();

    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    let nominal_owned = nominal.to_owned();
    let sigma_owned = sigma.to_owned();
    let nominal_class: Array2<u8> = nominal_owned.mapv(|v| op.class_of(v));

    for k in 0..cfg.iterations {
        let field = gen.field(k);
        // Perturbed realisation, computed in one fused pass.
        let mut real = Array2::<f64>::zeros((h, w));
        Zip::from(&mut real)
            .and(&nominal_owned)
            .and(&sigma_owned)
            .and(&field)
            .par_for_each(|r, n, s, z| *r = n + s * z);
        let realised = op.apply(&real);
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        let v = realised[[y, x]];
                        let class = op.class_of(v);
                        let (positive, flipped) = match op {
                            McOp::HardThreshold { .. } => {
                                (class == 1, class != nominal_class[[y, x]])
                            }
                            _ => (false, false),
                        };
                        acc[row + x].push(v, positive, flipped);
                    }
                }
            });
    }

    // Deterministic merge in strip order.
    let mut total = vec![Acc::default(); h * w];
    for (s, &(y0, y1)) in bounds.iter().enumerate() {
        for y in y0..y1 {
            let row = (y - y0) * w;
            for x in 0..w {
                total[y * w + x].merge(&strip_accs[s][row + x]);
            }
        }
    }

    let mut mean = Array2::<f64>::zeros((h, w));
    let mut variance = Array2::<f64>::zeros((h, w));
    let mut flip_rate = Array2::<f64>::zeros((h, w));
    let mut entropy = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let a = total[y * w + x];
            mean[[y, x]] = a.mean;
            variance[[y, x]] = if a.n > 0.0 { a.m2 / a.n } else { 0.0 };
            if matches!(op, McOp::HardThreshold { .. }) {
                let p = a.positives as f64 / a.n;
                flip_rate[[y, x]] = a.flips as f64 / a.n;
                entropy[[y, x]] = if p <= 0.0 || p >= 1.0 {
                    0.0
                } else {
                    -p * p.ln() - (1.0 - p) * (1.0 - p).ln()
                };
            }
        }
    }

    Ok(McStats {
        mean,
        variance,
        flip_rate,
        entropy,
        iterations: cfg.iterations,
    })
}

/// Physical bounds for Monte-Carlo perturbation sampling.
///
/// Bounded domains sample in an unbounded logit space and map the correlated
/// Gaussian field back with a smooth logistic transform, so every realisation
/// stays inside the physical interval without clipping artefacts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundedDomain {
    /// No bounds; samples are `nominal + sigma * field`.
    Unbounded,
    /// `[0, 1]` — reflectance, fractional cover.
    UnitInterval,
    /// `[-1, 1]` — NDVI / NDWI.
    SymmetricUnit,
    /// Arbitrary `[a, b]` with `a < b`.
    Custom(f64, f64),
}

impl BoundedDomain {
    /// The interval, or `None` for [`BoundedDomain::Unbounded`].
    pub fn bounds(self) -> Option<(f64, f64)> {
        match self {
            BoundedDomain::Unbounded => None,
            BoundedDomain::UnitInterval => Some((0.0, 1.0)),
            BoundedDomain::SymmetricUnit => Some((-1.0, 1.0)),
            BoundedDomain::Custom(a, b) => Some((a, b)),
        }
    }

    fn map(self, eta: f64) -> f64 {
        match self.bounds() {
            None => eta,
            Some((a, b)) => {
                let s = 1.0 / (1.0 + (-eta).exp());
                (a + (b - a) * s).clamp(a, b)
            }
        }
    }
}

/// Deterministic bounded sampler: `x = domain.map(logit(x0) + sigma_eta * z)`.
pub struct BoundedSampler {
    nominal: Array2<f64>,
    logit0: Array2<f64>,
    sigma_eta: Array2<f64>,
    domain: BoundedDomain,
    generator: SpatialFieldGenerator,
}

impl BoundedSampler {
    /// Build a sampler; `sigma` is the standard deviation in the output space.
    pub fn new(
        nominal: ArrayView2<f64>,
        sigma: ArrayView2<f64>,
        domain: BoundedDomain,
        cfg: &McConfig,
    ) -> Result<Self> {
        let (h, w) = nominal.dim();
        if sigma.dim() != (h, w) {
            return Err(CoreError::ShapeMismatch {
                expected: format!("sigma [{h}, {w}]"),
                got: format!("{:?}", sigma.dim()),
            });
        }
        if sigma.iter().any(|s| !s.is_finite() || *s < 0.0) {
            return Err(CoreError::InvalidGeometry(
                "sigma must be finite and non-negative".into(),
            ));
        }
        if nominal.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidGeometry(
                "nominal values must be finite".into(),
            ));
        }
        if let Some((a, b)) = domain.bounds() {
            if !(a.is_finite() && b.is_finite() && a < b) {
                return Err(CoreError::InvalidGeometry(
                    "bounded domain needs finite a < b".into(),
                ));
            }
        }
        let mut logit0 = Array2::<f64>::zeros((h, w));
        let mut sigma_eta = Array2::<f64>::zeros((h, w));
        for y in 0..h {
            for x in 0..w {
                let s = sigma[[y, x]];
                match domain.bounds() {
                    None => {
                        logit0[[y, x]] = nominal[[y, x]];
                        sigma_eta[[y, x]] = s;
                    }
                    Some((a, b)) => {
                        let u = ((nominal[[y, x]] - a) / (b - a)).clamp(1e-9, 1.0 - 1e-9);
                        logit0[[y, x]] = (u / (1.0 - u)).ln();
                        // Delta-method conversion of an output-space sigma.
                        sigma_eta[[y, x]] = s / (u * (1.0 - u));
                    }
                }
            }
        }
        Ok(Self {
            nominal: nominal.to_owned(),
            logit0,
            sigma_eta,
            domain,
            generator: SpatialFieldGenerator::new(h, w, cfg.range, cfg.spectrum, cfg.seed),
        })
    }

    /// The configured domain.
    pub fn domain(&self) -> BoundedDomain {
        self.domain
    }

    /// Deterministic realisation `k`, guaranteed inside the physical bounds.
    pub fn sample(&self, k: usize) -> Array2<f64> {
        let field = self.generator.field(k);
        let (h, w) = self.nominal.dim();
        let mut out = Array2::<f64>::zeros((h, w));
        for y in 0..h {
            for x in 0..w {
                out[[y, x]] = self
                    .domain
                    .map(self.logit0[[y, x]] + self.sigma_eta[[y, x]] * field[[y, x]]);
            }
        }
        out
    }
}

/// Monte-Carlo propagation restricted to a physical domain.
///
/// The operator and statistics are identical to [`run_monte_carlo`]; only the
/// perturbation sampling changes (logit-normal inside [`BoundedDomain`]).
pub fn run_monte_carlo_bounded(
    nominal: ArrayView2<f64>,
    sigma: ArrayView2<f64>,
    op: McOp,
    cfg: &McConfig,
    domain: BoundedDomain,
) -> Result<McStats> {
    if cfg.iterations == 0 {
        return Err(CoreError::InvalidGeometry(
            "monte-carlo needs at least one iteration".into(),
        ));
    }
    let sampler = BoundedSampler::new(nominal, sigma, domain, cfg)?;
    let nominal_owned = nominal.to_owned();
    let (h, w) = nominal_owned.dim();
    let nominal_class: Array2<u8> = nominal_owned.mapv(|v| op.class_of(v));

    let strips = STRIP_COUNT.min(h.max(1));
    let bounds: Vec<(usize, usize)> = (0..strips)
        .map(|s| {
            let y0 = s * h / strips;
            let y1 = (s + 1) * h / strips;
            (y0, y1)
        })
        .collect();
    let mut strip_accs: Vec<Vec<Acc>> = bounds
        .iter()
        .map(|&(y0, y1)| vec![Acc::default(); (y1 - y0) * w])
        .collect();

    for k in 0..cfg.iterations {
        let real = sampler.sample(k);
        let realised = op.apply(&real);
        strip_accs
            .par_iter_mut()
            .zip(bounds.par_iter())
            .for_each(|(acc, &(y0, y1))| {
                for y in y0..y1 {
                    let row = (y - y0) * w;
                    for x in 0..w {
                        let v = realised[[y, x]];
                        let class = op.class_of(v);
                        let (positive, flipped) = match op {
                            McOp::HardThreshold { .. } => {
                                (class == 1, class != nominal_class[[y, x]])
                            }
                            _ => (false, false),
                        };
                        acc[row + x].push(v, positive, flipped);
                    }
                }
            });
    }

    let mut total = vec![Acc::default(); h * w];
    for (s, &(y0, y1)) in bounds.iter().enumerate() {
        for y in y0..y1 {
            let row = (y - y0) * w;
            for x in 0..w {
                total[y * w + x].merge(&strip_accs[s][row + x]);
            }
        }
    }

    let mut mean = Array2::<f64>::zeros((h, w));
    let mut variance = Array2::<f64>::zeros((h, w));
    let mut flip_rate = Array2::<f64>::zeros((h, w));
    let mut entropy = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let a = total[y * w + x];
            mean[[y, x]] = a.mean;
            variance[[y, x]] = if a.n > 0.0 { a.m2 / a.n } else { 0.0 };
            if matches!(op, McOp::HardThreshold { .. }) {
                let p = a.positives as f64 / a.n;
                flip_rate[[y, x]] = a.flips as f64 / a.n;
                entropy[[y, x]] = if p <= 0.0 || p >= 1.0 {
                    0.0
                } else {
                    -p * p.ln() - (1.0 - p) * (1.0 - p).ln()
                };
            }
        }
    }
    Ok(McStats {
        mean,
        variance,
        flip_rate,
        entropy,
        iterations: cfg.iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn field_is_zero_mean_unit_variance() {
        let g = SpatialFieldGenerator::new(64, 64, 4.0, SpectrumKind::Gaussian, 42);
        let f = g.field(0);
        let mean = f.mean().unwrap();
        let var = f.mapv(|v| (v - mean) * (v - mean)).mean().unwrap();
        assert!(mean.abs() < 1e-12);
        assert!((var - 1.0).abs() < 1e-10);
        let f1 = g.field(0);
        assert_eq!(f, f1, "field generation must be deterministic");
        let f2 = g.field(1);
        assert_ne!(f, f2);
    }

    #[test]
    fn field_is_spatially_correlated() {
        let g = SpatialFieldGenerator::new(256, 256, 8.0, SpectrumKind::Gaussian, 7);
        let f = g.field(0);
        let mut num = 0.0;
        let mut n = 0.0;
        for y in 0..200 {
            for x in 0..200 {
                num += f[[y, x]] * f[[y, x + 8]];
                n += 1.0;
            }
        }
        let rho = num / n;
        assert!(rho > 0.25, "lag-8 correlation too low: {rho}");
    }

    #[test]
    fn linear_operator_recovers_moments() {
        let nominal = Array2::from_elem((8, 8), 2.0);
        let sigma = Array2::from_elem((8, 8), 0.5);
        let cfg = McConfig {
            iterations: 2_000,
            seed: 99,
            range: 1.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let s = run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap();
        for v in s.mean.iter() {
            assert!((v - 2.0).abs() < 0.05, "mean {v}");
        }
        for v in s.variance.iter() {
            assert!((v - 0.25).abs() < 0.05, "variance {v}");
        }
    }

    #[test]
    fn thread_count_does_not_change_bits() {
        let nominal = Array2::from_shape_fn((16, 16), |(y, x)| 10.0 + 0.1 * (y + x) as f64);
        let sigma = Array2::from_elem((16, 16), 0.01);
        let cfg = McConfig {
            iterations: 300,
            seed: 123,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap());
        let eight = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap()
            .install(|| run_monte_carlo(nominal.view(), sigma.view(), McOp::Linear, &cfg).unwrap());
        assert_eq!(
            one.mean.mapv(f64::to_bits),
            eight.mean.mapv(f64::to_bits),
            "mean differs"
        );
        assert_eq!(
            one.variance.mapv(f64::to_bits),
            eight.variance.mapv(f64::to_bits),
            "variance differs"
        );
    }

    #[test]
    fn threshold_flip_rate_and_entropy() {
        let nominal = Array2::from_elem((8, 8), 0.5);
        let sigma = Array2::from_elem((8, 8), 0.2);
        let cfg = McConfig {
            iterations: 4_000,
            seed: 5,
            range: 1.0,
            spectrum: SpectrumKind::Exponential,
        };
        let s = run_monte_carlo(
            nominal.view(),
            sigma.view(),
            McOp::HardThreshold { threshold: 0.5 },
            &cfg,
        )
        .unwrap();
        for v in s.flip_rate.iter() {
            assert!((*v - 0.5).abs() < 0.06, "flip rate {v}");
        }
        for v in s.entropy.iter() {
            assert!((*v - std::f64::consts::LN_2).abs() < 0.15, "entropy {v}");
        }
    }

    #[test]
    fn bounded_sampling_stays_inside_physical_interval() {
        let nominal = Array2::from_elem((16, 16), 0.01);
        let sigma = Array2::from_elem((16, 16), 0.05);
        let cfg = McConfig {
            iterations: 500,
            seed: 7,
            range: 2.0,
            spectrum: SpectrumKind::Gaussian,
        };
        let sampler = BoundedSampler::new(
            nominal.view(),
            sigma.view(),
            BoundedDomain::UnitInterval,
            &cfg,
        )
        .unwrap();
        for k in 0..500 {
            let sample = sampler.sample(k);
            for v in sample.iter() {
                assert!(*v >= 0.0 && *v <= 1.0, "realisation {k} left [0,1]: {v}");
            }
        }
        let stats = run_monte_carlo_bounded(
            nominal.view(),
            sigma.view(),
            McOp::HardThreshold { threshold: 0.05 },
            &cfg,
            BoundedDomain::UnitInterval,
        )
        .unwrap();
        for v in stats.mean.iter() {
            assert!(v.is_finite() && *v >= 0.0 && *v <= 1.0);
        }
        for v in stats.variance.iter() {
            assert!(v.is_finite() && *v >= 0.0);
        }

        // Symmetric and custom domains are honoured as well.
        let sym = BoundedSampler::new(
            Array2::from_elem((4, 4), 0.2).view(),
            Array2::from_elem((4, 4), 0.3).view(),
            BoundedDomain::SymmetricUnit,
            &cfg,
        )
        .unwrap();
        for v in sym.sample(3).iter() {
            assert!(*v >= -1.0 && *v <= 1.0);
        }
        let custom = BoundedSampler::new(
            Array2::from_elem((4, 4), 10.0).view(),
            Array2::from_elem((4, 4), 2.0).view(),
            BoundedDomain::Custom(9.0, 11.0),
            &cfg,
        )
        .unwrap();
        for v in custom.sample(4).iter() {
            assert!(*v >= 9.0 && *v <= 11.0);
        }
    }
}
