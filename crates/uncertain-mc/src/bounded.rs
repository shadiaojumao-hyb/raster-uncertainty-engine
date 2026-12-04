//! Physical-bound perturbation sampling via a smooth logit-normal transform.

use ndarray::{Array2, ArrayView2};
use uncertain_core::{CoreError, Result};

use crate::random_field::SpatialFieldGenerator;
use crate::McConfig;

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
