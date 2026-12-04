//! Non-differentiable operators: hard thresholding and 3x3 morphology.

use ndarray::Array2;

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
    pub(crate) fn apply(&self, img: &Array2<f64>) -> Array2<f64> {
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
    pub(crate) fn class_of(&self, value: f64) -> u8 {
        match self {
            McOp::HardThreshold { threshold } => u8::from(value > *threshold),
            _ => 0,
        }
    }

    /// Whether this operator produces a binary class map worth tracking.
    pub(crate) fn is_thresholded(&self) -> bool {
        matches!(self, McOp::HardThreshold { .. })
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
