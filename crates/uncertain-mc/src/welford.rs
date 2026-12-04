//! Welford single-pass moments with Chan's parallel merge.
//!
//! Each row strip owns an independent accumulator; strips are merged in a fixed
//! order afterwards, so the floating-point result does not depend on the number
//! of rayon threads.

use ndarray::Array2;

/// Per-pixel online accumulator.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Acc {
    pub(crate) n: f64,
    pub(crate) mean: f64,
    pub(crate) m2: f64,
    pub(crate) positives: u64,
    pub(crate) flips: u64,
}

impl Acc {
    #[inline]
    pub(crate) fn push(&mut self, v: f64, positive: bool, flipped: bool) {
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
    pub(crate) fn merge(&mut self, other: &Acc) {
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

    /// `(mean, biased variance)`.
    #[inline]
    pub(crate) fn moments(&self) -> (f64, f64) {
        let variance = if self.n > 0.0 { self.m2 / self.n } else { 0.0 };
        (self.mean, variance)
    }

    #[inline]
    pub(crate) fn probability(&self) -> f64 {
        self.positives as f64 / self.n
    }
}

/// Merge per-strip accumulators into one accumulator per pixel, in strip order.
pub(crate) fn merge_strips(
    bounds: &[(usize, usize)],
    strip_accs: &[Vec<Acc>],
    h: usize,
    w: usize,
) -> Vec<Acc> {
    let mut total = vec![Acc::default(); h * w];
    for (s, &(y0, y1)) in bounds.iter().enumerate() {
        for y in y0..y1 {
            let row = (y - y0) * w;
            for x in 0..w {
                total[y * w + x].merge(&strip_accs[s][row + x]);
            }
        }
    }
    total
}

/// Materialise mean / variance / flip-rate / entropy rasters from merged accs.
pub(crate) fn summarise(
    total: &[Acc],
    h: usize,
    w: usize,
    thresholded: bool,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>) {
    let mut mean = Array2::<f64>::zeros((h, w));
    let mut variance = Array2::<f64>::zeros((h, w));
    let mut flip_rate = Array2::<f64>::zeros((h, w));
    let mut entropy = Array2::<f64>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let a = total[y * w + x];
            let (m, v) = a.moments();
            mean[[y, x]] = m;
            variance[[y, x]] = v;
            if thresholded {
                let p = a.probability();
                flip_rate[[y, x]] = a.flips as f64 / a.n;
                entropy[[y, x]] = if p <= 0.0 || p >= 1.0 {
                    0.0
                } else {
                    -p * p.ln() - (1.0 - p) * (1.0 - p).ln()
                };
            }
        }
    }
    (mean, variance, flip_rate, entropy)
}
