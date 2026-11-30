//! The operator contract implemented by every uncertainty kernel.

use ndarray::{ArrayView2, ArrayViewMut2};

/// A per-tile uncertainty propagation operator.
///
/// Implementations **must** be pure with respect to the tile: the output for a
/// core pixel may only depend on the input halo window around it. This is what
/// makes `execute_tiled` bit-identical to a single-block evaluation.
pub trait TiledUncertainKernel: Sync {
    /// Halo radius `R` in pixels. Input views are always
    /// `(th + 2R, tw + 2R)`, output views are `(th, tw)`.
    fn halo_radius(&self) -> usize;

    /// Propagate one tile.
    ///
    /// * `nominal_in` / `variance_in`: halo-padded inputs.
    /// * `nominal_out` / `variance_out`: core region only.
    fn process_tile(
        &self,
        nominal_in: ArrayView2<f64>,
        variance_in: ArrayView2<f64>,
        nominal_out: ArrayViewMut2<f64>,
        variance_out: ArrayViewMut2<f64>,
    );

    /// Human-readable operator name (used by reports / benchmarks).
    fn name(&self) -> &'static str {
        "unnamed-kernel"
    }
}
