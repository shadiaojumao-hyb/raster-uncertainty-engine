//! In-memory parallel tile executor.

use crate::error::{CoreError, Result};
use crate::kernel::TiledUncertainKernel;
use crate::tile::{extract_halo_view, BoundaryPadding, Tile, TileGrid};
use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;

/// Default core edge length used by [`execute_tiled`].
pub const DEFAULT_TILE_SIZE: usize = 256;

/// Diagnostics returned by both executors.
#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// Kernel name.
    pub kernel: String,
    /// Number of core tiles.
    pub tiles: usize,
    /// Number of tiles that needed a padded (allocated) halo.
    pub padded_tiles: usize,
    /// Raster width.
    pub width: usize,
    /// Raster height.
    pub height: usize,
    /// Core tile edge.
    pub tile_size: usize,
    /// Halo radius.
    pub halo: usize,
}

/// Execute `kernel` over `nominal` / `variance` using the default tile size.
pub fn execute_tiled<K: TiledUncertainKernel>(
    kernel: &K,
    nominal: ArrayView2<f64>,
    variance: ArrayView2<f64>,
    padding: BoundaryPadding,
) -> Result<(Array2<f64>, Array2<f64>, ExecutionReport)> {
    execute_tiled_with(kernel, nominal, variance, DEFAULT_TILE_SIZE, padding)
}

/// Execute `kernel` over `nominal` / `variance` with an explicit tile size.
///
/// Every tile is evaluated independently in parallel; results are assembled in
/// tile-index order. Because kernels only read their halo window, the output is
/// bit-identical for any tile size (see the `cross_paradigm_verify` suite).
pub fn execute_tiled_with<K: TiledUncertainKernel>(
    kernel: &K,
    nominal: ArrayView2<f64>,
    variance: ArrayView2<f64>,
    tile_size: usize,
    padding: BoundaryPadding,
) -> Result<(Array2<f64>, Array2<f64>, ExecutionReport)> {
    if nominal.dim() != variance.dim() {
        return Err(CoreError::ShapeMismatch {
            expected: format!("nominal {:?}", nominal.dim()),
            got: format!("variance {:?}", variance.dim()),
        });
    }
    let (height, width) = nominal.dim();
    let halo = kernel.halo_radius();
    let grid = TileGrid::new(width, height, tile_size, halo)?;
    let tiles = grid.tiles();

    let padded_tiles = tiles.iter().filter(|t| !grid.is_interior(t)).count();

    // Each tile owns its output buffers; the join below is a pure map, never a
    // reduction, so rayon scheduling cannot perturb any floating-point result.
    let computed: Vec<(Tile, Array2<f64>, Array2<f64>)> = tiles
        .par_iter()
        .map(|tile| {
            let nominal_in = extract_halo_view(nominal, tile, padding);
            let variance_in = extract_halo_view(variance, tile, padding);
            let mut nominal_out = Array2::<f64>::zeros((tile.height, tile.width));
            let mut variance_out = Array2::<f64>::zeros((tile.height, tile.width));
            kernel.process_tile(
                nominal_in.view(),
                variance_in.view(),
                nominal_out.view_mut(),
                variance_out.view_mut(),
            );
            (*tile, nominal_out, variance_out)
        })
        .collect();

    let mut nominal_out = Array2::<f64>::zeros((height, width));
    let mut variance_out = Array2::<f64>::zeros((height, width));
    for (tile, n, v) in computed {
        nominal_out
            .slice_mut(s![
                tile.y0..tile.y0 + tile.height,
                tile.x0..tile.x0 + tile.width
            ])
            .assign(&n);
        variance_out
            .slice_mut(s![
                tile.y0..tile.y0 + tile.height,
                tile.x0..tile.x0 + tile.width
            ])
            .assign(&v);
    }

    Ok((
        nominal_out,
        variance_out,
        ExecutionReport {
            kernel: kernel.name().to_string(),
            tiles: grid.len(),
            padded_tiles,
            width,
            height,
            tile_size,
            halo,
        },
    ))
}
