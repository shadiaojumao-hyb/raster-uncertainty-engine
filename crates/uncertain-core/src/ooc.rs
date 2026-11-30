//! Out-of-core streaming executor backed by `memmap2`.
//!
//! Memory use is `O((tile_size + 2*halo)^2)` regardless of the raster size, so a
//! 16384 x 16384 x 2-layer stack can be processed on a 16 GB machine.
//!
//! On-disk layout: row-major `f64`, little-endian, no header. The same layout is
//! used for the two inputs and the two outputs.

use crate::error::{CoreError, Result};
use crate::executor::ExecutionReport;
use crate::kernel::TiledUncertainKernel;
use crate::tile::{reflect_index, BoundaryPadding, TileGrid};
use memmap2::{Mmap, MmapMut};
use ndarray::Array2;
use std::fs::{File, OpenOptions};
use std::path::Path;

fn map_index(i: isize, n: usize, padding: BoundaryPadding) -> usize {
    match padding {
        BoundaryPadding::Clamp => i.clamp(0, n as isize - 1) as usize,
        BoundaryPadding::Reflect => reflect_index(i, n),
        // For Zero the caller checks bounds first; any in-range value is fine.
        BoundaryPadding::Zero => i.clamp(0, n as isize - 1) as usize,
    }
}

#[allow(clippy::too_many_arguments)] // flat memmap window descriptor
fn read_window(
    bytes: &[u8],
    width: usize,
    height: usize,
    x0: isize,
    y0: isize,
    w: usize,
    h: usize,
    padding: BoundaryPadding,
    out: &mut Array2<f64>,
) {
    for j in 0..h {
        let sy = y0 + j as isize;
        let sy_ok = sy >= 0 && (sy as usize) < height;
        let syu = map_index(sy, height, padding);
        for i in 0..w {
            let sx = x0 + i as isize;
            let sx_ok = sx >= 0 && (sx as usize) < width;
            let value = if padding == BoundaryPadding::Zero && !(sx_ok && sy_ok) {
                0.0
            } else {
                let sxu = map_index(sx, width, padding);
                let off = (syu * width + sxu) * 8;
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&bytes[off..off + 8]);
                f64::from_le_bytes(raw)
            };
            out[[j, i]] = value;
        }
    }
}

fn write_core(bytes: &mut [u8], width: usize, x0: usize, y0: usize, values: &Array2<f64>) {
    let (h, w) = values.dim();
    for j in 0..h {
        let row_base = ((y0 + j) * width + x0) * 8;
        for i in 0..w {
            let off = row_base + i * 8;
            bytes[off..off + 8].copy_from_slice(&values[[j, i]].to_le_bytes());
        }
    }
}

fn open_input(path: &Path, need: u64) -> Result<Mmap> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    if len < need {
        return Err(CoreError::ShortRaster {
            path: path.display().to_string(),
            need,
            got: len,
        });
    }
    // SAFETY: mapping a regular file read-only. The mapping is never mutated and
    // all accesses go through bounds-checked byte slices above.
    let mmap = unsafe { Mmap::map(&file)? };
    Ok(mmap)
}

fn open_output(path: &Path, need: u64) -> Result<MmapMut> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    file.set_len(need)?;
    // SAFETY: mapping the freshly created, exclusively owned file read-write.
    // Writes are confined to the core windows via bounds-checked slices.
    let mmap = unsafe { MmapMut::map_mut(&file)? };
    Ok(mmap)
}

/// Stream a tiled uncertainty kernel over four disk files.
///
/// `nominal_path` / `variance_path` hold the inputs, `out_*` receive the
/// results. All rasters share the given `width x height` shape.
#[allow(clippy::too_many_arguments)]
pub fn execute_out_of_core<K: TiledUncertainKernel>(
    kernel: &K,
    nominal_path: &Path,
    variance_path: &Path,
    out_nominal_path: &Path,
    out_variance_path: &Path,
    width: usize,
    height: usize,
    tile_size: usize,
    padding: BoundaryPadding,
) -> Result<ExecutionReport> {
    if width == 0 || height == 0 {
        return Err(CoreError::InvalidGeometry(
            "raster must have non-zero width and height".into(),
        ));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| CoreError::InvalidGeometry("raster dimensions overflow usize".into()))?;
    let nbytes = (pixels as u64) * 8;

    let nominal_map = open_input(nominal_path, nbytes)?;
    let variance_map = open_input(variance_path, nbytes)?;
    let mut out_nominal = open_output(out_nominal_path, nbytes)?;
    let mut out_variance = open_output(out_variance_path, nbytes)?;

    let halo = kernel.halo_radius();
    let grid = TileGrid::new(width, height, tile_size, halo)?;
    let tiles = grid.tiles();
    let padded_tiles = tiles.iter().filter(|t| !grid.is_interior(t)).count();

    let mut nominal_in = Array2::<f64>::zeros((0, 0));
    let mut variance_in = Array2::<f64>::zeros((0, 0));
    let mut nominal_out = Array2::<f64>::zeros((0, 0));
    let mut variance_out = Array2::<f64>::zeros((0, 0));

    for tile in &tiles {
        let ph = tile.padded_height();
        let pw = tile.padded_width();
        if nominal_in.dim() != (ph, pw) {
            nominal_in = Array2::<f64>::zeros((ph, pw));
            variance_in = Array2::<f64>::zeros((ph, pw));
            nominal_out = Array2::<f64>::zeros((tile.height, tile.width));
            variance_out = Array2::<f64>::zeros((tile.height, tile.width));
        } else if nominal_out.dim() != (tile.height, tile.width) {
            nominal_out = Array2::<f64>::zeros((tile.height, tile.width));
            variance_out = Array2::<f64>::zeros((tile.height, tile.width));
        }

        let x0 = tile.x0 as isize - halo as isize;
        let y0 = tile.y0 as isize - halo as isize;
        read_window(
            &nominal_map,
            width,
            height,
            x0,
            y0,
            pw,
            ph,
            padding,
            &mut nominal_in,
        );
        read_window(
            &variance_map,
            width,
            height,
            x0,
            y0,
            pw,
            ph,
            padding,
            &mut variance_in,
        );

        kernel.process_tile(
            nominal_in.view(),
            variance_in.view(),
            nominal_out.view_mut(),
            variance_out.view_mut(),
        );

        write_core(&mut out_nominal, width, tile.x0, tile.y0, &nominal_out);
        write_core(&mut out_variance, width, tile.x0, tile.y0, &variance_out);
    }

    out_nominal.flush()?;
    out_variance.flush()?;

    Ok(ExecutionReport {
        kernel: kernel.name().to_string(),
        tiles: grid.len(),
        padded_tiles,
        width,
        height,
        tile_size,
        halo,
    })
}
