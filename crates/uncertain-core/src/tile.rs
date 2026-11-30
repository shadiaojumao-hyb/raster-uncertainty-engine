//! Tile planning and halo extraction.

use crate::error::{CoreError, Result};
use ndarray::s;
use ndarray::{Array2, ArrayView2, CowArray, Ix2};

/// How samples outside the raster are synthesised for boundary tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryPadding {
    /// Repeat the nearest edge pixel.
    Clamp,
    /// Mirror without repeating the edge pixel (`... 2 1 0 1 2 ...`).
    Reflect,
    /// Fill with zero.
    Zero,
}

/// One rectangular tile of the core region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// Row-major tile index.
    pub index: usize,
    /// Core-region origin (inclusive), in pixels.
    pub x0: usize,
    /// Core-region origin (inclusive), in pixels.
    pub y0: usize,
    /// Core height (pixels).
    pub height: usize,
    /// Core width (pixels).
    pub width: usize,
    /// Halo radius used by the owning grid.
    pub halo: usize,
}

impl Tile {
    /// Halo-padded height that `process_tile` will receive.
    #[inline]
    pub fn padded_height(&self) -> usize {
        self.height + 2 * self.halo
    }

    /// Halo-padded width that `process_tile` will receive.
    #[inline]
    pub fn padded_width(&self) -> usize {
        self.width + 2 * self.halo
    }
}

/// Regular tile partition of a `width x height` raster.
#[derive(Clone, Debug)]
pub struct TileGrid {
    width: usize,
    height: usize,
    tile_size: usize,
    halo: usize,
    tiles_x: usize,
    tiles_y: usize,
}

impl TileGrid {
    /// Build a grid.
    ///
    /// `tile_size` is the *core* edge length (clipped for the last row/column).
    pub fn new(width: usize, height: usize, tile_size: usize, halo: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidGeometry(
                "raster must have non-zero width and height".into(),
            ));
        }
        if tile_size == 0 {
            return Err(CoreError::InvalidGeometry("tile_size must be > 0".into()));
        }
        let tiles_x = width.div_ceil(tile_size);
        let tiles_y = height.div_ceil(tile_size);
        Ok(Self {
            width,
            height,
            tile_size,
            halo,
            tiles_x,
            tiles_y,
        })
    }

    /// Full raster width in pixels.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Full raster height in pixels.
    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Core tile edge length.
    #[inline]
    pub fn tile_size(&self) -> usize {
        self.tile_size
    }

    /// Halo radius in pixels.
    #[inline]
    pub fn halo(&self) -> usize {
        self.halo
    }

    /// Number of tile columns.
    #[inline]
    pub fn tiles_x(&self) -> usize {
        self.tiles_x
    }

    /// Number of tile rows.
    #[inline]
    pub fn tiles_y(&self) -> usize {
        self.tiles_y
    }

    /// Total tile count.
    #[inline]
    pub fn len(&self) -> usize {
        self.tiles_x * self.tiles_y
    }

    /// True when the grid has no tiles (never: constructor rejects empty rasters).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Materialise every tile descriptor (row-major).
    pub fn tiles(&self) -> Vec<Tile> {
        let mut out = Vec::with_capacity(self.len());
        for ty in 0..self.tiles_y {
            for tx in 0..self.tiles_x {
                let x0 = tx * self.tile_size;
                let y0 = ty * self.tile_size;
                out.push(Tile {
                    index: ty * self.tiles_x + tx,
                    x0,
                    y0,
                    height: (self.height - y0).min(self.tile_size),
                    width: (self.width - x0).min(self.tile_size),
                    halo: self.halo,
                });
            }
        }
        out
    }

    /// True when `tile` can be served as a pure borrow of the raster.
    #[inline]
    pub fn is_interior(&self, tile: &Tile) -> bool {
        let r = self.halo;
        tile.x0 >= r
            && tile.y0 >= r
            && tile.x0 + tile.width + r <= self.width
            && tile.y0 + tile.height + r <= self.height
    }
}

/// Map an out-of-range coordinate back inside `[0, n)`.
#[inline]
pub fn reflect_index(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    if i < 0 || i >= n as isize {
        i %= period;
        if i < 0 {
            i += period;
        }
        if i >= n as isize {
            i = period - i;
        }
    }
    i as usize
}

/// Borrow (interior) or synthesise (boundary) the halo window of `tile`.
///
/// The returned array always has shape
/// `(tile.padded_height(), tile.padded_width())`.
///
/// Interior tiles — the vast majority for any practical raster — are returned
/// as `CowArray::Borrowed`, i.e. zero copy. Only tiles touching one of the four
/// raster edges allocate a local padded buffer according to `padding`.
pub fn extract_halo_view<'a>(
    image: ArrayView2<'a, f64>,
    tile: &Tile,
    padding: BoundaryPadding,
) -> CowArray<'a, f64, Ix2> {
    let r = tile.halo;
    let h = tile.padded_height();
    let w = tile.padded_width();
    let x0 = tile.x0 as isize - r as isize;
    let y0 = tile.y0 as isize - r as isize;

    let inside =
        x0 >= 0 && y0 >= 0 && x0 as usize + w <= image.ncols() && y0 as usize + h <= image.nrows();

    if inside {
        let x0u = x0 as usize;
        let y0u = y0 as usize;
        // `slice_move` consumes the (cheap) view and preserves the `'a`
        // lifetime of the underlying raster, so the `CowArray` can stay
        // borrowed instead of referencing a stack-local view.
        return CowArray::from(image.slice_move(s![y0u..y0u + h, x0u..x0u + w]));
    }

    let (rows, cols) = image.dim();
    let mut buf = Array2::<f64>::zeros((h, w));
    for (j, mut row) in buf.rows_mut().into_iter().enumerate() {
        let sy = y0 + j as isize;
        let sy_ok = sy >= 0 && (sy as usize) < rows;
        let sy_map = match padding {
            BoundaryPadding::Clamp => sy.clamp(0, rows as isize - 1) as usize,
            BoundaryPadding::Reflect => reflect_index(sy, rows),
            BoundaryPadding::Zero => 0,
        };
        for (i, v) in row.iter_mut().enumerate() {
            let sx = x0 + i as isize;
            let sx_ok = sx >= 0 && (sx as usize) < cols;
            *v = match padding {
                BoundaryPadding::Zero if !(sx_ok && sy_ok) => 0.0,
                _ => {
                    let sx_map = match padding {
                        BoundaryPadding::Clamp => sx.clamp(0, cols as isize - 1) as usize,
                        BoundaryPadding::Reflect => reflect_index(sx, cols),
                        BoundaryPadding::Zero => 0,
                    };
                    image[[sy_map, sx_map]]
                }
            };
        }
    }
    CowArray::from(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_cover_is_exact_and_disjoint() {
        let g = TileGrid::new(1027, 1031, 128, 2).unwrap();
        let mut covered = vec![0u8; 1027 * 1031];
        for t in g.tiles() {
            for y in t.y0..t.y0 + t.height {
                for x in t.x0..t.x0 + t.width {
                    assert_eq!(covered[y * 1027 + x], 0);
                    covered[y * 1027 + x] = 1;
                }
            }
        }
        assert!(covered.iter().all(|&v| v == 1));
        assert_eq!(g.tiles_x(), 9);
        assert_eq!(g.tiles_y(), 9);
    }

    #[test]
    fn interior_halo_is_borrowed() {
        let img = Array2::from_elem((40, 40), 1.0);
        let t = Tile {
            index: 0,
            x0: 10,
            y0: 10,
            height: 10,
            width: 10,
            halo: 2,
        };
        let v = extract_halo_view(img.view(), &t, BoundaryPadding::Clamp);
        assert!(v.is_view());
        assert_eq!(v.dim(), (14, 14));
    }

    #[test]
    fn boundary_padding_modes() {
        let img = Array2::from_shape_fn((4, 4), |(y, x)| (y * 4 + x) as f64);
        let t = Tile {
            index: 0,
            x0: 0,
            y0: 0,
            height: 2,
            width: 2,
            halo: 1,
        };
        let clamp = extract_halo_view(img.view(), &t, BoundaryPadding::Clamp);
        assert_eq!(clamp[[0, 0]], 0.0);
        assert_eq!(clamp[[0, 1]], 0.0);
        let refl = extract_halo_view(img.view(), &t, BoundaryPadding::Reflect);
        assert_eq!(refl[[0, 0]], 5.0); // (1,1)
        let zero = extract_halo_view(img.view(), &t, BoundaryPadding::Zero);
        assert_eq!(zero[[0, 0]], 0.0);
    }

    #[test]
    fn reflect_indices() {
        assert_eq!(reflect_index(-1, 5), 1);
        assert_eq!(reflect_index(-2, 5), 2);
        assert_eq!(reflect_index(5, 5), 3);
        assert_eq!(reflect_index(6, 5), 2);
        assert_eq!(reflect_index(9, 5), 1);
    }
}
