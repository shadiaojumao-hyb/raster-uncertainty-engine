//! Core runtime for per-pixel raster uncertainty propagation.
//!
//! This crate owns the tile scheduler ([`TileGrid`]), the zero-copy halo view
//! ([`extract_halo_view`]), the generic operator contract
//! ([`TiledUncertainKernel`]) and two executors:
//!
//! * [`execute_tiled`] — in-memory, `rayon`-parallel, deterministic.
//! * [`execute_out_of_core`] — `memmap2` backed streaming executor for rasters
//!   larger than physical RAM; memory use is bounded by `tile_size + 2*halo`.
//!
//! Design constraints:
//! * no pointer casts / transmutes; all slicing goes through `ndarray` and
//!   checked byte slices (the only `unsafe` blocks are the `memmap2` mapping
//!   calls, which are unavoidable and do not reinterpret pointers manually);
//! * interior tiles are borrowed (`CowArray::Borrowed`), never copied;
//! * the executor performs no cross-tile reduction, so the result is
//!   bit-identical for every tile partition.

pub mod error;
pub mod executor;
pub mod kernel;
pub mod ooc;
pub mod tile;

pub use error::{CoreError, Result};
pub use executor::{execute_tiled, execute_tiled_with, ExecutionReport};
pub use kernel::TiledUncertainKernel;
pub use ooc::execute_out_of_core;
pub use tile::{extract_halo_view, BoundaryPadding, Tile, TileGrid};
