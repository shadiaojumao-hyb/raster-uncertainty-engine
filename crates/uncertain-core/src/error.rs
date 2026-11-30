//! Error type shared by the workspace.

use std::fmt;

/// Errors raised by the tiling runtime and the streaming engine.
#[derive(Debug)]
pub enum CoreError {
    /// Two shapes that must agree do not.
    ShapeMismatch { expected: String, got: String },
    /// A tile size / halo combination is invalid.
    InvalidGeometry(String),
    /// I/O failure (including mmap failures).
    Io(std::io::Error),
    /// An on-disk raster is smaller than the declared shape.
    ShortRaster { path: String, need: u64, got: u64 },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected}, got {got}")
            }
            CoreError::InvalidGeometry(msg) => write!(f, "invalid tile geometry: {msg}"),
            CoreError::Io(e) => write!(f, "i/o error: {e}"),
            CoreError::ShortRaster { path, need, got } => {
                write!(f, "raster {path} too short: need {need} bytes, got {got}")
            }
        }
    }
}

impl std::error::Error for CoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CoreError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CoreError {
    fn from(e: std::io::Error) -> Self {
        CoreError::Io(e)
    }
}

/// Workspace result alias.
pub type Result<T> = std::result::Result<T, CoreError>;
