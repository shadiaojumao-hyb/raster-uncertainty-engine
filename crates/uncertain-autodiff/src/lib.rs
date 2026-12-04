//! Stack-allocated forward-mode automatic differentiation and the single-window
//! land-surface-temperature (LST) retrieval kernel.
//!
//! The dual number `Dual<T, N>` carries `N` partial derivatives alongside the
//! primal value. It lives entirely on the stack (no `Vec`, no heap) and
//! implements the full `num_traits::Float` surface so that a numerical model can
//! be written once as `fn model<T: Float>(...) -> T` and instantiated with `f64`
//! for the nominal value or `Dual<f64, 4>` for exact first-order derivatives.
//!
//! The implementation is split into two modules:
//! - [`dual`] — the `Dual<T, N>` algebra and transcendental chain rules;
//! - [`models`] — the Planck inverse and mono-window LST retrieval.

mod dual;
mod models;

pub use dual::Dual;
pub use models::{invert_lst, lst_gradient, planck_inverse, DualTag, Planck};
