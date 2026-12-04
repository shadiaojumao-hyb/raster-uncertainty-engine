//! Remote-sensing physical retrieval models and their dual-number drivers.

use core::marker::PhantomData;
use num_traits::Float;

use crate::dual::{cf, Dual};

/// Planck constants for a thermal channel, expressed in the conventional
/// micrometre-based radiance units.
#[derive(Clone, Copy, Debug)]
pub struct Planck {
    /// Planck constant `h` [J s].
    pub h: f64,
    /// Speed of light `c` [m/s].
    pub c: f64,
    /// Boltzmann constant `k` [J/K].
    pub k: f64,
    /// Channel effective wavelength [µm].
    pub lambda_um: f64,
}

impl Planck {
    /// Standard physical constants for a channel at `lambda_um`.
    pub fn new(lambda_um: f64) -> Self {
        Self {
            h: 6.626_070_15e-34,
            c: 2.997_924_58e8,
            k: 1.380_649e-23,
            lambda_um,
        }
    }

    /// First radiation constant in µm-based radiance units
    /// `2 h c^2 * 1e24` [W µm^4 m^-2 sr^-1].
    #[inline]
    pub fn c1(&self) -> f64 {
        2.0 * self.h * self.c * self.c * 1.0e24
    }

    /// Second radiation constant `h c / k * 1e6` [µm K].
    #[inline]
    pub fn c2(&self) -> f64 {
        self.h * self.c / self.k * 1.0e6
    }
}

impl Default for Planck {
    fn default() -> Self {
        Self::new(11.0)
    }
}

/// Inverse Planck function: spectral radiance `L` [W m^-2 sr^-1 µm^-1] to
/// brightness temperature [K].
///
/// `Tb = c2 / (lambda * ln(1 + c1 / (lambda^5 L)))`
#[inline]
pub fn planck_inverse<T: Float>(radiance: T, p: &Planck) -> T {
    let lambda = cf::<T>(p.lambda_um);
    let c1 = cf::<T>(p.c1());
    let c2 = cf::<T>(p.c2());
    c2 / (T::one() + c1 / (lambda.powi(5) * radiance)).ln() / lambda
}

/// Single-window LST retrieval with the standard mono-window coefficients.
///
/// ```text
/// C = eps * tau
/// D = (1 - tau) * (1 + (1 - eps) * tau)
/// Ts = (a (1 - C - D) + (b (1 - C - D) + C + D) Tb - D Ta) / C
/// ```
///
/// `radiance` is the at-sensor spectral radiance; the Planck inverse is applied
/// internally. All four inputs (`radiance`, `eps`, `tau`, `ta`) carry
/// uncertainty. `a` and `b` are the empirical mono-window coefficients.
#[inline]
pub fn invert_lst<T: Float>(radiance: T, eps: T, tau: T, ta: T, p: &Planck) -> T {
    let tb = planck_inverse(radiance, p);
    let a = cf::<T>(-67.355_351);
    let b = cf::<T>(0.458_606);
    let one = T::one();
    let c = eps * tau;
    let d = (one - tau) * (one + (one - eps) * tau);
    let e = one - c - d;
    (a * e + (b * e + c + d) * tb - d * ta) / c
}

/// Convenience: LST value and exact gradient w.r.t. `[radiance, eps, tau, ta]`
/// obtained from `Dual<f64, 4>` in one pass.
pub fn lst_gradient(radiance: f64, eps: f64, tau: f64, ta: f64, p: &Planck) -> (f64, [f64; 4]) {
    let r = Dual::<f64, 4>::variable(radiance, 0);
    let e = Dual::<f64, 4>::variable(eps, 1);
    let t = Dual::<f64, 4>::variable(tau, 2);
    let atm = Dual::<f64, 4>::variable(ta, 3);
    let out = invert_lst(r, e, t, atm, p);
    (out.val, out.eps)
}

/// Phase marker so the type parameter of [`Dual`] is not inferred away in
/// generic code paths that only use [`PhantomData`].
pub type DualTag<T> = PhantomData<T>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planck_inverse_round_trip() {
        let p = Planck::default();
        let tb = 300.0_f64;
        // Forward Planck (per µm, per sr) then inverse.
        let lambda = p.lambda_um;
        let c1 = p.c1();
        let c2 = p.c2();
        let l = c1 / (lambda.powi(5) * ((c2 / (lambda * tb)).exp() - 1.0));
        let back = planck_inverse(l, &p);
        assert!((back - tb).abs() < 1e-6);
    }

    #[test]
    fn lst_gradient_finite_difference() {
        let p = Planck::default();
        let (r, e, t, ta) = (9.5, 0.985, 0.72, 291.0);
        let (val, grad) = lst_gradient(r, e, t, ta, &p);
        assert!(val > 250.0 && val < 350.0, "unphysical LST {val}");
        let base = invert_lst(r, e, t, ta, &p);
        assert!((val - base).abs() < 1e-12);
        let h = 1e-6;
        let fd = [
            (invert_lst(r + h, e, t, ta, &p) - invert_lst(r - h, e, t, ta, &p)) / (2.0 * h),
            (invert_lst(r, e + h, t, ta, &p) - invert_lst(r, e - h, t, ta, &p)) / (2.0 * h),
            (invert_lst(r, e, t + h, ta, &p) - invert_lst(r, e, t - h, ta, &p)) / (2.0 * h),
            (invert_lst(r, e, t, ta + h, &p) - invert_lst(r, e, t, ta - h, &p)) / (2.0 * h),
        ];
        for i in 0..4 {
            let rel = (grad[i] - fd[i]).abs() / fd[i].abs().max(1e-12);
            assert!(
                rel < 1e-6,
                "gradient {i}: dual {} vs fd {} rel {}",
                grad[i],
                fd[i],
                rel
            );
        }
    }
}
