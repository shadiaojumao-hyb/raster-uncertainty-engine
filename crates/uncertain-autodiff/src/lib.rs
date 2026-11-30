//! Stack-allocated forward-mode automatic differentiation and the single-window
//! land-surface-temperature (LST) retrieval kernel.
//!
//! The dual number `Dual<T, N>` carries `N` partial derivatives alongside the
//! primal value. It lives entirely on the stack (no `Vec`, no heap) and
//! implements the full `num_traits::Float` surface so that a numerical model can
//! be written once as `fn model<T: Float>(...) -> T` and instantiated with `f64`
//! for the nominal value or `Dual<f64, 4>` for exact first-order derivatives.

use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use num_traits::{Float, Num, NumCast, One, ToPrimitive, Zero};

#[inline]
fn cf<T: Float>(x: f64) -> T {
    <T as NumCast>::from(x).expect("constant not representable")
}

/// A stack-resident dual number with `N` tangent directions.
///
/// The derivative array is a fixed-size array, so `size_of::<Dual<f64, 4>>()` is
/// `40` bytes and the compiler keeps it in registers / on the stack.
#[derive(Copy, Clone)]
pub struct Dual<T, const N: usize> {
    /// Primal value.
    pub val: T,
    /// Partial derivatives `d f / d x_i`.
    pub eps: [T; N],
}

impl<T: Copy + Zero + One, const N: usize> Dual<T, N> {
    /// A constant with all-zero derivatives.
    pub fn constant(val: T) -> Self {
        Self {
            val,
            eps: [T::zero(); N],
        }
    }

    /// A variable: derivative `1` in direction `index`.
    pub fn variable(val: T, index: usize) -> Self {
        let mut eps = [T::zero(); N];
        eps[index] = T::one();
        Self { val, eps }
    }

    /// Seed all `N` directions with distinct variables of value `val`.
    pub fn seeded(val: T) -> Self {
        Self {
            val,
            eps: [T::one(); N],
        }
    }

    /// Primal value.
    #[inline]
    pub fn value(&self) -> T {
        self.val
    }

    /// Partial derivative in direction `index`.
    #[inline]
    pub fn deriv(&self, index: usize) -> T {
        self.eps[index]
    }
}

impl<T: Copy + Zero, const N: usize> Dual<T, N> {
    /// Map the tangent array with a scalar chain-rule factor.
    #[inline]
    fn scale_eps(mut self, factor: T) -> Self
    where
        T: Mul<Output = T>,
    {
        for e in self.eps.iter_mut() {
            *e = *e * factor;
        }
        self
    }
}

impl<T: fmt::Debug, const N: usize> fmt::Debug for Dual<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dual")
            .field("val", &self.val)
            .field("eps", &self.eps)
            .finish()
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Dual<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val && self.eps == other.eps
    }
}

impl<T: PartialOrd, const N: usize> PartialOrd for Dual<T, N> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.val.partial_cmp(&other.val)
    }
}

impl<T: Float, const N: usize> Add<T> for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: T) -> Self {
        Self {
            val: self.val + rhs,
            eps: self.eps,
        }
    }
}

impl<T: Float, const N: usize> Sub<T> for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: T) -> Self {
        Self {
            val: self.val - rhs,
            eps: self.eps,
        }
    }
}

impl<T: Float, const N: usize> Mul<T> for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self {
        Self {
            val: self.val * rhs,
            eps: core::array::from_fn(|i| self.eps[i] * rhs),
        }
    }
}

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<T: Float, const N: usize> $trait for Dual<T, N> {
            type Output = Self;
            #[inline]
            fn $method(self, rhs: Self) -> Self {
                Self {
                    val: self.val $op rhs.val,
                    eps: core::array::from_fn(|i| self.eps[i] $op rhs.eps[i]),
                }
            }
        }
    };
}

impl_binop!(Add, add, +);
impl_binop!(Sub, sub, -);

#[allow(clippy::suspicious_arithmetic_impl)] // product rule: a'b + ab'
impl<T: Float, const N: usize> Mul for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            eps: core::array::from_fn(|i| self.eps[i] * rhs.val + rhs.eps[i] * self.val),
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)] // quotient rule: a'/b - ab'/b²
impl<T: Float, const N: usize> Div for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.val;
        let val = self.val * inv;
        let scale = -val * inv;
        Self {
            val,
            eps: core::array::from_fn(|i| self.eps[i] * inv + rhs.eps[i] * scale),
        }
    }
}

impl<T: Float, const N: usize> Div<T> for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: T) -> Self {
        let inv = T::one() / rhs;
        Self {
            val: self.val * inv,
            eps: core::array::from_fn(|i| self.eps[i] * inv),
        }
    }
}

impl<const N: usize> Add<Dual<f64, N>> for f64 {
    type Output = Dual<f64, N>;
    #[inline]
    fn add(self, rhs: Dual<f64, N>) -> Dual<f64, N> {
        Dual {
            val: self + rhs.val,
            eps: core::array::from_fn(|i| self + rhs.eps[i]),
        }
    }
}

impl<const N: usize> Sub<Dual<f64, N>> for f64 {
    type Output = Dual<f64, N>;
    #[inline]
    fn sub(self, rhs: Dual<f64, N>) -> Dual<f64, N> {
        Dual {
            val: self - rhs.val,
            eps: core::array::from_fn(|i| -rhs.eps[i]),
        }
    }
}

impl<const N: usize> Mul<Dual<f64, N>> for f64 {
    type Output = Dual<f64, N>;
    #[inline]
    fn mul(self, rhs: Dual<f64, N>) -> Dual<f64, N> {
        Dual {
            val: self * rhs.val,
            eps: core::array::from_fn(|i| self * rhs.eps[i]),
        }
    }
}

impl<const N: usize> Div<Dual<f64, N>> for f64 {
    type Output = Dual<f64, N>;
    #[inline]
    fn div(self, rhs: Dual<f64, N>) -> Dual<f64, N> {
        let inv = 1.0 / rhs.val;
        let val = self * inv;
        let scale = -val * inv;
        Dual {
            val,
            eps: core::array::from_fn(|i| rhs.eps[i] * scale),
        }
    }
}

impl<T: Float, const N: usize> core::ops::Rem for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn rem(self, rhs: Self) -> Self {
        let q = (self.val / rhs.val).trunc();
        Self {
            val: self.val % rhs.val,
            eps: core::array::from_fn(|i| self.eps[i] - q * rhs.eps[i]),
        }
    }
}

impl<T: Float, const N: usize> core::ops::Rem<T> for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn rem(self, rhs: T) -> Self {
        Self {
            val: self.val % rhs,
            eps: self.eps,
        }
    }
}

impl<T: Float, const N: usize> Neg for Dual<T, N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            eps: core::array::from_fn(|i| -self.eps[i]),
        }
    }
}

impl<T: Float, const N: usize> AddAssign for Dual<T, N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<T: Float, const N: usize> SubAssign for Dual<T, N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<T: Float, const N: usize> MulAssign for Dual<T, N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Float, const N: usize> DivAssign for Dual<T, N> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<T: Float, const N: usize> Zero for Dual<T, N> {
    #[inline]
    fn zero() -> Self {
        Self {
            val: T::zero(),
            eps: [T::zero(); N],
        }
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.val.is_zero() && self.eps.iter().all(|e| e.is_zero())
    }
}

impl<T: Float, const N: usize> One for Dual<T, N> {
    #[inline]
    fn one() -> Self {
        Self {
            val: T::one(),
            eps: [T::zero(); N],
        }
    }
}

impl<T: Float, const N: usize> Num for Dual<T, N> {
    type FromStrRadixErr = T::FromStrRadixErr;
    fn from_str_radix(s: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        Ok(Self::constant(T::from_str_radix(s, radix)?))
    }
}

impl<T: Float, const N: usize> ToPrimitive for Dual<T, N> {
    fn to_i64(&self) -> Option<i64> {
        self.val.to_i64()
    }
    fn to_u64(&self) -> Option<u64> {
        self.val.to_u64()
    }
    fn to_f64(&self) -> Option<f64> {
        self.val.to_f64()
    }
}

impl<T: Float, const N: usize> NumCast for Dual<T, N> {
    fn from<U: ToPrimitive>(n: U) -> Option<Self> {
        <T as NumCast>::from(n).map(Self::constant)
    }
}

impl<T: Float, const N: usize> Float for Dual<T, N> {
    fn nan() -> Self {
        Self::constant(T::nan())
    }
    fn infinity() -> Self {
        Self::constant(T::infinity())
    }
    fn neg_infinity() -> Self {
        Self::constant(T::neg_infinity())
    }
    fn neg_zero() -> Self {
        Self::constant(T::neg_zero())
    }
    fn min_value() -> Self {
        Self::constant(T::min_value())
    }
    fn min_positive_value() -> Self {
        Self::constant(T::min_positive_value())
    }
    fn max_value() -> Self {
        Self::constant(T::max_value())
    }
    fn epsilon() -> Self {
        Self::constant(T::epsilon())
    }
    fn is_nan(self) -> bool {
        self.val.is_nan()
    }
    fn is_infinite(self) -> bool {
        self.val.is_infinite()
    }
    fn is_finite(self) -> bool {
        self.val.is_finite()
    }
    fn is_normal(self) -> bool {
        self.val.is_normal()
    }
    fn is_subnormal(self) -> bool {
        self.val.is_subnormal()
    }
    fn classify(self) -> core::num::FpCategory {
        self.val.classify()
    }
    fn floor(self) -> Self {
        Self::constant(self.val.floor())
    }
    fn ceil(self) -> Self {
        Self::constant(self.val.ceil())
    }
    fn round(self) -> Self {
        Self::constant(self.val.round())
    }
    fn trunc(self) -> Self {
        Self::constant(self.val.trunc())
    }
    fn fract(self) -> Self {
        Self::constant(self.val.fract())
    }
    fn abs(self) -> Self {
        if self.val.is_sign_negative() {
            -self
        } else {
            self
        }
    }
    fn signum(self) -> Self {
        Self::constant(self.val.signum())
    }
    fn is_sign_positive(self) -> bool {
        self.val.is_sign_positive()
    }
    fn is_sign_negative(self) -> bool {
        self.val.is_sign_negative()
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }
    fn recip(self) -> Self {
        let inv = T::one() / self.val;
        let scale = -inv * inv;
        Self {
            val: inv,
            eps: core::array::from_fn(|i| self.eps[i] * scale),
        }
    }
    fn powi(self, n: i32) -> Self {
        let val = self.val.powi(n);
        let n_t = cf::<T>(n as f64);
        let scale = n_t * self.val.powi(n - 1);
        self.scale_eps(scale).with_val(val)
    }
    fn powf(self, n: Self) -> Self {
        let val = self.val.powf(n.val);
        // d(u^v) = u^v * (v' ln u + v u' / u)
        let ln_u = self.val.ln();
        let eps =
            core::array::from_fn(|i| val * (n.eps[i] * ln_u + n.val * self.eps[i] / self.val));
        Self { val, eps }
    }
    fn sqrt(self) -> Self {
        let val = self.val.sqrt();
        let scale = T::one() / (val + val);
        self.scale_eps(scale).with_val(val)
    }
    fn exp(self) -> Self {
        let val = self.val.exp();
        self.scale_eps(val).with_val(val)
    }
    fn exp2(self) -> Self {
        let val = self.val.exp2();
        let scale = val * cf::<T>(core::f64::consts::LN_2);
        self.scale_eps(scale).with_val(val)
    }
    fn ln(self) -> Self {
        let inv = T::one() / self.val;
        self.scale_eps(inv).with_val(self.val.ln())
    }
    fn log(self, base: Self) -> Self {
        self.ln() / base.ln()
    }
    fn log2(self) -> Self {
        let inv = T::one() / (self.val * cf::<T>(core::f64::consts::LN_2));
        self.scale_eps(inv).with_val(self.val.log2())
    }
    fn log10(self) -> Self {
        let inv = T::one() / (self.val * cf::<T>(core::f64::consts::LN_10));
        self.scale_eps(inv).with_val(self.val.log10())
    }
    fn to_degrees(self) -> Self {
        let k = cf::<T>(180.0 / core::f64::consts::PI);
        self.scale_eps(k).with_val(self.val.to_degrees())
    }
    fn to_radians(self) -> Self {
        let k = cf::<T>(core::f64::consts::PI / 180.0);
        self.scale_eps(k).with_val(self.val.to_radians())
    }
    fn max(self, other: Self) -> Self {
        if self.val >= other.val {
            self
        } else {
            other
        }
    }
    fn min(self, other: Self) -> Self {
        if self.val <= other.val {
            self
        } else {
            other
        }
    }
    fn abs_sub(self, other: Self) -> Self {
        if self.val > other.val {
            self - other
        } else {
            Self::zero()
        }
    }
    fn cbrt(self) -> Self {
        let val = self.val.cbrt();
        let scale = T::one() / (cf::<T>(3.0) * val * val);
        self.scale_eps(scale).with_val(val)
    }
    fn hypot(self, other: Self) -> Self {
        (self * self + other * other).sqrt()
    }
    fn sin(self) -> Self {
        let scale = self.val.cos();
        self.scale_eps(scale).with_val(self.val.sin())
    }
    fn cos(self) -> Self {
        let scale = -self.val.sin();
        self.scale_eps(scale).with_val(self.val.cos())
    }
    fn tan(self) -> Self {
        let c = self.val.cos();
        let scale = T::one() / (c * c);
        self.scale_eps(scale).with_val(self.val.tan())
    }
    fn asin(self) -> Self {
        let scale = T::one() / (T::one() - self.val * self.val).sqrt();
        self.scale_eps(scale).with_val(self.val.asin())
    }
    fn acos(self) -> Self {
        let scale = -T::one() / (T::one() - self.val * self.val).sqrt();
        self.scale_eps(scale).with_val(self.val.acos())
    }
    fn atan(self) -> Self {
        let scale = T::one() / (T::one() + self.val * self.val);
        self.scale_eps(scale).with_val(self.val.atan())
    }
    fn atan2(self, other: Self) -> Self {
        let denom = self.val * self.val + other.val * other.val;
        let val = self.val.atan2(other.val);
        let eps =
            core::array::from_fn(|i| (other.val * self.eps[i] - self.val * other.eps[i]) / denom);
        Self { val, eps }
    }
    fn sin_cos(self) -> (Self, Self) {
        (self.sin(), self.cos())
    }
    fn exp_m1(self) -> Self {
        let val = self.val.exp_m1();
        let scale = self.val.exp();
        self.scale_eps(scale).with_val(val)
    }
    fn ln_1p(self) -> Self {
        let scale = T::one() / (T::one() + self.val);
        self.scale_eps(scale).with_val(self.val.ln_1p())
    }
    fn sinh(self) -> Self {
        let scale = self.val.cosh();
        self.scale_eps(scale).with_val(self.val.sinh())
    }
    fn cosh(self) -> Self {
        let scale = self.val.sinh();
        self.scale_eps(scale).with_val(self.val.cosh())
    }
    fn tanh(self) -> Self {
        let c = self.val.cosh();
        let scale = T::one() / (c * c);
        self.scale_eps(scale).with_val(self.val.tanh())
    }
    fn asinh(self) -> Self {
        let scale = T::one() / (self.val * self.val + T::one()).sqrt();
        self.scale_eps(scale).with_val(self.val.asinh())
    }
    fn acosh(self) -> Self {
        let scale = T::one() / ((self.val * self.val - T::one()).sqrt() * self.val.sqrt());
        self.scale_eps(scale).with_val(self.val.acosh())
    }
    fn atanh(self) -> Self {
        let scale = T::one() / (T::one() - self.val * self.val);
        self.scale_eps(scale).with_val(self.val.atanh())
    }
    fn integer_decode(self) -> (u64, i16, i8) {
        self.val.integer_decode()
    }
    fn copysign(self, sign: Self) -> Self {
        if self.val.signum() == sign.val.signum() {
            self
        } else {
            -self
        }
    }
}

impl<T: Float, const N: usize> Dual<T, N> {
    #[inline]
    fn with_val(mut self, val: T) -> Self {
        self.val = val;
        self
    }
}

// ---------------------------------------------------------------------------
// LST retrieval
// ---------------------------------------------------------------------------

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
    fn dual_arithmetic_chain_rule() {
        let x = Dual::<f64, 1>::variable(2.0, 0);
        let y = (x * x + x * 3.0 + 1.0) / (x - 1.0);
        // d/dx = ((2x+3)(x-1) - (x^2+3x+1)) / (x-1)^2
        let expected = ((4.0 + 3.0) * 1.0 - (4.0 + 6.0 + 1.0)) / 1.0;
        assert!((y.val - 11.0).abs() < 1e-15);
        assert!((y.eps[0] - expected).abs() < 1e-15);
    }

    #[test]
    fn dual_transcendentals() {
        let x = Dual::<f64, 1>::variable(0.7, 0);
        assert!((x.exp().eps[0] - 0.7f64.exp()).abs() < 1e-15);
        assert!((x.ln().eps[0] - 1.0 / 0.7).abs() < 1e-15);
        assert!((x.sqrt().eps[0] - 0.5 / 0.7f64.sqrt()).abs() < 1e-15);
        assert!((x.sin().eps[0] - 0.7f64.cos()).abs() < 1e-15);
        assert!((x.cos().eps[0] + 0.7f64.sin()).abs() < 1e-15);
        assert!((x.powf(Dual::constant(2.5)).eps[0] - 2.5 * 0.7f64.powf(1.5)).abs() < 1e-14);
        assert!((x.abs().eps[0] - 1.0).abs() < 1e-15);
    }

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
