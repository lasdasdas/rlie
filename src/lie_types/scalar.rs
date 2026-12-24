//! Scalar abstraction over the Lie types.
//!
//! The Lie groups are written once over a scalar `S`: `f64` for the production
//! path, [`Dual`] for automatic differentiation. A dual number carries a value
//! plus one derivative, and the arithmetic below propagates it through the
//! chain rule (`ε² = 0`), so a residual written over `S` differentiates itself.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use num_traits::{One, Zero};

/// Scalar the Lie groups can be instantiated over.
///
/// Only the handful of operations the generic Lie formulas use are required;
/// `f64` and [`Dual`] both provide them.
pub trait LieScalar:
    Copy
    + PartialOrd
    + core::fmt::Debug
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Zero
    + One
    + core::fmt::Display
    + Send
    + Sync
{
    /// Lift an `f64` literal such as `0.5` or `π`.
    fn from_f64(value: f64) -> Self;

    /// Back to `f64`, for the small-angle thresholds.
    fn to_f64(self) -> f64;

    /// True when both value and derivative vanish (for duals, `re == 0 &&
    /// eps == 0`; checking only the real part would drop derivative lanes).
    fn is_zero_scalar(self) -> bool;

    /// Borrow a slice as `f64` data plus the row stride (in `f64` elements)
    /// between consecutive entries of `values`.
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize);

    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn acos(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;

    /// Threshold under which angle-based formulas switch to their series.
    fn eps() -> Self {
        Self::from_f64(1.0e-8)
    }

    /// Clamp to `[-1, 1]`, as `acos` arguments need.
    fn clamp_unit(self) -> Self {
        if self > Self::one() {
            Self::one()
        } else if self < -Self::one() {
            -Self::one()
        } else {
            self
        }
    }
}

impl LieScalar for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn is_zero_scalar(self) -> bool {
        self == 0.0
    }
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize) {
        (values, 1)
    }
    fn sin(self) -> Self {
        f64::sin(self)
    }
    fn cos(self) -> Self {
        f64::cos(self)
    }
    fn acos(self) -> Self {
        f64::acos(self)
    }
    fn atan2(self, x: Self) -> Self {
        f64::atan2(self, x)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
}

/// Forward-mode dual number: `re + eps·ε`, with `ε² = 0`.
///
/// Used to differentiate a residual with respect to one tangent component at
/// a time: seed `eps = 1` on the input, read `eps` off the output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dual {
    pub re: f64,
    pub eps: f64,
}

// Guard the `[re, eps]` layout that `as_f64_strided` relies on.
const _: () = assert!(core::mem::size_of::<Dual>() == 2 * core::mem::size_of::<f64>());
const _: () = assert!(core::mem::align_of::<Dual>() == core::mem::align_of::<f64>());
const _: () = assert!(core::mem::offset_of!(Dual, re) == 0);
const _: () = assert!(core::mem::offset_of!(Dual, eps) == core::mem::size_of::<f64>());

impl Dual {
    pub const fn new(re: f64, eps: f64) -> Self {
        Self { re, eps }
    }

    /// A constant: no derivative.
    pub const fn constant(re: f64) -> Self {
        Self { re, eps: 0.0 }
    }

    /// The independent variable: derivative one.
    pub const fn seed(re: f64) -> Self {
        Self { re, eps: 1.0 }
    }
}

impl core::fmt::Display for Dual {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.re)
    }
}

impl PartialOrd for Dual {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.re.partial_cmp(&other.re)
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.eps + rhs.eps)
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.eps - rhs.eps)
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.re * rhs.re, self.re * rhs.eps + self.eps * rhs.re)
    }
}

impl Div for Dual {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(
            self.re / rhs.re,
            (self.eps * rhs.re - self.re * rhs.eps) / (rhs.re * rhs.re),
        )
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.eps)
    }
}

impl AddAssign for Dual {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Dual {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Dual {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for Dual {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Zero for Dual {
    fn zero() -> Self {
        Self::constant(0.0)
    }
    fn is_zero(&self) -> bool {
        self.re == 0.0 && self.eps == 0.0
    }
}

impl One for Dual {
    fn one() -> Self {
        Self::constant(1.0)
    }
}

impl LieScalar for Dual {
    fn from_f64(value: f64) -> Self {
        Self::constant(value)
    }
    fn to_f64(self) -> f64 {
        self.re
    }
    fn is_zero_scalar(self) -> bool {
        self.re == 0.0 && self.eps == 0.0
    }
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize) {
        // SAFETY: `Dual` is `#[repr(C)]` with two `f64` fields, so its layout is
        // `[re, eps]` with alignment `align_of::<f64>()` and no padding.
        // Reinterpreting the buffer as `[f64]` of twice the length is sound;
        // the real parts are the even-indexed entries, hence stride 2.
        let flat =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len() * 2) };
        (flat, 2)
    }
    fn sin(self) -> Self {
        Self::new(self.re.sin(), self.eps * self.re.cos())
    }
    fn cos(self) -> Self {
        Self::new(self.re.cos(), -self.eps * self.re.sin())
    }
    fn acos(self) -> Self {
        let denom = (1.0 - self.re * self.re).sqrt();
        Self::new(self.re.acos(), -self.eps / denom)
    }
    fn atan2(self, x: Self) -> Self {
        let denom = x.re * x.re + self.re * self.re;
        Self::new(
            self.re.atan2(x.re),
            (x.re * self.eps - self.re * x.eps) / denom,
        )
    }
    fn sqrt(self) -> Self {
        let root = self.re.sqrt();
        Self::new(root, self.eps / (2.0 * root))
    }
    fn ln(self) -> Self {
        Self::new(self.re.ln(), self.eps / self.re)
    }
}
