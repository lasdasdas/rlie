//! Scalar abstraction over the Lie types.
//!
//! The Lie groups are written once over a scalar `S`: `f64` for the production
//! path, [`Dual`] for automatic differentiation. A dual number carries a value
//! plus one derivative, and the arithmetic below propagates it through the
//! chain rule (`ε² = 0`), so a residual written over `S` differentiates itself.
//!
//! # f64 interop boundary
//!
//! [`LieScalar`] captures scalar-generic math needed by Lie formulas. f64-only
//! interop is split into small traits so generic math does not require an
//! f64-literal or strided-f64 memory layout:
//! - [`RealLift`] lifts an `f64` literal/measurement into the scalar (used by
//!   generic formulas and by f64->scalar construction).
//! - [`RealPart`] observes the real (`f64`) part of a scalar (used for
//!   norms/debug/validation at boundaries).
//! - [`F64View`] exposes a borrowed `f64` view of scalar storage (used only by
//!   solver/IO f64 conversion).
//!
//! [`LieScalar`] intentionally does not require these interop traits; callers
//! add them only at the boundaries that need them.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use num_traits::{One, Zero};

/// Default small-angle threshold for f64 Lie formulas.
pub const LIE_EPS_F64: f64 = 1e-8;

/// Lift an `f64` real value into a scalar.
///
/// This is the explicit "real constant / measurement lift" boundary: generic Lie
/// formulas use it to construct scalar constants, and f64 interop uses it to
/// rebuild storage from dynamic `f64` data.
pub trait RealLift: Copy {
    fn from_f64(value: f64) -> Self;
}

/// Observe the real (`f64`) part of a scalar.
///
/// This is an f64-interop observation (used for norms/debug/validation), not a
/// layout view of storage.
pub trait RealPart: Copy {
    fn real_f64(self) -> f64;
}

/// Borrow scalar storage as `f64` data for the solver/IO boundary.
///
/// Returns `(data, stride)` where `data[i * stride]` is the real part of value
/// `i`. This is f64-layout interop and is intentionally *not* required for
/// scalar-generic Lie math.
pub trait F64View {
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize)
    where
        Self: Sized;
}

/// Scalar the Lie groups can be instantiated over.
///
/// Only the operations generic Lie formulas use are required; `f64` and [`Dual`]
/// both provide them. f64 interop is intentionally *not* part of this trait:
/// - [`RealLift`] lifts an `f64` constant/measurement into the scalar
/// - [`RealPart`] observes the real part as `f64`
/// - [`F64View`] exposes a borrowed strided `f64` view (solver/IO boundary)
///
/// Generic Lie formulas that need real constants should bound on
/// `LieScalar + RealLift + RealPart`; solver/IO boundaries additionally bound on
/// `RealPart`/`F64View` as needed.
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
    /// True when a reciprocal exists (for `Dual`, its real part is nonzero).
    fn is_invertible(self) -> bool;

    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn acos(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn sqrt(self) -> Self;
    fn ln(self) -> Self;

    /// Threshold under which angle-based formulas switch to their series.
    fn eps() -> Self
    where
        Self: RealLift,
    {
        Self::from_f64(LIE_EPS_F64)
    }

    /// Clamp to `[-1, 1]`, as `acos` arguments need.
    ///
    /// Values outside the interval are projected to the nearest constant
    /// endpoint (derivative zero); exact boundary values are left unchanged.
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

impl RealLift for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}

impl RealPart for f64 {
    fn real_f64(self) -> f64 {
        self
    }
}

impl F64View for f64 {
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize) {
        (values, 1)
    }
}

impl LieScalar for f64 {
    fn is_invertible(self) -> bool {
        self != 0.0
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
    /// Lexicographic ordering over `(re, eps)` for consistency with `PartialEq`.
    ///
    /// Note: this is a mathematical convenience, not a total domain order for NaN.
    /// Callers that need value-only comparison should compare `.re` explicitly.
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        match self.re.partial_cmp(&other.re) {
            Some(core::cmp::Ordering::Equal) => self.eps.partial_cmp(&other.eps),
            other => other,
        }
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
        if rhs.re == 0.0 {
            // Preserve invalid-domain visibility in release (no silent finite result).
            return Self::new(f64::NAN, f64::NAN);
        }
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

impl RealLift for Dual {
    fn from_f64(value: f64) -> Self {
        Self::constant(value)
    }
}

impl RealPart for Dual {
    fn real_f64(self) -> f64 {
        self.re
    }
}

impl F64View for Dual {
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize) {
        // SAFETY: `Dual` is `#[repr(C)]` with two `f64` fields, so its layout is
        // `[re, eps]` with alignment `align_of::<f64>()` and no padding.
        // Reinterpreting the buffer as `[f64]` of twice the length is sound;
        // the real parts are the even-indexed entries, hence stride 2.
        let flat =
            unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len() * 2) };
        (flat, 2)
    }
}

impl LieScalar for Dual {
    fn is_invertible(self) -> bool {
        self.re != 0.0
    }
    fn sin(self) -> Self {
        Self::new(self.re.sin(), self.eps * self.re.cos())
    }
    fn cos(self) -> Self {
        Self::new(self.re.cos(), -self.eps * self.re.sin())
    }
    /// Value clamp only: values outside `[-1, 1]` become constant endpoints;
    /// exact boundary values retain their derivative.
    fn clamp_unit(self) -> Self {
        if self.re > 1.0 {
            Self::constant(1.0)
        } else if self.re < -1.0 {
            Self::constant(-1.0)
        } else {
            self
        }
    }
    fn acos(self) -> Self {
        if !(-1.0..=1.0).contains(&self.re) {
            return Self::new(f64::NAN, f64::NAN);
        }
        if 1.0 - self.re * self.re == 0.0 {
            if self.eps != 0.0 {
                return Self::new(self.re.acos(), f64::NAN);
            }
            return Self::constant(self.re.acos());
        }
        let denom = (1.0 - self.re * self.re).sqrt();
        Self::new(self.re.acos(), -self.eps / denom)
    }
    fn atan2(self, x: Self) -> Self {
        let denom = x.re * x.re + self.re * self.re;
        if denom == 0.0 {
            return Self::new(f64::NAN, f64::NAN);
        }
        Self::new(
            self.re.atan2(x.re),
            (x.re * self.eps - self.re * x.eps) / denom,
        )
    }
    fn sqrt(self) -> Self {
        if self.re < 0.0 {
            return Self::new(f64::NAN, f64::NAN);
        }
        if self.re == 0.0 {
            if self.eps != 0.0 {
                return Self::new(0.0, f64::NAN);
            }
            return Self::constant(0.0);
        }
        let root = self.re.sqrt();
        Self::new(root, self.eps / (2.0 * root))
    }
    fn ln(self) -> Self {
        if self.re <= 0.0 {
            return Self::new(f64::NAN, f64::NAN);
        }
        Self::new(self.re.ln(), self.eps / self.re)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_sqrt_allows_constant_zero() {
        let z = Dual::sqrt(Dual::constant(0.0));
        assert_eq!(z, Dual::constant(0.0));

        let x = Dual::sqrt(Dual::seed(4.0));
        assert_eq!(x.re, 2.0);
        assert_eq!(x.eps, 0.25);
    }

    #[test]
    fn dual_acos_allows_constant_endpoints() {
        assert_eq!(Dual::acos(Dual::constant(1.0)), Dual::constant(0.0));
        assert!((Dual::acos(Dual::constant(-1.0)).re - core::f64::consts::PI).abs() < 1e-12);

        // Interior value and derivative.
        let x = Dual::acos(Dual::new(0.5, 1.0));
        assert!((x.re - core::f64::consts::FRAC_PI_3).abs() < 1e-12);
        assert!((x.eps + 2.0 / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn dual_ln_and_div_derivatives() {
        let l = Dual::ln(Dual::seed(2.0));
        assert_eq!(l.re, 2.0_f64.ln());
        assert_eq!(l.eps, 0.5);

        let q = Dual::seed(1.0) / Dual::new(2.0, 3.0);
        assert_eq!(q.re, 0.5);
        // (1*2 - 1*3) / 4 = -0.25
        assert_eq!(q.eps, -0.25);
    }

    #[test]
    fn dual_atan2_derivative() {
        let a = Dual::new(1.0, 1.0).atan2(Dual::new(1.0, 0.0));
        assert!((a.re - core::f64::consts::FRAC_PI_4).abs() < 1e-12);
        assert_eq!(a.eps, 0.5);
    }

    #[test]
    fn dual_clamp_unit_boundary_policy() {
        let inside = Dual::new(1.0, 2.0);
        assert_eq!(inside.clamp_unit(), Dual::new(1.0, 2.0));
        assert_eq!(Dual::new(-1.0, 3.0).clamp_unit(), Dual::new(-1.0, 3.0));
        assert_eq!(Dual::new(1.5, 2.0).clamp_unit(), Dual::constant(1.0));
        assert_eq!(Dual::new(-1.5, 2.0).clamp_unit(), Dual::constant(-1.0));
    }

    #[test]
    fn dual_ord_is_consistent_with_partial_eq() {
        assert!(Dual::new(1.0, -5.0) < Dual::new(2.0, 100.0));
        // Same real part but different epsilon: ordering is lexicographic (consistent with PartialEq).
        assert_eq!(
            Dual::new(1.0, 2.0).partial_cmp(&Dual::new(1.0, 3.0)),
            Some(core::cmp::Ordering::Less)
        );
    }

    #[test]
    fn dual_is_invertible_checks_real_part() {
        assert!(!Dual::constant(0.0).is_invertible());
        assert!(!Dual::seed(0.0).is_invertible());
        assert!(Dual::new(1.0, 0.0).is_invertible());
    }

    #[test]
    fn dual_sqrt_seeded_zero_returns_nan_derivative() {
        let z = Dual::sqrt(Dual::seed(0.0));
        assert_eq!(z.re, 0.0);
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_sqrt_negative_returns_nan() {
        let z = Dual::sqrt(Dual::constant(-1.0));
        assert!(z.re.is_nan());
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_acos_seeded_boundary_returns_nan_derivative() {
        let z = Dual::acos(Dual::seed(-1.0));
        assert!((z.re - core::f64::consts::PI).abs() < 1e-12);
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_acos_outside_domain_returns_nan() {
        let z = Dual::acos(Dual::constant(1.5));
        assert!(z.re.is_nan());
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_ln_nonpositive_returns_nan() {
        let z = Dual::ln(Dual::constant(0.0));
        assert!(z.re.is_nan());
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_div_zero_returns_nan() {
        let z = Dual::constant(1.0) / Dual::constant(0.0);
        assert!(z.re.is_nan());
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_atan2_origin_returns_nan() {
        let z = Dual::constant(0.0).atan2(Dual::constant(0.0));
        assert!(z.re.is_nan());
        assert!(z.eps.is_nan());
    }

    #[test]
    fn dual_as_f64_strided_exposes_real_parts() {
        let values = [Dual::new(1.0, 2.0), Dual::new(3.0, 4.0)];
        let (flat, stride) = <Dual as F64View>::as_f64_strided(&values);
        assert_eq!(stride, 2);
        assert_eq!(flat, &[1.0, 2.0, 3.0, 4.0]);
        // Real parts are at even indices.
        assert_eq!(flat[0], 1.0);
        assert_eq!(flat[2], 3.0);
    }

    #[test]
    fn dual_as_f64_strided_empty() {
        let values: [Dual; 0] = [];
        let (flat, stride) = <Dual as F64View>::as_f64_strided(&values);
        assert_eq!(stride, 2);
        assert!(flat.is_empty());
    }

    #[test]
    fn interop_traits_are_separable_bounds() {
        fn lift<S: RealLift>(v: f64) -> S {
            S::from_f64(v)
        }
        fn observe<S: RealPart>(v: S) -> f64 {
            v.real_f64()
        }
        fn view<S: F64View>(values: &[S]) -> (&[f64], usize) {
            S::as_f64_strided(values)
        }

        let d: Dual = lift(2.5);
        assert_eq!(observe(d), 2.5);
        let (flat, stride) = view(core::slice::from_ref(&d));
        assert_eq!(stride, 2);
        assert_eq!(flat[0], 2.5);
    }
}
