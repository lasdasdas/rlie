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
//! interop (lifting real literals, and viewing storage as `f64` for the solver
//! boundary) is split into small traits so generic math does not require a
//! strided-f64 memory layout:
//! - [`RealLift`] lifts an `f64` literal/measurement into the scalar (used by
//!   generic formulas and by f64->scalar construction).
//! - [`F64View`] exposes a borrowed `f64` view of scalar storage (used only by
//!   solver/IO f64 conversion).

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
/// `LieScalar + RealLift + RealPart + 'static`; solver/IO boundaries additionally bound on
/// `RealPart`/`F64View` as needed.
pub trait LieScalar:
    Copy
    + PartialOrd
    + core::fmt::Debug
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
{
    /// True when a reciprocal exists (for `Dual`, its real part is nonzero).
    fn is_invertible(self) -> bool;

    #[must_use]
    fn sin(self) -> Self;
    #[must_use]
    fn cos(self) -> Self;
    #[must_use]
    fn acos(self) -> Self;
    #[must_use]
    fn atan2(self, x: Self) -> Self;
    #[must_use]
    fn sqrt(self) -> Self;
    #[must_use]
    fn ln(self) -> Self;

    /// Threshold under which angle-based formulas switch to their series.
    #[must_use]
    fn eps() -> Self
    where
        Self: RealLift,
    {
        Self::from_f64(LIE_EPS_F64)
    }

    /// Clamp to `[-1, 1]`, as `acos` arguments need.
    ///
    /// Values outside the interval are projected to the nearest endpoint.
    /// Exact boundary/inside values are left unchanged. Scalar-specific impls
    /// may preserve derivative lanes for small roundoff overshoots.
    #[must_use]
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
        Self::sin(self)
    }
    fn cos(self) -> Self {
        Self::cos(self)
    }
    fn acos(self) -> Self {
        Self::acos(self)
    }
    fn atan2(self, x: Self) -> Self {
        Self::atan2(self, x)
    }
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    fn ln(self) -> Self {
        Self::ln(self)
    }
}

/// Fused multiply-add only when the compilation target has hardware FMA.
///
/// On baseline x86-64, `f64::mul_add` lowers to a software libm call, which is
/// disproportionately expensive inside `DualN` lane loops.
#[inline(always)]
#[allow(clippy::inline_always)] // Must inline into generic DualN monomorphizations to avoid FMA calls.
#[allow(clippy::suboptimal_flops)] // Plain mul+add avoids software FMA calls on non-FMA targets.
fn mul_add_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

/// Forward-mode dual number: `re + sum eps[l]·ε_l`, with `ε_i*ε_j = 0`.
///
/// `N` is the number of derivative lanes propagated in one evaluation. The
/// default 1-lane form (`Dual = DualN<1>`) preserves the original single-
/// component AD behavior; `N > 1` enables multi-lane Jacobian batching.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualN<const N: usize> {
    pub re: f64,
    pub eps: [f64; N],
}

/// Single-lane dual number (backward-compatible default).
pub type Dual = DualN<1>;

// Guard the `[re, eps...]` layout that `as_f64_strided` relies on.
const fn assert_dualn_layout<const N: usize>() {
    assert!(core::mem::size_of::<DualN<N>>() == (1 + N) * core::mem::size_of::<f64>());
    assert!(core::mem::align_of::<DualN<N>>() == core::mem::align_of::<f64>());
    assert!(core::mem::offset_of!(DualN<N>, re) == 0);
    assert!(core::mem::offset_of!(DualN<N>, eps) == core::mem::size_of::<f64>());
}
const _: () = assert_dualn_layout::<1>();
const _: () = assert_dualn_layout::<2>();
const _: () = assert_dualn_layout::<4>();
const _: () = assert_dualn_layout::<8>();

impl<const N: usize> Default for DualN<N> {
    fn default() -> Self {
        Self::constant_n(0.0)
    }
}

impl<const N: usize> DualN<N> {
    #[must_use]
    pub const fn from_lanes(re: f64, eps: [f64; N]) -> Self {
        Self { re, eps }
    }

    /// A constant: no derivative in any lane.
    #[must_use]
    pub const fn constant_n(re: f64) -> Self {
        Self { re, eps: [0.0; N] }
    }

    /// Seed lane `lane` with derivative one.
    ///
    /// # Panics
    ///
    /// Panics if `lane >= N`.
    #[must_use]
    pub fn seed_lane(re: f64, lane: usize) -> Self {
        assert!(lane < N, "dual lane {lane} out of range for N={N}");
        let mut eps = [0.0; N];
        eps[lane] = 1.0;
        Self { re, eps }
    }

    #[must_use]
    pub const fn eps_lane(&self, lane: usize) -> f64 {
        self.eps[lane]
    }

    #[must_use]
    pub const fn lanes(&self) -> usize {
        N
    }

    #[inline]
    fn map_lanes(self, re: f64, f: impl Fn(f64) -> f64) -> Self {
        let mut eps = [0.0; N];
        let mut i = 0;
        while i < N {
            eps[i] = f(self.eps[i]);
            i += 1;
        }
        Self { re, eps }
    }

    #[inline]
    fn zip_lanes(self, rhs: Self, re: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        let mut eps = [0.0; N];
        let mut i = 0;
        while i < N {
            eps[i] = f(self.eps[i], rhs.eps[i]);
            i += 1;
        }
        Self { re, eps }
    }
}

impl DualN<1> {
    #[must_use]
    pub const fn new(re: f64, eps: f64) -> Self {
        Self { re, eps: [eps] }
    }

    /// A constant: no derivative.
    #[must_use]
    pub const fn constant(re: f64) -> Self {
        Self { re, eps: [0.0] }
    }

    /// The independent variable: derivative one (lane 0).
    #[must_use]
    pub const fn seed(re: f64) -> Self {
        Self { re, eps: [1.0] }
    }
}

impl<const N: usize> core::fmt::Display for DualN<N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.re)
    }
}

impl<const N: usize> PartialOrd for DualN<N> {
    /// Value-only ordering by the real part.
    ///
    /// This intentionally ignores derivative lanes so branch decisions on dual
    /// values (e.g. Lie small-angle thresholds) do not depend on which lane is
    /// seeded. It is therefore not consistent with `PartialEq` when real parts
    /// are equal but derivative lanes differ.
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        self.re.partial_cmp(&other.re)
    }
}

impl<const N: usize> Add for DualN<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.zip_lanes(rhs, self.re + rhs.re, |a, b| a + b)
    }
}

impl<const N: usize> Sub for DualN<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.zip_lanes(rhs, self.re - rhs.re, |a, b| a - b)
    }
}

impl<const N: usize> Mul for DualN<N> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.zip_lanes(rhs, self.re * rhs.re, |a, b| {
            mul_add_f64(self.re, b, a * rhs.re)
        })
    }
}

impl<const N: usize> Div for DualN<N> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if rhs.re == 0.0 {
            // Preserve invalid-domain visibility in release (no silent finite result).
            return Self::from_lanes(f64::NAN, [f64::NAN; N]);
        }
        let denom = rhs.re * rhs.re;
        self.zip_lanes(rhs, self.re / rhs.re, |a, b| {
            mul_add_f64(a, rhs.re, -(self.re * b)) / denom
        })
    }
}

impl<const N: usize> Neg for DualN<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.map_lanes(-self.re, |a| -a)
    }
}

impl<const N: usize> AddAssign for DualN<N> {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl<const N: usize> SubAssign for DualN<N> {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl<const N: usize> MulAssign for DualN<N> {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<const N: usize> DivAssign for DualN<N> {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<const N: usize> Zero for DualN<N> {
    fn zero() -> Self {
        Self::constant_n(0.0)
    }
    fn is_zero(&self) -> bool {
        self.re == 0.0 && self.eps.iter().all(|e| *e == 0.0)
    }
}

impl<const N: usize> One for DualN<N> {
    fn one() -> Self {
        Self::constant_n(1.0)
    }
}

impl<const N: usize> RealLift for DualN<N> {
    fn from_f64(value: f64) -> Self {
        Self::constant_n(value)
    }
}

impl<const N: usize> RealPart for DualN<N> {
    fn real_f64(self) -> f64 {
        self.re
    }
}

impl<const N: usize> F64View for DualN<N> {
    fn as_f64_strided(values: &[Self]) -> (&[f64], usize) {
        // SAFETY: `DualN<N>` is `#[repr(C)]` with `re: f64` followed by `eps: [f64; N]`,
        // so its layout is contiguous f64 lanes `[re, eps0, ..., epsN-1]` with
        // alignment `align_of::<f64>()` and no padding. Layout is asserted at
        // compile time for common N (1,2,4,8) and debug-checked here for all N.
        debug_assert_eq!(
            core::mem::size_of::<Self>(),
            (1 + N) * core::mem::size_of::<f64>()
        );
        debug_assert_eq!(core::mem::align_of::<Self>(), core::mem::align_of::<f64>());
        let flat = unsafe {
            core::slice::from_raw_parts(values.as_ptr().cast::<f64>(), values.len() * (1 + N))
        };
        (flat, 1 + N)
    }
}

impl<const N: usize> LieScalar for DualN<N> {
    fn is_invertible(self) -> bool {
        self.re != 0.0
    }
    fn sin(self) -> Self {
        let c = self.re.cos();
        self.map_lanes(self.re.sin(), |e| e * c)
    }
    fn cos(self) -> Self {
        let s = self.re.sin();
        self.map_lanes(self.re.cos(), |e| -e * s)
    }
    /// Clamp to `[-1, 1]`.
    ///
    /// Small roundoff overshoots clamp the real part but preserve derivative
    /// lanes; large overshoots saturate to a constant endpoint.
    fn clamp_unit(self) -> Self {
        if self.re > 1.0 {
            if self.re <= 1.0 + 1e-6 {
                Self::from_lanes(1.0, self.eps)
            } else {
                Self::constant_n(1.0)
            }
        } else if self.re < -1.0 {
            if self.re >= -1.0 - 1e-6 {
                Self::from_lanes(-1.0, self.eps)
            } else {
                Self::constant_n(-1.0)
            }
        } else {
            self
        }
    }
    fn acos(self) -> Self {
        if !(-1.0..=1.0).contains(&self.re) {
            return Self::from_lanes(f64::NAN, [f64::NAN; N]);
        }
        if mul_add_f64(-self.re, self.re, 1.0) == 0.0 {
            // Endpoint derivative is singular; return constant endpoint to avoid
            // NaN poisoning in Lie computations.
            return Self::constant_n(self.re.acos());
        }
        let denom = mul_add_f64(-self.re, self.re, 1.0).sqrt();
        let re = self.re.acos();
        self.map_lanes(re, |e| -e / denom)
    }
    fn atan2(self, x: Self) -> Self {
        let denom = mul_add_f64(x.re, x.re, self.re * self.re);
        if denom == 0.0 {
            return Self::from_lanes(f64::NAN, [f64::NAN; N]);
        }
        let re = self.re.atan2(x.re);
        self.zip_lanes(x, re, |ye, xe| {
            mul_add_f64(x.re, ye, -(self.re * xe)) / denom
        })
    }
    fn sqrt(self) -> Self {
        if self.re < 0.0 {
            return Self::from_lanes(f64::NAN, [f64::NAN; N]);
        }
        if self.re == 0.0 {
            if self.eps.iter().any(|e| *e != 0.0) {
                return Self::from_lanes(0.0, [f64::NAN; N]);
            }
            return Self::constant_n(0.0);
        }
        let root = self.re.sqrt();
        let denom = 2.0 * root;
        self.map_lanes(root, |e| e / denom)
    }
    fn ln(self) -> Self {
        if self.re <= 0.0 {
            return Self::from_lanes(f64::NAN, [f64::NAN; N]);
        }
        let re = self.re.ln();
        self.map_lanes(re, |e| e / self.re)
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;

    #[test]
    fn dual_sqrt_allows_constant_zero() {
        let z = Dual::sqrt(Dual::constant(0.0));
        assert_eq!(z, Dual::constant(0.0));

        let x = Dual::sqrt(Dual::seed(4.0));
        assert_eq!(x.re, 2.0);
        assert_eq!(x.eps_lane(0), 0.25);
    }

    #[test]
    fn dual_acos_allows_constant_endpoints() {
        assert_eq!(Dual::acos(Dual::constant(1.0)), Dual::constant(0.0));
        assert!((Dual::acos(Dual::constant(-1.0)).re - core::f64::consts::PI).abs() < 1e-12);

        // Interior value and derivative.
        let x = Dual::acos(Dual::new(0.5, 1.0));
        assert!((x.re - core::f64::consts::FRAC_PI_3).abs() < 1e-12);
        assert!((x.eps_lane(0) + 2.0 / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn dual_ln_and_div_derivatives() {
        let l = Dual::ln(Dual::seed(2.0));
        assert_eq!(l.re, 2.0_f64.ln());
        assert_eq!(l.eps_lane(0), 0.5);

        let q = Dual::seed(1.0) / Dual::new(2.0, 3.0);
        assert_eq!(q.re, 0.5);
        // (1*2 - 1*3) / 4 = -0.25
        assert_eq!(q.eps_lane(0), -0.25);
    }

    #[test]
    fn dual_atan2_derivative() {
        let a = Dual::new(1.0, 1.0).atan2(Dual::new(1.0, 0.0));
        assert!((a.re - core::f64::consts::FRAC_PI_4).abs() < 1e-12);
        assert_eq!(a.eps_lane(0), 0.5);
    }

    #[test]
    fn dual_clamp_unit_boundary_policy() {
        let inside = Dual::new(1.0, 2.0);
        assert_eq!(inside.clamp_unit(), Dual::new(1.0, 2.0));
        assert_eq!(Dual::new(-1.0, 3.0).clamp_unit(), Dual::new(-1.0, 3.0));
        // Large overshoot: hard saturation.
        assert_eq!(Dual::new(1.5, 2.0).clamp_unit(), Dual::constant(1.0));
        assert_eq!(Dual::new(-1.5, 2.0).clamp_unit(), Dual::constant(-1.0));
        // Small roundoff overshoot: clamp real part, preserve derivative lanes.
        let overshoot = Dual::new(1.0 + 1e-12, 0.7);
        let clamped = overshoot.clamp_unit();
        assert_eq!(clamped.re, 1.0);
        assert_eq!(clamped.eps_lane(0), 0.7);
        let overshoot_neg = Dual::new(-1.0 - 1e-12, -0.3);
        let clamped_neg = overshoot_neg.clamp_unit();
        assert_eq!(clamped_neg.re, -1.0);
        assert_eq!(clamped_neg.eps_lane(0), -0.3);
    }

    #[test]
    fn dual_ord_is_value_only() {
        assert!(Dual::new(1.0, -5.0) < Dual::new(2.0, 100.0));
        // Same real part: value-only ordering ignores derivative lanes.
        assert_eq!(
            Dual::new(1.0, 2.0).partial_cmp(&Dual::new(1.0, 3.0)),
            Some(core::cmp::Ordering::Equal)
        );
        assert_eq!(
            Dual::new(1.0, -1.0).partial_cmp(&Dual::new(1.0, 1.0)),
            Some(core::cmp::Ordering::Equal)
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
        assert!(z.eps_lane(0).is_nan());
    }

    #[test]
    fn dual_sqrt_negative_returns_nan() {
        let z = Dual::sqrt(Dual::constant(-1.0));
        assert!(z.re.is_nan());
        assert!(z.eps_lane(0).is_nan());
    }

    #[test]
    fn dual_acos_seeded_boundary_returns_constant_endpoint() {
        let z = Dual::acos(Dual::seed(-1.0));
        assert!((z.re - core::f64::consts::PI).abs() < 1e-12);
        assert_eq!(z.eps_lane(0), 0.0);
    }

    #[test]
    fn dual_acos_outside_domain_returns_nan() {
        let z = Dual::acos(Dual::constant(1.5));
        assert!(z.re.is_nan());
        assert!(z.eps_lane(0).is_nan());
    }

    #[test]
    fn dual_ln_nonpositive_returns_nan() {
        let z = Dual::ln(Dual::constant(0.0));
        assert!(z.re.is_nan());
        assert!(z.eps_lane(0).is_nan());
    }

    #[test]
    fn dual_div_zero_returns_nan() {
        let z = Dual::constant(1.0) / Dual::constant(0.0);
        assert!(z.re.is_nan());
        assert!(z.eps_lane(0).is_nan());
    }

    #[test]
    fn dual_atan2_origin_returns_nan() {
        let z = Dual::constant(0.0).atan2(Dual::constant(0.0));
        assert!(z.re.is_nan());
        assert!(z.eps_lane(0).is_nan());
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

#[cfg(test)]
mod f32_prototype_tests {
    use super::{LieScalar, RealLift, RealPart};
    use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
    use num_traits::{One, Zero};

    // Prototype scalar: demonstrates the Lie math traits can be satisfied by a
    // non-f64 scalar. This is a newtype to avoid leaking a global `f32: LieScalar`
    // impl into the rest of the crate (which would create inference ambiguity).
    // It intentionally does NOT implement F64View (no zero-copy strided f64 view
    // exists for f32 storage), which is the concrete solver/IO boundary.
    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Default)]
    struct F32(f32);

    impl core::fmt::Display for F32 {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write!(f, "{}", self.0)
        }
    }
    impl Add for F32 {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0)
        }
    }
    impl Sub for F32 {
        type Output = Self;
        fn sub(self, rhs: Self) -> Self {
            Self(self.0 - rhs.0)
        }
    }
    impl Mul for F32 {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            Self(self.0 * rhs.0)
        }
    }
    impl Div for F32 {
        type Output = Self;
        fn div(self, rhs: Self) -> Self {
            Self(self.0 / rhs.0)
        }
    }
    impl Neg for F32 {
        type Output = Self;
        fn neg(self) -> Self {
            Self(-self.0)
        }
    }
    impl AddAssign for F32 {
        fn add_assign(&mut self, rhs: Self) {
            self.0 += rhs.0;
        }
    }
    impl SubAssign for F32 {
        fn sub_assign(&mut self, rhs: Self) {
            self.0 -= rhs.0;
        }
    }
    impl MulAssign for F32 {
        fn mul_assign(&mut self, rhs: Self) {
            self.0 *= rhs.0;
        }
    }
    impl DivAssign for F32 {
        fn div_assign(&mut self, rhs: Self) {
            self.0 /= rhs.0;
        }
    }
    impl Zero for F32 {
        fn zero() -> Self {
            Self(0.0)
        }
        fn is_zero(&self) -> bool {
            self.0 == 0.0
        }
    }
    impl One for F32 {
        fn one() -> Self {
            Self(1.0)
        }
    }

    impl RealLift for F32 {
        fn from_f64(value: f64) -> Self {
            #[allow(clippy::cast_possible_truncation)] // Intentional f32 prototype narrowing.
            Self(value as f32)
        }
    }
    impl RealPart for F32 {
        fn real_f64(self) -> f64 {
            f64::from(self.0)
        }
    }
    impl LieScalar for F32 {
        fn is_invertible(self) -> bool {
            self.0 != 0.0
        }
        fn sin(self) -> Self {
            Self(f32::sin(self.0))
        }
        fn cos(self) -> Self {
            Self(f32::cos(self.0))
        }
        fn acos(self) -> Self {
            Self(f32::acos(self.0))
        }
        fn atan2(self, x: Self) -> Self {
            Self(f32::atan2(self.0, x.0))
        }
        fn sqrt(self) -> Self {
            Self(f32::sqrt(self.0))
        }
        fn ln(self) -> Self {
            Self(f32::ln(self.0))
        }
    }

    #[test]
    fn f32_like_scalar_math_works() {
        let a = F32(0.5);
        let b = LieScalar::sin(a);
        let c = LieScalar::cos(a);
        let one = b * b + c * c;
        assert!((one.0 - 1.0).abs() < 1e-6);
        let x: F32 = RealLift::from_f64(1.25);
        assert!((RealPart::real_f64(x) - 1.25).abs() < 1e-6);
        assert!(LieScalar::is_invertible(x));
    }
}
