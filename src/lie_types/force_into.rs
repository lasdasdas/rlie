//! Wrapper-to-wrapper conversions that share the same underlying storage.
//!
//! These are low-level escape hatches for reinterpreting one wrapper marker
//! over the same payload (for example a point carried by `SE3` versus one
//! carried by `SO3`). Prefer the typed algebra APIs where possible.
//!
//! # API decision (see `ARCHITECTURE.md`, D7)
//!
//! `ForceInto` and `ForceIntoRef` are kept public as an explicitly documented
//! escape hatch: there are no internal callers, but external users with custom
//! Lie markers may need to reuse an existing payload across markers without
//! copying. The only `unsafe` operation in this module is the layout-preserving
//! pointer cast in [`ForceIntoRef::finto`], accompanied by a `SAFETY` proof and
//! dedicated tests. Callers remain responsible for the semantic contract: the
//! target marker's invariants must hold for the carried value.

use crate::lie_types::lie::{LieTrait, Wrapper};

// Force wrapper into another wrapper where the underlying type is the same.
// For instance, a point3d (manifold se3) <-> point3d (manifoldSO3).
/// Consume a wrapper and re-tag its storage with another Lie group / Lie part.
///
/// Both the source and target are [`Wrapper<T, M, LiePart>`] over the exact same
/// `T`, so this is a safe `Wrapper::new` / `Copy` conversion with no pointer
/// casts. Callers must still ensure the target marker's algebraic invariants
/// are appropriate for the payload before invoking marker-sensitive operations.
pub trait ForceInto<T>: Sized {
    fn finto(self) -> T;
}

impl<
    M1: LieTrait,
    M2: LieTrait,
    T,
    LiePart1: crate::lie_types::lie::lie_part::LiePartMarker,
    LiePart2: crate::lie_types::lie::lie_part::LiePartMarker,
> ForceInto<Wrapper<T, M1, LiePart1>> for Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        Wrapper::new(self.into_inner())
    }
}

impl<
    M1: LieTrait,
    M2: LieTrait,
    T,
    LiePart1: crate::lie_types::lie::lie_part::LiePartMarker,
    LiePart2: crate::lie_types::lie::lie_part::LiePartMarker,
> ForceInto<Wrapper<T, M1, LiePart1>> for &Wrapper<T, M2, LiePart2>
where
    T: Copy,
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        Wrapper::new(*self.as_inner())
    }
}

/// Borrow a wrapper's storage under another Lie group / Lie part without copying.
///
/// # Safety
///
/// The pointer cast performed by the implementation is layout-sound for every
/// `Wrapper<T, M, LiePart>` (see the `SAFETY` proof on the impl), but the
/// *semantic* contract is the caller's responsibility: the target `M1`/`LiePart1`
/// markers must be valid for the stored `T` value before using marker-dependent
/// APIs on the returned reference (e.g. rotation orthogonality, unit quaternion,
/// homogeneous padding). Do not use this escape hatch to bypass validation on
/// untrusted or mutated storage; construct the target wrapper explicitly instead.
pub trait ForceIntoRef<'a, T>: Sized {
    /// Reinterpret `self` as a shared reference to a differently marked wrapper.
    ///
    /// # Safety
    ///
    /// The caller must guarantee that the target marker's invariants hold for the
    /// underlying value before using marker-dependent APIs on the result. The
    /// layout, alignment, validity, and lifetime proof for the cast lives at the impl.
    unsafe fn finto_ref(self) -> &'a T;
}

// The underlying type is shared (by reference).
impl<
    'a,
    M1: LieTrait,
    M2: LieTrait,
    T,
    LiePart1: crate::lie_types::lie::lie_part::LiePartMarker,
    LiePart2: crate::lie_types::lie::lie_part::LiePartMarker,
> ForceIntoRef<'a, Wrapper<T, M1, LiePart1>> for &'a Wrapper<T, M2, LiePart2>
{
    unsafe fn finto_ref(self) -> &'a Wrapper<T, M1, LiePart1> {
        // SAFETY (memory/layout):
        // 1. Layout: `Wrapper<T, LieGroup, LiePart>` is `#[repr(transparent)]`
        //    over its single `inner: T` field (see `lie_types/lie.rs`). The
        //    `PhantomData<(LieGroup, LiePart)>` field is zero-sized and has no
        //    layout effect under `#[repr(transparent)]`. Therefore the size,
        //    alignment, field offset, and valid bit patterns of
        //    `Wrapper<T, M2, LiePart2>` and `Wrapper<T, M1, LiePart1>` are all
        //    exactly those of `T`.
        // 2. Validity: no new `T` is constructed. The bytes behind `self` are
        //    already a valid `T`, and `Wrapper` adds no validity invariant of
        //    its own, so interpreting them as `Wrapper<T, M1, LiePart1>` cannot
        //    create an invalid value.
        // 3. Provenance/alignment/lifetime: the pointer comes from a live,
        //    properly aligned `&'a` reference; `.cast()` preserves its address
        //    and provenance, and the returned reference has the same lifetime
        //    `'a`. Only a shared reference is produced, so no mutable aliasing
        //    is introduced.
        //
        // SAFETY (semantic, required from caller via this unsafe fn contract):
        // - The target marker meaning is valid for the carried value.
        #[allow(clippy::ref_as_ptr)]
        unsafe {
            &*(self as *const Wrapper<T, M2, LiePart2>).cast::<Wrapper<T, M1, LiePart1>>()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lie_types::lie::lie_part;
    use crate::lie_types::scalar::DualN;
    use crate::lie_types::se2::SE2;
    use crate::lie_types::se3::SE3;
    use nalgebra as na;

    type PointUnderSE3 = Wrapper<na::Vector3<f64>, SE3, lie_part::POINT>;
    type TangentUnderSE3 = Wrapper<na::Vector3<f64>, SE3, lie_part::TANGENT>;
    type PointUnderSE2 = Wrapper<na::Vector3<f64>, SE2, lie_part::POINT>;

    #[test]
    fn wrapper_layout_matches_inner() {
        assert_eq!(
            core::mem::size_of::<PointUnderSE3>(),
            core::mem::size_of::<na::Vector3<f64>>()
        );
        assert_eq!(
            core::mem::align_of::<PointUnderSE3>(),
            core::mem::align_of::<na::Vector3<f64>>()
        );
    }

    #[test]
    fn force_into_owned_preserves_payload() {
        let payload = na::Vector3::new(1.0, 2.0, 3.0);
        let src = PointUnderSE3::new(payload);
        let retagged: TangentUnderSE3 = src.finto();
        assert_eq!(retagged.as_inner(), &payload);
        // Re-tag the Lie group marker as well (same storage `T`).
        let other_group: PointUnderSE2 = retagged.finto();
        assert_eq!(other_group.into_inner(), payload);
    }

    #[test]
    fn force_into_from_shared_ref_copies_payload() {
        let payload = na::Vector3::new(4.0, 5.0, 6.0);
        let src = PointUnderSE3::new(payload);
        let retagged: TangentUnderSE3 = ForceInto::finto(src);
        assert_eq!(retagged.as_inner(), &payload);
        assert_eq!(src.as_inner(), &payload);
    }

    #[test]
    fn force_into_ref_reuses_same_allocation() {
        let payload = na::Vector3::new(7.0, 8.0, 9.0);
        let src = PointUnderSE3::new(payload);
        let expected_ptr = std::ptr::from_ref(src.as_inner());
        // SAFETY: same transparent payload layout; marker reinterpretation is the test's intent.
        let retagged: &TangentUnderSE3 = unsafe { ForceIntoRef::finto_ref(&src) };
        assert_eq!(retagged.as_inner(), &payload);
        assert_eq!(std::ptr::from_ref(retagged.as_inner()), expected_ptr);
        // The source remains intact and usable after the reinterpreted borrow.
        assert_eq!(src.as_inner(), retagged.as_inner());
    }

    #[test]
    fn force_into_ref_preserves_dual_payload() {
        type DualVec = na::Vector3<DualN<2>>;
        type DualPoint = Wrapper<DualVec, SE3, lie_part::POINT>;
        type DualTangent = Wrapper<DualVec, SE3, lie_part::TANGENT>;

        let mut payload = DualVec::zeros();
        payload[0] = DualN::from_lanes(1.5, [0.25, -0.5]);
        let src = DualPoint::new(payload);
        // SAFETY: same transparent payload layout; marker reinterpretation is the test's intent.
        let retagged: &DualTangent = unsafe { ForceIntoRef::finto_ref(&src) };
        assert_eq!(retagged.as_inner(), src.as_inner());
        let dual = retagged.as_inner()[0];
        assert!((dual.re - 1.5).abs() < 1e-12);
        assert!((dual.eps[0] - 0.25).abs() < 1e-12);
        assert!((dual.eps[1] + 0.5).abs() < 1e-12);
    }
}
