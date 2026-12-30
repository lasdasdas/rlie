//! Wrapper-to-wrapper conversions that share the same underlying storage.
//!
//! These are low-level escape hatches for reinterpreting one wrapper marker
//! over the same payload (for example a point carried by `SE3` versus one
//! carried by `SO3`). Prefer the typed algebra APIs where possible.

use crate::lie_types::lie::{LieTrait, Wrapper};

// Force wrapper into another wrapper where the underlying type is the same.
// For instance, a point3d (manifold se3) <-> point3d (manifoldSO3).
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

// The underlying type is shared (by reference).
pub trait ForceIntoRef<'a, T>: Sized {
    fn finto(self) -> &'a T;
}

impl<
    'a,
    M1: LieTrait,
    M2: LieTrait,
    T,
    LiePart1: crate::lie_types::lie::lie_part::LiePartMarker,
    LiePart2: crate::lie_types::lie::lie_part::LiePartMarker,
> ForceIntoRef<'a, Wrapper<T, M1, LiePart1>> for &'a Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> &'a Wrapper<T, M1, LiePart1> {
        // SAFETY:
        // - `Wrapper<T, M, LiePart>` is `#[repr(transparent)]` over a single `T`
        //   field (see `lie_types/lie.rs`), so its layout, size, alignment, and
        //   valid bit patterns are exactly those of `T`.
        // - Reinterpreting `Wrapper<T, M2, LiePart2>` as `Wrapper<T, M1, LiePart1>`
        //   therefore preserves layout/alignment and does not create an invalid `T`.
        // - The resulting reference has the same lifetime `'a` as the input.
        // - This is a low-level escape hatch: callers must only use it when the
        //   target marker meaning is valid for the carried value (e.g. same point
        //   representation under a different Lie marker).
        #[allow(clippy::ref_as_ptr)]
        unsafe {
            &*(self as *const Wrapper<T, M2, LiePart2>).cast::<Wrapper<T, M1, LiePart1>>()
        }
    }
}
