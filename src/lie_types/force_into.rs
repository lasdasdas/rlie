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

impl<M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2> ForceInto<Wrapper<T, M1, LiePart1>>
    for Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> Wrapper<T, M1, LiePart1> {
        self.into_inner().into()
    }
}

impl<M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2> ForceInto<Wrapper<T, M1, LiePart1>>
    for &Wrapper<T, M2, LiePart2>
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

impl<'a, M1: LieTrait, M2: LieTrait, T, LiePart1, LiePart2>
    ForceIntoRef<'a, Wrapper<T, M1, LiePart1>> for &'a Wrapper<T, M2, LiePart2>
{
    fn finto(self) -> &'a Wrapper<T, M1, LiePart1> {
        #[allow(clippy::ref_as_ptr)]
        // Both Wrappers are of different type, but they are a transparent repr
        // of the same underlying type, so the conversion, despite using unsafe,
        // is ok.
        unsafe {
            &*(self as *const Wrapper<T, M2, LiePart2>).cast::<Wrapper<T, M1, LiePart1>>()
        }
    }
}
