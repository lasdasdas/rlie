#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::ops::Add;
use std::ops::Sub;

use crate::lie_types::composition::CompositionTrait;
use crate::lie_types::lie::{JacobianW, LieTrait, ManifoldW, PointW, Wrapper};

/// Manifold composition (`self * rhs`).
impl<T: LieTrait> std::ops::Mul<Self> for ManifoldW<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        <T::CompositionT as CompositionTrait<T>>::comp(self, rhs)
    }
}

impl<T: LieTrait> std::ops::Mul<PointW<T>> for ManifoldW<T> {
    type Output = PointW<T>;
    fn mul(self, rhs: PointW<T>) -> PointW<T> {
        <T::CompositionT as CompositionTrait<T>>::comp_pt(self, rhs)
    }
}

/// Matrix product of two jacobian blocks of the same Lie type.
impl<T: LieTrait> std::ops::Mul for JacobianW<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(*self.as_inner() * *rhs.as_inner())
    }
}

/// Implements mul assign for all manifold types,
impl<T: LieTrait> std::ops::MulAssign<Self> for ManifoldW<T> {
    fn mul_assign(&mut self, rhs: Self) {
        <T::CompositionT as CompositionTrait<T>>::comp_assign(self, rhs);
    }
}

/// Implements mul assign for all manifold-pt types,
impl<T: LieTrait> std::ops::MulAssign<ManifoldW<T>> for PointW<T> {
    fn mul_assign(&mut self, rhs: ManifoldW<T>) {
        <T::CompositionT as CompositionTrait<T>>::comp_pt_assign(self, rhs);
    }
}

// Non-composition operations, implemented for all wrapper types.

impl<U, M, LiePart> std::ops::Neg for Wrapper<U, M, LiePart>
where
    U: std::ops::Neg<Output = U>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.into_inner())
    }
}

impl<U, M, LiePart> Add for Wrapper<U, M, LiePart>
where
    U: std::ops::Add<Output = U>,
{
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() + rhs.into_inner())
    }
}

impl<U, M, LiePart> Sub for Wrapper<U, M, LiePart>
where
    U: std::ops::Sub<Output = U>,
{
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() - rhs.into_inner())
    }
}
