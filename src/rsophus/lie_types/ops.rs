#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::ops::Add;
use std::ops::Sub;

use crate::rsophus::lie_types::lie::{
    ActJacobianPointW, CompositionTrait, LieTrait, ManifoldW, PointW, Wrapper,
};

/// Implements multiplication as composition for all manifold types,
/// according to the spec of `CompositinT`.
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

/// Implements mul assign for all manifold types,
impl<T: LieTrait> std::ops::MulAssign<Self> for ManifoldW<T> {
    //TODO add mulassign in trait
    fn mul_assign(&mut self, rhs: Self) {
        // Mulassign uses Mul (or now)
        self.inner *= rhs.inner;
    }
}

/// Implements mul assign for all manifold-pt types,
impl<T: LieTrait> std::ops::MulAssign<ManifoldW<T>> for PointW<T> {
    fn mul_assign(&mut self, rhs: ManifoldW<T>) {
        *self = <T::CompositionT as CompositionTrait<T>>::comp_pt(rhs, *self);
    }
}

// There are three Composition methods implemented as a default by this library.
pub struct CompositionProductSpecial;
pub struct CompositionAdditive;
pub struct CompositionProductRotation;
pub struct CompositionQuaternion;

pub trait CompositionProductSpecialExtra<T: LieTrait> {
    fn get_rotation(rhs: ManifoldW<T>) -> ActJacobianPointW<T>;
    fn get_translation(rhs: ManifoldW<T>) -> PointW<T>;
}

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive
where
    T::ManifoldT: std::ops::Add<T::ManifoldT, Output = T::ManifoldT>
        + std::ops::Add<T::PointT, Output = T::PointT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner + lhs.inner)
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::<T>::new(rhs.inner + lhs.inner)
    }
}

/// Implementation for `CompositionTraitSpecial` for multiplicative groups
impl<T> CompositionTrait<T> for CompositionProductSpecial
where
    T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
    T::ActJacobianPointT: std::ops::Mul<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::Add<T::PointT, Output = T::PointT> + std::fmt::Debug,
    T: LieTrait + CompositionProductSpecialExtra<T> + std::fmt::Debug,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }

    //TODO this is garbage
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        let r = T::get_rotation(rhs);
        let t: PointW<T> = T::get_translation(rhs);
        ((*r.as_inner() * *lhs.as_inner()) + t.into_inner()).into()
    }
}

//
// NON composition operations. These operations are not use related
// to composition and are implemented clobally for all types. Negation, jacobian
// multiplication and so on.

impl<U, M, LiePart> std::ops::Neg for Wrapper<U, M, LiePart>
where
    M: LieTrait,
    U: std::ops::Neg<Output = U>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.into_inner())
    }
}

impl<U, M, LiePart> Add for Wrapper<U, M, LiePart>
where
    M: LieTrait,
    U: std::ops::Add<Output = U>,
{
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() + rhs.into_inner())
    }
}

impl<U, M, LiePart> Sub for Wrapper<U, M, LiePart>
where
    M: LieTrait,
    U: std::ops::Sub<Output = U>,
{
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() - rhs.into_inner())
    }
}
