#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::ops::Add;
use std::ops::Sub;

use crate::lie_types::lie::{
    ActJacobianPointW, CompositionTrait, JacobianW, LieTrait, ManifoldW, PointW, Wrapper,
};

extern crate nalgebra as na;

extern crate nalgebra;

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

// There are three Composition methods implemented as a default by this library.
pub struct CompositionProductEuclidean;
pub struct CompositionAdditive;
pub struct CompositionProductRotation;
pub struct CompositionQuaternion;

//TODO: this composition will be used on the SE3Quat lie implementation.
//Corrections will be needed.
impl<T> CompositionTrait<T> for CompositionQuaternion
where
    T: LieTrait<ManifoldT = na::UnitQuaternion<f64>, PointT = na::Vector3<f64>>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::new(rhs.inner * lhs.inner)
    }

    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner *= rhs.inner;
    }

    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::new(rhs.inner * lhs.inner)
    }

    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        self_.inner = rhs.inner * self_.inner;
    }
}

pub trait CompositionProductEuclideanExtra<T: LieTrait> {
    fn get_rotation(rhs: ManifoldW<T>) -> ActJacobianPointW<T>;
    fn get_translation(rhs: ManifoldW<T>) -> PointW<T>;
}

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive
where
    T::ManifoldT: std::ops::Add<T::ManifoldT, Output = T::ManifoldT>
        + std::ops::AddAssign<T::ManifoldT>
        + std::ops::Add<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::AddAssign<T::ManifoldT> + From<T::ManifoldT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner + lhs.inner)
    }
    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner += rhs.inner;
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::<T>::new(rhs.inner + lhs.inner)
    }
    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        self_.inner += rhs.inner;
    }
}

/// Implementation for `CompositionTraitEuclidean` for multiplicative Euclidean groups
impl<T> CompositionTrait<T> for CompositionProductEuclidean
where
    T::ManifoldT:
        std::ops::Mul<T::ManifoldT, Output = T::ManifoldT> + std::ops::MulAssign<T::ManifoldT>,
    T::ActJacobianPointT: std::ops::Mul<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::Add<T::PointT, Output = T::PointT>
        + std::ops::AddAssign<T::PointT>
        + std::fmt::Debug,
    T: LieTrait + CompositionProductEuclideanExtra<T> + std::fmt::Debug,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }

    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner *= rhs.inner;
    }

    //TODO this is garbage
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        let r = T::get_rotation(rhs);
        let t: PointW<T> = T::get_translation(rhs);
        ((*r.as_inner() * *lhs.as_inner()) + t.into_inner()).into()
    }

    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        let r = T::get_rotation(rhs);
        let t: PointW<T> = T::get_translation(rhs);
        *self_ = ((*r.as_inner() * *self_.as_inner()) + t.into_inner()).into();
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
