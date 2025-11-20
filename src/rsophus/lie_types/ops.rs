use crate::rsophus::lie_types::rsophus_lie::*;
use std::ops::Mul;
extern crate nalgebra;
use nalgebra as na;
/// Implements multiplication for all manifold types,
/// accorting to the spec of `CompositinT`.
impl<T: LieTrait> std::ops::Mul<Self> for ManifoldW<T> {
    //TODO add mulassign
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        <T::CompositionT as CompositionTrait<T>>::comp(self, rhs)
    }
}

impl<T: LieTrait> std::ops::Mul<PointW<T>> for ManifoldW<T> {
    //TODO add mulassign
    type Output = PointW<T>;
    fn mul(self, rhs: PointW<T>) -> PointW<T> {
        <T::CompositionT as CompositionTrait<T>>::comp_pt(self, rhs)
    }
}

/// Implements mul assign for all manifold types,
/// accorting to the spec of `CompositinT`.
impl<T: LieTrait> std::ops::MulAssign<Self> for ManifoldW<T> {
    fn mul_assign(&mut self, rhs: Self) {
        // Mulassign
        self.inner = self.inner * rhs.inner;
    }
}

// There are three Composition methods implemented as a default by this library.
pub struct CompositionAdditive;
pub struct CompositionProductSpecial;
pub struct CompositionProductRotation;
pub struct CompositoinQuaternion;

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive {
    fn comp(_rhs: ManifoldW<T>, _lhs: ManifoldW<T>) -> ManifoldW<T> {
        unimplemented!();
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        todo!();
    }
}

/// Implementation for `CompositionTraitSpecial` for multiplicative groups
impl<T: LieTrait> CompositionTrait<T> for CompositionProductSpecial
where
    T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
    T::ManifoldT: std::ops::Mul<T::PointT, Output = T::PointT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::<T>::new(rhs.inner * lhs.inner)
    }
}

struct DimensionGuard<const M: usize, const Q: usize>;

impl<const M: usize, const Q: usize> DimensionGuard<M, Q> {
    const CHECK: () = assert!(
        Q == M + 1,
        "CompositionProductRotation is designed for Points padded with a 1 at the end e.g [x0, x1, x2, 1]. Your dimensions do not match"
    );
}

/// Implementation for `CompositionTrait` for multiplicative groups
impl<T, const M: usize, const Q: usize> CompositionTrait<T> for CompositionProductRotation
where
    T: LieTrait<ManifoldT = na::SMatrix<f64, M, M>, PointT = na::SVector<f64, Q>>,
    T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
    // T::ManifoldT: std::ops::Mul<T::PointT, Output = T::PointT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        let _ = DimensionGuard::<M, Q>::CHECK;
        unimplemented!();
        // PointW::<T>::new(rhs.inner * lhs.inner)
    }
}

// impl CompositionTrait for CompositionProductSpecial {}

/// Blanket implementation for jacobians,
/// this is *not* composition, this is matrix multiplication
/// as composition is for only manifold members of the group.
impl<T, M> Mul for JacobianW<T>
where
    T: LieTrait<JacobianT = M>,
    for<'a> M: Mul<&'a M, Output = M> + Clone,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() * rhs.as_inner())
    }
}

impl<T, M> Mul<&JacobianW<T>> for JacobianW<T>
where
    T: LieTrait<JacobianT = M>,
    for<'a> M: Mul<&'a M, Output = M>,
{
    type Output = Self;
    fn mul(self, rhs: &JacobianW<T>) -> Self::Output {
        Self::new(self.into_inner() * rhs.as_inner())
    }
}

impl<T, M> Mul<JacobianW<T>> for &JacobianW<T>
where
    T: LieTrait<JacobianT = M>,
    for<'a> &'a M: Mul<&'a M, Output = M>,
{
    type Output = JacobianW<T>;
    fn mul(self, rhs: JacobianW<T>) -> Self::Output {
        JacobianW::new(self.as_inner() * rhs.as_inner())
    }
}

impl<T, M> Mul<&JacobianW<T>> for &JacobianW<T>
where
    T: LieTrait<JacobianT = M>,
    for<'a> &'a M: Mul<&'a M, Output = M>,
{
    type Output = JacobianW<T>;
    fn mul(self, rhs: &JacobianW<T>) -> Self::Output {
        JacobianW::new(self.as_inner() * rhs.as_inner())
    }
}

// automatically implement Neg `TangentW` where underlying
// allows it.
impl<T: LieTrait> std::ops::Neg for TangentW<T> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.into_inner())
    }
}

/// automatically implement Neg for `JacobianW` where underlying
// allows it.
impl<T: LieTrait> std::ops::Neg for JacobianW<T>
where
    T::JacobianT: std::ops::Neg<Output = T::JacobianT>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.into_inner())
    }
}
