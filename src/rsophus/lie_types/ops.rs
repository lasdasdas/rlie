use crate::rsophus::lie_types::rsophus_lie::*;
use std::ops::Mul;
extern crate nalgebra;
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
    type Output = Self;
    fn mul(self, rhs: PointW<T>) -> Self {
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
pub struct CompositionProduct;
pub struct CompositoinQuaternion;

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive {
    fn comp(_rhs: ManifoldW<T>, _lhs: ManifoldW<T>) -> ManifoldW<T> {
        unimplemented!();
    }
}

/// Implementation for `CompositionTrait` for multiplicative groups
impl<T: LieTrait> CompositionTrait<T> for CompositionProduct
where
    T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
}

// impl CompositionTrait for CompositionProduct {}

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
