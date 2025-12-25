#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::ops::Add;
use std::ops::Mul;
use std::ops::Sub;

use crate::rsophus::lie_types::lie::{
    ActJacobianPointW, CompositionTrait, LieTrait, LieWrapComponent, ManifoldW, PointW, Wrapper,
};

/// Implements multiplication as composition for all manifold types,
/// accorting to the spec of `CompositinT`.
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
        *self = *self * rhs;
    }
}
// TODO is this needed at all?
/// Implements mul assign for all manifold-pt types,
impl<T: LieTrait> std::ops::MulAssign<ManifoldW<T>> for PointW<T> {
    //TODO add mulassign in trait
    fn mul_assign(&mut self, rhs: ManifoldW<T>) {
        // Mulassign uses Mul (or now)
        *self = rhs * (*self);
    }
}

// There are three Composition methods implemented as a default by this library.
pub struct CompositionProductSpecial;
pub struct CompositionAdditive;
pub struct CompositionProductRotation;
pub struct CompositoinQuaternion;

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
// NON composition operations
//

impl<U, M, const E: usize> std::ops::Neg for Wrapper<U, M, E>
where
    M: LieTrait,
    U: Send + Sync + std::ops::Neg<Output = U>,
    Self: Send + Sync,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.into_inner())
    }
}

impl<U, M, const E: usize> Add for Wrapper<U, M, E>
where
    M: LieTrait,
    U: Send + Sync + std::ops::Add<Output = U>,
    Self: Send + Sync,
{
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() + rhs.into_inner())
    }
}

impl<U, M, const E: usize> Sub for Wrapper<U, M, E>
where
    M: LieTrait,
    U: Send + Sync + std::ops::Sub<Output = U>,
    Self: Send + Sync,
{
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.into_inner() - rhs.into_inner())
    }
}

macro_rules! auto_impl_mult {
    ($NA:expr, $NB:expr, $NC:expr) => {
        // value * value
        impl<A, B, M> Mul<Wrapper<B, M, $NB>> for Wrapper<A, M, $NA>
        where
            Self: Send + Sync,
            A: Send + Sync,
            A: Mul<B>,
            <A as Mul<B>>::Output: Send + Sync,
        {
            type Output = Wrapper<<A as Mul<B>>::Output, M, $NC>;

            fn mul(self, rhs: Wrapper<B, M, $NB>) -> Self::Output {
                Wrapper::new(self.inner * rhs.inner)
            }
        }

        //ref * value
        impl<'a, A, B, M> Mul<Wrapper<B, M, $NB>> for &'a Wrapper<A, M, $NA>
        where
            &'a A: Mul<B>,
            Self: Send + Sync,
            A: Send + Sync,
            A: Mul<B>,
            <&'a A as Mul<B>>::Output: Send + Sync,
        {
            type Output = Wrapper<<&'a A as Mul<B>>::Output, M, $NC>;

            fn mul(self, rhs: Wrapper<B, M, $NB>) -> Self::Output {
                Wrapper::new(&self.inner * rhs.inner)
            }
        }

        //value * ref
        impl<'b, A, B, M> Mul<&'b Wrapper<B, M, $NB>> for Wrapper<A, M, $NA>
        where
            A: Mul<&'b B>,
            Self: Send + Sync,
            A: Send + Sync,
            A: Mul<B>,
            <A as Mul<&'b B>>::Output: Send + Sync,
        {
            type Output = Wrapper<<A as Mul<&'b B>>::Output, M, $NC>;

            fn mul(self, rhs: &'b Wrapper<B, M, $NB>) -> Self::Output {
                Wrapper::new(self.inner * &rhs.inner)
            }
        }

        // // 4. Ref * Ref
        impl<'a, 'b, A, B, M> Mul<&'b Wrapper<B, M, $NB>> for &'a Wrapper<A, M, $NA>
        where
            A: Send + Sync,
            Self: Send + Sync,
            &'a A: Mul<&'b B>,
            <&'a A as Mul<&'b B>>::Output: Send + Sync,
        {
            type Output = Wrapper<<&'a A as Mul<&'b B>>::Output, M, $NC>;

            fn mul(self, rhs: &'b Wrapper<B, M, $NB>) -> Self::Output {
                Wrapper::new((&self.inner * &rhs.inner))
            }
        }
    };
}

// Blanket implementation for jacobians,
// this is *not* composition, this is matrix multiplication
// as composition is for only manifold members of the group.

auto_impl_mult!(
    { LieWrapComponent::JACOBIAN },
    { LieWrapComponent::JACOBIAN },
    { LieWrapComponent::JACOBIAN }
);

auto_impl_mult!(
    { LieWrapComponent::ACTJACOBIANMANIFOLD },
    { LieWrapComponent::ACTJACOBIANPOINT },
    { LieWrapComponent::ACTJACOBIANPOINT }
);
auto_impl_mult!(3, 5, 3);
