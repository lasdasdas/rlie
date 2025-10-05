#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]

use core::fmt;
use std::convert::From;

extern crate nalgebra;
use nalgebra as na;

// trait CompositionTrait {}

// Prelude: Matrix properties that we will need boilerplate
//

// Square matrix properties
// M: Matrix type itself
pub trait MatrixTrait {
    fn zeros() -> Self;
}

// Square matrix properties
// M: Matrix type itself
pub trait SqMatrixTrait: MatrixTrait {
    fn identity() -> Self;
    fn inverse(&self) -> Self;
}

pub trait CompositionTrait<T: LieTrait>: Sized {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T>;
    fn comp_assign(rhs: ManifoldW<T>) -> ManifoldW<T> {
        todo!();
    }
    fn pt_assign() {
        todo!();
    }
}

impl<T: na::ComplexField, const M: usize> SqMatrixTrait for na::SMatrix<T, M, M> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.clone().try_inverse().unwrap()
    }
}

impl<T: na::ComplexField, const M: usize, const N: usize> MatrixTrait for na::SMatrix<T, M, N> {
    fn zeros() -> Self {
        Self::zeros()
    }
}

macro_rules! wrappertype_na {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        /*
            Implements all square matrix traits for all wrappers methods
            underlying type implements SqMatrixTrait
        */
        impl<LieType: LieTrait> SqMatrixTrait for $wrapper_name<LieType>
        where
            LieType::$wrapped_type: SqMatrixTrait,
        {
            fn identity() -> Self {
                $wrapper_name::<LieType>::new(LieType::$wrapped_type::identity())
            }
            fn inverse(&self) -> Self {
                $wrapper_name::<LieType>::new(self.as_inner().inverse())
            }
        }

        /*
            Implements all matrix traits for all wrappers that use
            SMatrix
        */
        impl<LieType: LieTrait> MatrixTrait for $wrapper_name<LieType>
        where
            LieType::$wrapped_type: MatrixTrait,
        {
            fn zeros() -> Self {
                $wrapper_name::<LieType>::new(LieType::$wrapped_type::zeros())
            }
        }

        impl<LieType: LieTrait, T: na::ComplexField, const M: usize, const N: usize>
            From<na::SMatrix<T, M, N>> for $wrapper_name<LieType>
        where
            LieType: LieTrait<$wrapped_type = na::SMatrix<T, M, N>>,
        {
            fn from(inner: LieType::$wrapped_type) -> Self {
                $wrapper_name::new(inner)
            }
        }
    };
}
// This marcro will implement the fundamental methods
// for a LieWrapper.
// in the wrapper types:
// The structure itself.
// The strucutre itself
// new()
// into_inner()
macro_rules! wrappertype {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        /*
            Lie Wrapper: a structure that has name $wrapper_name, e.g.
            ManifoldW, AlgebraW, TangentW, that wrapps a type that belongs
            to a LieGroup $wrapped_type, e.g. ManifoldT, AlgebraT, TangentT
        */
        #[derive(Debug, Copy, Clone)]
        pub struct $wrapper_name<LieType: LieTrait> {
            pub inner: LieType::$wrapped_type,
        }

        impl<LieType: LieTrait + Sized> $wrapper_name<LieType> {
            pub fn new(inner: LieType::$wrapped_type) -> Self {
                $wrapper_name { inner }
            }

            pub fn into_inner(self) -> LieType::$wrapped_type {
                self.inner
            }

            pub fn as_inner(&self) -> LieType::$wrapped_type {
                self.inner
            }
        }
    };
}

wrappertype!(ManifoldW, ManifoldT);
wrappertype!(AlgebraW, AlgebraT);
wrappertype!(TangentW, TangentT);
wrappertype!(JacobianW, JacobianT);

wrappertype_na!(ManifoldW, ManifoldT);
wrappertype_na!(AlgebraW, AlgebraT);
wrappertype_na!(TangentW, TangentT);
wrappertype_na!(JacobianW, JacobianT);

//
// Defines the fundamental types of a LieGroup, you are meant to
// define the types as underlying.

// These are the actual functions to convert across types.
// They are all defined on the same trait, this will help with boilerplate
// once we start implmementing Groups
pub trait LieTrait: Sized + Copy + Clone {
    type ManifoldT: Copy
        + Clone
        + fmt::Display
        + SqMatrixTrait
        // Needed for composition
        + std::ops::Mul<Self::ManifoldT, Output = Self::ManifoldT>
        + std::ops::MulAssign<Self::ManifoldT>;

    type TangentT: Copy
        + Clone
        + fmt::Display
        // Needed for left-right jacobian trick
        + std::ops::Neg<Output = Self::TangentT>;

    type AlgebraT: Copy + Clone + fmt::Display + SqMatrixTrait;
    type JacobianT: Copy + Clone + SqMatrixTrait;

    type CompositionT: CompositionTrait<Self>;

    const EPS: f64 = 1e-6;
    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self>;
    fn right_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(&-*a)
    }
    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }
    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }

    fn new_m(a: Self::ManifoldT) -> ManifoldW<Self> {
        ManifoldW::<Self>::new(a)
    }

    fn new_t(a: Self::TangentT) -> TangentW<Self> {
        TangentW::<Self>::new(a)
    }

    fn new_a(a: Self::AlgebraT) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(a)
    }
}

pub trait FromTraitT {
    fn to_manifold<LieType>(&self) -> ManifoldW<LieType>
    where
        LieType: LieTrait<ManifoldT = Self>,
        Self: Sized + Copy,
    {
        ManifoldW::<LieType>::new(*self)
    }

    fn to_algebra<LieType>(&self) -> AlgebraW<LieType>
    where
        LieType: LieTrait<AlgebraT = Self>,
        Self: Sized + Copy,
    {
        AlgebraW::<LieType>::new(*self)
    }

    fn to_tangent<LieType>(&self) -> TangentW<LieType>
    where
        LieType: LieTrait<TangentT = Self>,
        Self: Sized + Copy,
    {
        TangentW::<LieType>::new(*self)
    }
}

impl<T> FromTraitT for T {}
// impl<const M: usize> FromTraitT for na::SMatrix<f64, M, M> {}

// Because I dont want to use the trait functions of the Lie Group to
// convert, I am implementing methods for the wrappers to call them.
// instead of LieGroup::log(manifold_wrapper) i want to be able to
// call manifold_wrapper.log()
//
// The Exp and Log conversions are implemented as log().vee() and hat().exp()
// there is no intended direct conversion.
//
// ManifoldU -> Underlying type of Manifold
// TangentU -> Underlying type of Tangent.
// AlgebraU -> Underlying type of Algebra.

impl<LieType: LieTrait> ManifoldW<LieType> {
    pub fn log(&self) -> AlgebraW<LieType> {
        LieType::log(self)
    }

    #[inline(always)]
    pub fn Log(&self) -> TangentW<LieType> {
        LieType::vee(&LieType::log(self))
    }

    #[inline(always)]
    pub fn adjoint(&self) -> JacobianW<LieType> {
        LieType::adjoint(self)
    }

    // Oboxplus
    #[inline(always)]
    pub fn delta_update(&mut self, d: TangentW<LieType>)
    where
        ManifoldW<LieType>: std::ops::MulAssign<ManifoldW<LieType>>,
    {
        // Wrong, needs to call comp_assign
        *self *= d.Exp();
    }
}

impl<LieType: LieTrait> AlgebraW<LieType> {
    #[inline(always)]
    pub fn exp(&self) -> ManifoldW<LieType> {
        LieType::exp(self)
    }

    #[inline(always)]
    pub fn vee(&self) -> TangentW<LieType> {
        LieType::vee(self)
    }
}

impl<LieType: LieTrait> TangentW<LieType> {
    #[inline(always)]
    pub fn Exp(&self) -> ManifoldW<LieType> {
        LieType::exp(&self.hat())
    }

    #[inline(always)]
    pub fn hat(&self) -> AlgebraW<LieType> {
        LieType::hat(self)
    }

    #[inline(always)]
    pub fn left_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self)
    }

    #[inline(always)]
    pub fn right_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(&Self::new(-self.inner))
    }

    #[inline(always)]
    pub fn right_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::right_jacobian(self).inverse()
    }
}

impl<T: LieTrait> std::ops::Mul<ManifoldW<T>> for ManifoldW<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        <T::CompositionT as CompositionTrait<T>>::comp(self, rhs)
    }
}

impl<T: LieTrait> std::ops::MulAssign<ManifoldW<T>> for ManifoldW<T> {
    fn mul_assign(&mut self, rhs: ManifoldW<T>) {
        // TODO wrong, compositiontrait should have a
        // Mulassign
        self.inner *= rhs.inner;
    }
}
pub struct CompositionAdditive;
pub struct CompositionProduct;
pub struct CompositoinQuaternion;

impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        unimplemented!();
    }
}

impl<T: LieTrait> CompositionTrait<T> for CompositionProduct
where
    T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
}
// impl CompositionTrait for CompositionProduct {}

// Implement composition automatically for all classes that
// 1. Are have composition over product.
// 2. Have the multiplication operator already implemented
// on their underlying classes.

// impl<T> std::ops::Mul<ManifoldW<T>> for ManifoldW<T>
// where
//     T: LieTrait<CompositionT = CompositionProduct>,
//     T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
// {
//     type Output = Self;
//     fn mul(self, rhs: Self) -> Self {
//         ManifoldW::<T>::new(self.as_inner() * rhs.as_inner())
//     }
// }

// impl<T> CompositionTrait for ManifoldW<T>
// where
//     T: LieTrait<CompositionT = CompositionProduct>,
//     T::ManifoldT: std::ops::Mul<T::ManifoldT, Output = T::ManifoldT>,
// {
//     fn comp(rhs: &ManifoldW<T>, lhs: &ManifoldW<T>) -> ManifoldW<T>;
// }

impl<T> std::ops::Mul<JacobianW<T>> for JacobianW<T>
where
    T: LieTrait<CompositionT = CompositionProduct>,
    T::JacobianT: std::ops::Mul<T::JacobianT, Output = T::JacobianT>,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        JacobianW::<T>::new(self.as_inner() * rhs.as_inner())
    }
}

//TODO: do additive

// automatically implement Neg where underlying allow
// allows it.
impl<T: LieTrait> std::ops::Neg for TangentW<T>
where
    T::TangentT: std::ops::Neg<Output = T::TangentT>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        TangentW::<T>::new(-self.into_inner())
    }
}

// automatically implement Neg where underlying allow
// allows it.
impl<T: LieTrait> std::ops::Neg for JacobianW<T>
where
    T::JacobianT: std::ops::Neg<Output = T::JacobianT>,
{
    type Output = Self;

    fn neg(self) -> Self::Output {
        JacobianW::<T>::new(-self.into_inner())
    }
}

// This is only to showcase transformations, should be deleted.
// or belong on testing
impl LieTrait for i32 {
    type ManifoldT = i32;
    type TangentT = i32;
    type AlgebraT = i32;
    type JacobianT = i32;
    type CompositionT = CompositionAdditive;

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
        unimplemented!()
    }

    fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
        unimplemented!()
    }

    fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }
}

impl<LieType: LieTrait> From<i32> for ManifoldW<LieType>
where
    LieType: LieTrait<ManifoldT = i32>,
{
    fn from(inner: LieType::ManifoldT) -> Self {
        ManifoldW::new(inner)
    }
}

impl MatrixTrait for i32 {
    fn zeros() -> Self {
        0
    }
}
impl SqMatrixTrait for i32 {
    fn identity() -> Self {
        1
    }
    fn inverse(&self) -> Self {
        *self
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn lie_types_helper() {
        // Three ways to construct a manifold wrapper

        // let m: <SE3 as LieTypes>::ManifoldT = na::SMatrix::<f64, 4, 4>::identity().into();
        // let m = SE3::new_m(&na::SMatrix::<f64, 4, 4>::identity());
        // let m = <SE3 as LieTypes>::ManifoldT::identity();
    }

    #[test]
    fn cvt_test() {
        let a_int: i32 = 3;
        let a_wrap: ManifoldW<i32> = a_int.to_manifold();
        let a_wrap2 = a_int.to_manifold::<i32>();
        //
        // // impl_wrappertype_traits -> new
        let test1 = ManifoldW::<i32>::new(a_int);
        // // impl_wrappertype_traits -> into_inner
        let test2 = a_wrap.into_inner();

        let a_wrap: ManifoldW<i32> = a_int.into();

        // impl_wrappertype_traits -> faux From
        let a_wrap: ManifoldW<i32> = a_int.to_manifold();

        // Hard cast: No hinting

        let a_wrap = a_int.to_manifold::<i32>();
    }
}
