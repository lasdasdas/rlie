#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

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
    #[must_use]
    fn inverse(&self) -> Self;
}

/// Composition trait defines the interactions on a Lie Group over itself,
/// e.g. Maniold = Manifold $/cdot$ Manifold, and the group action w.r.t. a point.int
/// e.g. Point = Manifold * Point
pub trait CompositionTrait<T: LieTrait>: Sized {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T>;
    fn comp_assign(rhs: ManifoldW<T>) -> ManifoldW<T> {
        todo!();
    }
    fn pt_assign() {
        todo!();
    }
}

/// Blankent implementation for any square na\:\:\SMatrix.
impl<T: na::ComplexField, const M: usize> SqMatrixTrait for na::SMatrix<T, M, M> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.clone().try_inverse().unwrap()
    }
}

/// Blankent implementation for any na\:\:\SMatrix.
impl<T: na::ComplexField, const M: usize, const N: usize> MatrixTrait for na::SMatrix<T, M, N> {
    fn zeros() -> Self {
        Self::zeros()
    }
}

macro_rules! wrappertype_na {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        /// Implements all square matrix traits for all wrappers methods
        ///    underlying type implements  \SqMatrixTrait.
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
macro_rules! wrappertype {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        #[doc = concat!(
            "A structure named `", stringify!($wrapper_name), "` that wraps the associated type `",
            stringify!($wrapped_type),"` from the `LieTrait`.\n\n ",
        )]
        #[derive(Debug, Copy, Clone)]
        pub struct $wrapper_name<LieType: LieTrait> {
            pub inner: LieType::$wrapped_type,
        }

        impl<LieType: LieTrait + Sized> $wrapper_name<LieType> {
            pub const fn new(inner: LieType::$wrapped_type) -> Self {
                $wrapper_name { inner }
            }

            pub const fn into_inner(self) -> LieType::$wrapped_type {
                self.inner
            }

            pub const fn as_inner(&self) -> LieType::$wrapped_type {
                self.inner
            }
        }
    };
}

// Declare each Lie type wrapper and their basic functions
wrappertype!(ManifoldW, ManifoldT);
wrappertype!(AlgebraW, AlgebraT);
wrappertype!(TangentW, TangentT);
wrappertype!(JacobianW, JacobianT);

// Enable basic tools for all underlying nalgebra SMatrix types
wrappertype_na!(ManifoldW, ManifoldT);
wrappertype_na!(AlgebraW, AlgebraT);
wrappertype_na!(TangentW, TangentT);
wrappertype_na!(JacobianW, JacobianT);

// LieTrait defines the fundamental types of a LieGroup.
// Types are meant to be defined as the unerlying types,
// but they will be handled as wrappers using LieTrait properties.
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
    type JacobianT: Copy
        + Clone
        + SqMatrixTrait
        // Needed for jacobian composition
        + std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>;

    type CompositionT: CompositionTrait<Self>;

    const EPS: f64 = 1e-6;

    const OSIZE: usize; // Optimization parameters
    const USIZE: usize; // Underlying representation size
    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self>;
    fn right_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(&-*a)
    }
    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(a).inverse()
    }
    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::right_jacobian(a).inverse()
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

// These traits are meant to implement a manual
// conversion from unerlying to wrapper type all wrapper types.
pub trait ToTraitT {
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

    fn to_jacobian<LieType>(&self) -> JacobianW<LieType>
    where
        LieType: LieTrait<JacobianT = Self>,
        Self: Sized + Copy,
    {
        JacobianW::<LieType>::new(*self)
    }
}

impl<T> ToTraitT for T {}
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

    pub fn Log(&self) -> TangentW<LieType> {
        LieType::vee(&LieType::log(self))
    }

    pub fn adjoint(&self) -> JacobianW<LieType> {
        LieType::adjoint(self)
    }

    // Oboxplus
    pub fn delta_update(&mut self, d: TangentW<LieType>)
    where
        Self: std::ops::MulAssign<Self>,
    {
        //TODO Wrong, needs to call comp_assign
        *self = *self * d.Exp();
    }
}

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are impolemented as
// a core type of LieTrait, but the API is meant to be used on the associated
// functions of the Wrapper types.
//
impl<LieType: LieTrait> AlgebraW<LieType> {
    pub fn exp(&self) -> ManifoldW<LieType> {
        LieType::exp(self)
    }

    pub fn vee(&self) -> TangentW<LieType> {
        LieType::vee(self)
    }
}

impl<LieType: LieTrait> TangentW<LieType> {
    pub fn Exp(&self) -> ManifoldW<LieType> {
        LieType::exp(&self.hat())
    }

    pub fn hat(&self) -> AlgebraW<LieType> {
        LieType::hat(self)
    }

    pub fn left_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self)
    }

    pub fn right_jacobian(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(&Self::new(-self.inner))
    }

    pub fn left_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::left_jacobian(self).inverse()
    }

    pub fn right_jacobian_inv(&self) -> JacobianW<LieType> {
        LieType::right_jacobian(self).inverse()
    }
}

/// Implements multiplication for all manifold types,
/// accorting to the spec of `CompositinT`.
impl<T: LieTrait> std::ops::Mul<Self> for ManifoldW<T> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        <T::CompositionT as CompositionTrait<T>>::comp(self, rhs)
    }
}

/// Implements mul assign for all manifold types,
/// accorting to the spec of `CompositinT`.
impl<T: LieTrait> std::ops::MulAssign<Self> for ManifoldW<T> {
    fn mul_assign(&mut self, rhs: Self) {
        // TODO wrong, compositiontrait should have a
        // Mulassign
        self.inner *= rhs.inner;
    }
}

// There are three Composition methods implemented as a default by this library.
pub struct CompositionAdditive;
pub struct CompositionProduct;
pub struct CompositoinQuaternion;

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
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
impl<T> std::ops::Mul<Self> for JacobianW<T>
where
    T: LieTrait,
{
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.as_inner() * rhs.as_inner())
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
