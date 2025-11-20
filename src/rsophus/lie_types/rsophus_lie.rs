#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::fmt;
use std::convert::From;

extern crate nalgebra;
use nalgebra as na;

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
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> ManifoldW<T> {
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
impl MatrixTrait for na::geometry::Isometry2<f64> {
    fn zeros() -> Self {
        unimplemented!()
    }
}

/// Blankent implementation for any square na\:\:\SMatrix.
impl SqMatrixTrait for na::geometry::Isometry2<f64> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.clone().inverse()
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

        // Reference view of the wrapper
        impl<'a, LieType, T, const M: usize, const N: usize> From<&'a na::SMatrix<T, M, N>>
            for &'a $wrapper_name<LieType>
        where
            LieType: LieTrait<$wrapped_type = na::SMatrix<T, M, N>>,
        {
            #[inline]
            fn from(inner: &'a na::SMatrix<T, M, N>) -> Self {
                // SAFETY: #[repr(transparent)] ensures Wrapper and inner type
                // have identical memory layout and alignment.
                unsafe { &*(inner as *const _ as *const $wrapper_name<LieType>) }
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
        #[repr(transparent)]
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

            pub const fn as_inner(&self) -> &LieType::$wrapped_type {
                &self.inner
            }
        }
    };
}

// Declare each Lie type wrapper and their basic functions
wrappertype!(ManifoldW, ManifoldT);
wrappertype!(AlgebraW, AlgebraT);
wrappertype!(TangentW, TangentT);
wrappertype!(JacobianW, JacobianT);
wrappertype!(PointW, PointT);

// Enable basic tools for all underlying nalgebra SMatrix types
wrappertype_na!(ManifoldW, ManifoldT);
wrappertype_na!(AlgebraW, AlgebraT);
wrappertype_na!(TangentW, TangentT);
wrappertype_na!(JacobianW, JacobianT);
wrappertype_na!(PointW, PointT);

// LieTrait defines the fundamental types of a LieGroup.
// Types are meant to be defined as the unerlying types,
// but they will be handled as wrappers using LieTrait properties.
pub trait LieTrait: Sized + Copy + Clone {
    type ManifoldT: Copy
        + fmt::Display
        + SqMatrixTrait
        // Needed for composition
        + std::ops::Mul<Self::ManifoldT, Output = Self::ManifoldT>
        + std::ops::MulAssign<Self::ManifoldT>;

    type TangentT: Copy
        + fmt::Display
        // Needed for left-right jacobian trick
        + std::ops::Neg<Output = Self::TangentT>;

    type AlgebraT: Copy + fmt::Display + SqMatrixTrait;
    type JacobianT: Copy
        + SqMatrixTrait
        // Needed for jacobian composition
        + std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>;

    type PointT: Copy;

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

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        // panic!();
        Self::CompositionT::comp(*self_, a.Exp())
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
    pub fn delta_update(&mut self, d: TangentW<LieType>) {
        *self = LieType::delta_update_impl(self, d);
    }
}

// ------------------------- Free functions API.
//
// This is the core component of the user API. Functions are implemented as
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
