#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::fmt;
use std::convert::From;

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::matrixsqroot;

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
    fn sq_root(&self) -> Self;
}

pub trait ToDMatrix {
    fn to_dm(&self) -> na::DMatrix<f64>;
    fn to_dv(&self) -> na::DVector<f64> {
        self.to_dm().column(0).into()
    }
}

/// Composition trait defines the interactions on a Lie Group over itself,
/// e.g. Maniold = Manifold $/cdot$ Manifold, and the group action w.r.t. a point.int
/// e.g. Point = Manifold * Point
pub trait CompositionTrait<T: LieTrait>: Sized {
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T>;
    fn comp_assign(rhs: ManifoldW<T>) -> ManifoldW<T> {
        todo!();
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T>;
}

pub trait LieWrapperTrait {
    type LieType: LieTrait;
}

impl<const N: usize, const M: usize> ToDMatrix for na::SMatrix<f64, N, M> {
    fn to_dm(&self) -> na::DMatrix<f64> {
        na::DMatrix::<f64>::from_iterator(M, N, self.iter().cloned())
    }
}

/// Blankent implementation for any square na\:\:\SMatrix.
impl<T: na::ComplexField + Copy, const M: usize> SqMatrixTrait for na::SMatrix<T, M, M> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.try_inverse().unwrap()
    }
    fn sq_root(&self) -> Self {
        matrixsqroot(self)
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
            fn sq_root(&self) -> Self {
                $wrapper_name::<LieType>::new(self.as_inner().sq_root())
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
                unsafe { &*(inner as *const _ as *const $wrapper_name<LieType>) }
            }
        }

        impl<LieType: LieTrait> ToDMatrix for $wrapper_name<LieType>
        where
            LieType::$wrapped_type: ToDMatrix,
        {
            fn to_dm(&self) -> na::DMatrix<f64> {
                self.inner.to_dm()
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
        impl<LieType: LieTrait > LieWrapperTrait for $wrapper_name<LieType>{
            type LieType = LieType;
        }
    };
}

// Declare each Lie type wrapper and their basic functions
wrappertype!(ManifoldW, ManifoldT);
wrappertype!(AlgebraW, AlgebraT);
wrappertype!(TangentW, TangentT);
wrappertype!(JacobianW, JacobianT);
wrappertype!(PointW, PointT);
wrappertype!(ActJacobianPointW, ActJacobianPointT);
wrappertype!(ActJacobianManifoldW, ActJacobianManifoldT);

// Enable basic tools for all underlying nalgebra SMatrix types
wrappertype_na!(ManifoldW, ManifoldT);
wrappertype_na!(AlgebraW, AlgebraT);
wrappertype_na!(TangentW, TangentT);
wrappertype_na!(JacobianW, JacobianT);
wrappertype_na!(PointW, PointT);
wrappertype_na!(ActJacobianPointW, ActJacobianPointT);
wrappertype_na!(ActJacobianManifoldW, ActJacobianManifoldT);

// LieTrait defines the fundamental types of a LieGroup.
// Types are meant to be defined as the unerlying types,
// but they will be handled as wrappers using LieTrait properties.
pub trait LieTrait: Sized + Copy + Clone {
    type ManifoldT: Copy + fmt::Display + SqMatrixTrait;

    type TangentT: Copy
        + fmt::Display
        // Needed for left-right jacobian trick
        + std::ops::Neg<Output = Self::TangentT>
        + ToDMatrix;

    type AlgebraT: Copy + fmt::Display + SqMatrixTrait;
    type JacobianT: Copy
        + SqMatrixTrait
        // Needed for jacobian composition
        + std::ops::Neg<Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>
        + std::ops::Mul<Self::JacobianT, Output = Self::JacobianT>
        + ToDMatrix;

    type ActJacobianManifoldT: Copy + std::ops::Neg<Output = Self::ActJacobianManifoldT> + ToDMatrix;

    type ActJacobianPointT: Copy
        + SqMatrixTrait
        + ToDMatrix
        + std::ops::Neg<Output = Self::ActJacobianPointT>;

    type PointT: Copy
        + std::ops::Add<Self::PointT, Output = Self::PointT>
        + std::ops::Sub<Self::PointT, Output = Self::PointT>
        + MatrixTrait
        + ToDMatrix;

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

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self>;

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self>;

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian(a).inverse()
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::right_jacobian(a).inverse()
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self>;

    fn new_m(a: Self::ManifoldT) -> ManifoldW<Self> {
        ManifoldW::<Self>::new(a)
    }

    fn new_t(a: Self::TangentT) -> TangentW<Self> {
        TangentW::<Self>::new(a)
    }

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        Self::CompositionT::comp(*self_, a.Exp())
    }
}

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
    pub fn point_jacobian_wrt_manifold(
        &self,
        pt: &PointW<LieType>,
    ) -> ActJacobianManifoldW<LieType> {
        LieType::point_jacobian_wrt_manifold(self, pt)
    }

    pub fn point_jacobian_wrt_point(&self) -> ActJacobianPointW<LieType> {
        LieType::point_jacobian_wrt_point(self)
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
