#![allow(non_snake_case)]
#![allow(dead_code)]
#![allow(unused_variables)]

use std::convert::From;

extern crate nalgebra;
use nalgebra as na;

// Prelude: Matrix properties that we will need boilerplate
//
//
// Square matrix properties
// M: Matrix type itself
pub trait SqMatrixTrait {
    fn identity() -> Self;
    fn inverse(&self) -> Self;
}

// Square matrix properties
// M: Matrix type itself
pub trait MatrixTrait {
    fn zeros() -> Self;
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
            Self: Clone,
            LieType::$wrapped_type: Clone + SqMatrixTrait,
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
            LieType::$wrapped_type: Clone + MatrixTrait,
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
        #[derive(Debug, Clone)]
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

            pub fn as_inner(&self) -> LieType::$wrapped_type
            where
                LieType::$wrapped_type: Clone,
            {
                self.inner.clone()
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
pub trait LieTrait
where
    Self: Sized,
    Self::ManifoldT: SqMatrixTrait + Copy,
    Self::AlgebraT: MatrixTrait + Copy,
    Self::TangentT: MatrixTrait + Copy,
    Self::JacobianT: SqMatrixTrait + Copy,
{
    type ManifoldT: Copy;
    type TangentT: Copy;
    type AlgebraT: Copy;
    type JacobianT: Copy;
    const EPS: f64 = 1e-6;
    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self>;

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

trait FromTraitT {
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
}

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
}

// This is only to showcase transformations, should be deleted.
// or belong on testing
impl LieTrait for usize {
    type ManifoldT = usize;
    type TangentT = usize;
    type AlgebraT = usize;
    type JacobianT = usize;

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

impl<LieType: LieTrait> From<usize> for ManifoldW<LieType>
where
    LieType: LieTrait<ManifoldT = usize>,
{
    fn from(inner: LieType::ManifoldT) -> Self {
        ManifoldW::new(inner)
    }
}

impl MatrixTrait for usize {
    fn zeros() -> Self {
        0
    }
}
impl SqMatrixTrait for usize {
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
        let a_int: usize = 3;
        let a_wrap: ManifoldW<usize> = a_int.to_manifold();
        let a_wrap2 = a_int.to_manifold::<usize>();
        //
        // // impl_wrappertype_traits -> new
        let test1 = ManifoldW::<usize>::new(a_int);
        // // impl_wrappertype_traits -> into_inner
        let test2 = a_wrap.into_inner();

        let a_wrap: ManifoldW<usize> = a_int.into();

        // impl_wrappertype_traits -> faux From
        let a_wrap: ManifoldW<usize> = a_int.to_manifold();

        // Hard cast: No hinting

        let a_wrap = a_int.to_manifold::<usize>();
    }
}
