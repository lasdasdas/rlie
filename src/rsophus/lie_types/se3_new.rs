#![allow(non_snake_case)]
#![allow(unused_variables)]

use std::convert::From;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};

extern crate nalgebra;
use nalgebra as na;

macro_rules! wrappertype {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        impl<LieType: LieTrait + Sized> $wrapper_name<LieType> {
            pub fn new(inner: LieType::$wrapped_type) -> Self {
                $wrapper_name { inner }
            }

            pub fn into_inner(self) -> LieType::$wrapped_type {
                self.inner
            }
        }
    };
}

// Manifold Wrapper: Wraps a structure <T> that belongs in the Manifold of the Lie Group <LieTrait>.
pub struct ManifoldW<LieType: LieTrait> {
    pub inner: LieType::ManifoldT,
}

// Tangent Wrapper: Wraps a structure <T> that belongs in the Vector tangent of the Lie Group <LieType>.
pub struct TangentW<LieType: LieTrait> {
    pub inner: LieType::TangentT,
}

// Algebra Wrapper: Wraps a structure <T> that belongs in the Lie algebra space of the Lie Group <LieType>.
pub struct AlgebraW<LieType: LieTrait> {
    pub inner: LieType::AlgebraT,
}

wrappertype!(ManifoldW, ManifoldT);
wrappertype!(AlgebraW, AlgebraT);
wrappertype!(TangentW, TangentT);

//
// wrappertype!(AlgebraW, AlgebraT);

// Defines the fundamental types of a LieGroup, you are meant to
// define the types as Wrapped.

// These are the actual functions to convert across types.
// They are all defined on the same trait, this will help with boilerplate
// once we start implmementing Groups
pub trait LieTrait: Sized {
    type ManifoldT;
    type TangentT;
    type AlgebraT;
    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self>;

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

// This is a paralel concept to the deref stuff, just as a showcase,
// that would be a more controlled way. Ideally I could use the delegate! macro package.
// impl<T: na::ComplexField, LieType, const N: usize> ManifoldW<LieType>
// where
//     LieType: LieTrait<ManifoldT = na::SMatrix<T, N, N>>,
// {
//     fn identity() -> Self {
//         ManifoldW::<LieType>::new(na::SMatrix::<T, N, N>::identity())
//     }
// }

// impl<T: na::ComplexField, LieType, const N: usize, const M: usize>
//     ManifoldW<na::SMatrix<T, N, M>, LieType>
// {
//     fn zeros() -> Self {
//         Self::new(na::SMatrix::<T, N, M>::zeros())
//     }
// }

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
    fn log(&self) -> AlgebraW<LieType> {
        LieType::log(self)
    }

    fn Log(&self) -> TangentW<LieType> {
        LieType::vee(&LieType::log(self))
    }
}

impl<LieType: LieTrait> AlgebraW<LieType> {
    fn exp(&self) -> ManifoldW<LieType> {
        LieType::exp(self)
    }

    fn vee(&self) -> TangentW<LieType> {
        LieType::vee(self)
    }
}

impl<LieType: LieTrait> TangentW<LieType> {
    fn Exp(&self) -> ManifoldW<LieType> {
        LieType::exp(&self.hat())
    }

    fn hat(&self) -> AlgebraW<LieType> {
        LieType::hat(self)
    }
}

// Finally, we start implementing, first a marker for the SE3 lie group
pub struct SE3;

// Fundamental conversions are left unimplemented for now sorry
impl LieTrait for SE3 {
    type ManifoldT = na::SMatrix<f64, 4, 4>;
    type TangentT = na::SMatrix<f64, 4, 4>;
    type AlgebraT = na::SMatrix<f64, 6, 1>;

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
}
//
// Fundamental conversions are left unimplemented for now sorry
impl LieTrait for usize {
    type ManifoldT = usize;
    type TangentT = usize;
    type AlgebraT = usize;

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

impl<LieType: LieTrait + ?Sized, T: na::ComplexField, const N: usize, const M: usize>
    From<na::SMatrix<T, M, N>> for ManifoldW<LieType>
where
    LieType: LieTrait<ManifoldT = na::SMatrix<T, M, N>>,
{
    fn from(inner: LieType::ManifoldT) -> Self {
        ManifoldW::new(inner)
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

impl<LieType: LieTrait> From<f64> for ManifoldW<LieType>
where
    LieType: LieTrait<ManifoldT = f64>,
{
    fn from(inner: LieType::ManifoldT) -> Self {
        ManifoldW::new(inner)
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
