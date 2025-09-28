#![allow(unused_variables, unused_imports)]

use std::convert::From;
use std::ops::{Deref, DerefMut};

extern crate nalgebra;
use nalgebra as na;

macro_rules! wrappertype {
    ($wrapper_name:ident, $wrapped_type:ident) => {
        /*
        The `?Sized` stuff is because the compiler complained in `LieType::new_m` and friends
        that `Self` (the type implementing LieType) can be unsized and suggested relaxing the boud here.
        And I thought, sure, why not really. Don't know that it would be any useful, but doesn't seem to hurt.
        */
        #[repr(transparent)] /* might as well */
        pub struct $wrapper_name<LT: LieType + ?Sized> {
            pub inner: LT::$wrapped_type,
        }

        // Conversion from and to underlying type, implements deref too.
        // Please refer to cvt_test for explanation
        impl<LT: LieType + ?Sized> $wrapper_name<LT> {
            pub fn new(inner: LT::$wrapped_type) -> Self {
                $wrapper_name { inner }
            }

            pub fn into_inner(self) -> LT::$wrapped_type {
                self.inner
            }
        }

        impl<LT: LieType + ?Sized> Deref for $wrapper_name<LT> {
            type Target = LT::$wrapped_type;
            fn deref(&self) -> &Self::Target {
                &self.inner
            }
        }

        impl<LT: LieType + ?Sized> DerefMut for $wrapper_name<LT> {
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.inner
            }
        }

        /*
        Conflicts with `From<$wrapper_name<LT>> for $wrapper_name<LT>` when
        `LT::$wrapped_type = $wrapper_name<LT>` :(
        */
        // impl<LT: LieType + ?Sized> From<LT::$wrapped_type> for $wrapper_name<LT> {
        //     fn from(inner: LT::$wrapped_type) -> Self {
        //         $wrapper_name::new(inner)
        //     }
        // }

        // impl<LT: LieType + ?Sized> Into<$wrapper_name<LT>> for LT::$wrapped_type {
        //     fn into(inner: Self) -> $wrapper_name<LT> {
        //         $wrapper_name::new(inner)
        //     }
        // }

        /*
        But we can enumirate useful From impls manually.
        */

        impl<LT: LieType + ?Sized, T: na::ComplexField, const N: usize> From<na::SMatrix<T, N, N>>
            for $wrapper_name<LT>
        where
            LT: LieType<$wrapped_type = na::SMatrix<T, N, N>>,
        {
            fn from(inner: LT::$wrapped_type) -> Self {
                $wrapper_name::new(inner)
            }
        }

        impl<LT: LieType + ?Sized> From<usize> for $wrapper_name<LT>
        where
            LT: LieType<$wrapped_type = usize>,
        {
            fn from(inner: LT::$wrapped_type) -> Self {
                $wrapper_name::new(inner)
            }
        }

        impl<LT: ?Sized, T: na::ComplexField, const N: usize> $wrapper_name<LT>
        where
            LT: LieType<$wrapped_type = na::SMatrix<T, N, N>>,
        {
            pub fn identity() -> Self {
                Self::new(na::SMatrix::<T, N, N>::identity())
            }
        }

        impl<LT: ?Sized, T: na::ComplexField, const N: usize, const M: usize> $wrapper_name<LT>
        where
            LT: LieType<$wrapped_type = na::SMatrix<T, N, M>>,
        {
            pub fn zeros() -> Self {
                Self::new(na::SMatrix::<T, N, M>::zeros())
            }
        }
    };
}

// Manifold Wrapper: Wraps a structure <T> that belongs in the Manifold of the Lie Group <LieType>.
wrappertype!(ManifoldW, ManifoldU);

// Tangent Wrapper: Wraps a structure <T> that belongs in the Vector tangent of the Lie Group <LieType>.
wrappertype!(TangentW, TangentU);

// Algebra Wrapper: Wraps a structure <T> that belongs in the Lie algebra space of the Lie Group <LieType>.
wrappertype!(AlgebraW, AlgebraU);

/*
Why have many trait when 1 can do?
*/
pub trait LieType {
    type ManifoldU; // Manifold underlying type
    type TangentU; // Tangen underlying type
    type AlgebraU; // Algebra underlying type
    fn new_m(a: Self::ManifoldU) -> ManifoldW<Self> {
        ManifoldW::new(a)
    }
    fn new_t(a: Self::TangentU) -> TangentW<Self> {
        TangentW::new(a)
    }
    fn new_a(a: Self::AlgebraU) -> AlgebraW<Self> {
        AlgebraW::new(a)
    }
    fn log(a: ManifoldW<Self>) -> AlgebraW<Self>;
    fn exp(a: AlgebraW<Self>) -> ManifoldW<Self>;
    fn vee(a: AlgebraW<Self>) -> TangentW<Self>;
    fn hat(a: TangentW<Self>) -> AlgebraW<Self>;
}

// Because I dont want to use the trait functions of the Lie Group to
// convert, I am implementing methods for the wrappers to call them.
// instead of LieGroup::log(manifold_wrapper) i want to be able to
// call manifold_wrapper.log()
//
// The Exp and Log conversions are implemented as log().vee() and hat().exp()
// there is no intended direct conversion.

impl<LT: LieType> ManifoldW<LT> {
    pub fn log(self) -> AlgebraW<LT> {
        LT::log(self)
    }
    #[allow(non_snake_case)]
    pub fn Log(self) -> TangentW<LT> {
        LT::vee(LT::log(self))
    }
}

impl<LT: LieType> AlgebraW<LT> {
    pub fn exp(self) -> ManifoldW<LT> {
        LT::exp(self)
    }

    pub fn vee(self) -> TangentW<LT> {
        LT::vee(self)
    }
}

impl<LT: LieType> TangentW<LT> {
    #[allow(non_snake_case)]
    pub fn Exp(self) -> ManifoldW<LT> {
        LT::exp(self.hat())
    }

    pub fn hat(self) -> AlgebraW<LT> {
        LT::hat(self)
    }
}

// Finally, we start implementing, first a marker for the SE3 lie group
pub struct SE3;

impl LieType for SE3 {
    type ManifoldU = na::SMatrix<f64, 4, 4>; // Manifold underlying type
    type TangentU = na::SMatrix<f64, 4, 4>; // Tangen underlying type
    type AlgebraU = na::SMatrix<f64, 6, 1>; // Algebra underlying type

    // Fundamental conversions are left unimplemented for now sorry
    fn log(a: ManifoldW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
    fn exp(a: AlgebraW<Self>) -> ManifoldW<Self> {
        unimplemented!()
    }
    fn vee(a: AlgebraW<Self>) -> TangentW<Self> {
        unimplemented!()
    }
    fn hat(a: TangentW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
}

impl LieType for usize {
    type ManifoldU = usize; // Manifold underlying type
    type TangentU = usize; // Tangen underlying type
    type AlgebraU = usize; // Algebra underlying type

    // Fundamental conversions are left unimplemented for now sorry
    fn log(a: ManifoldW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
    fn exp(a: AlgebraW<Self>) -> ManifoldW<Self> {
        unimplemented!()
    }
    fn vee(a: AlgebraW<Self>) -> TangentW<Self> {
        unimplemented!()
    }
    fn hat(a: TangentW<Self>) -> AlgebraW<Self> {
        unimplemented!()
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn lie_types_helper() {
        // Three ways to construct a manifold wrapper

        let m: ManifoldW<SE3> = na::SMatrix::<f64, 4, 4>::identity().into();
        let m = SE3::new_m(na::SMatrix::<f64, 4, 4>::identity());
        let m = ManifoldW::<SE3>::identity();
    }

    #[test]
    fn cvt_test() {
        let a_int: usize = 3;
        let a_wrap: ManifoldW<usize> = usize::new_m(a_int);

        // impl_wrappertype_traits -> new
        let test1 = ManifoldW::<usize>::new(a_int);
        // impl_wrappertype_traits -> into_inner
        let test2 = a_wrap.into_inner();

        // impl_wrappertype_traits -> deref
        // Error: a_wrap was moved
        // let test2 = a_wrap.into_inner();
        let a_wrap: ManifoldW<usize> = usize::new_m(a_int);
        let squared = a_wrap.pow(2);

        // impl_wrappertype_traits -> mut deref
        let mut a_wrap_mut: ManifoldW<usize> = usize::new_m(a_int);
        *a_wrap_mut += 5;

        // impl_wrappertype_traits -> From
        let a_wrap: ManifoldW<usize> = a_int.into();
    }
}
