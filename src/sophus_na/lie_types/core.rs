#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::{generic_exp, generic_log};
use crate::sophus::sophus_base::*;

// First we will implement a blanket "numerical" implementation
// for square Xtypes and Xhat types i.e SO and SE
// that uses a numerical funciton for exp and log. This will offer:
// 1. A blanket implementation to bootstrap nex types
// 2. Reference for other implementations
pub struct NumericSqNa {}
impl<T: LieTypes, const M: usize> SqMatrixTraitsDispatch<NumericSqNa, T::Xtype, T::Thattype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, M, M>, Thattype = na::SMatrix<f64, M, M>>,
{
    fn log(a: &T::Xtype) -> T::Thattype {
        generic_log(a)
    }
    fn exp(a: &T::Thattype) -> T::Xtype {
        generic_exp(a)
    }
    fn inv(a: &T::Xtype) -> T::Xtype {
        a.try_inverse().unwrap()
    }

    fn identity() -> T::Xtype {
        na::SMatrix::<f64, M, M>::identity()
    }
}

// Implementation for quaternion composition:
pub struct QtnCompositionNa {}
impl<T: LieTypes> CompositionTrait<QtnCompositionNa, T::Xtype> for T
// where
//     T::Xtype: Add<T::Xtype, Output = T::Xtype> + Clone,
{
    fn compose(a: &T::Xtype, b: &T::Xtype) -> T::Xtype {
        unimplemented!()
        //a.clone() + b.clone()
    }
}

// Quaternion works very differently so, a brand new
// implementation is needed
pub struct QuaterionSqNa {}
impl<T: LieTypes> SqMatrixTraitsDispatch<QuaterionSqNa, T::Xtype, T::Thattype> for T
where
    T: LieTypes<Xtype = na::SMatrix<f64, 4, 1>, Thattype = na::SMatrix<f64, 3, 1>>,
{
    fn log(a: &T::Xtype) -> T::Thattype {
        unimplemented!();
    }
    fn exp(a: &T::Thattype) -> T::Xtype {
        unimplemented!();
    }
    fn inv(a: &T::Xtype) -> T::Xtype {
        unimplemented!();
    }

    fn identity() -> T::Xtype {
        unimplemented!();
    }
}
