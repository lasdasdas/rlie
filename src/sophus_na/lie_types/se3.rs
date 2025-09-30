#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use crate::sophus_na::lie_types::core::*;
use nalgebra as na;

// Finally, we start implementing, first a marker for the SE3 lie group
pub struct SE3;

// Fundamental conversions are left unimplemented for now sorry
impl LieTrait for SE3 {
    type ManifoldT = na::SMatrix<f64, 4, 4>;
    type TangentT = na::SMatrix<f64, 6, 1>;
    type AlgebraT = na::SMatrix<f64, 4, 4>;
    type JacobianT = na::SMatrix<f64, 6, 6>;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        unimplemented!();
    }
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        unimplemented!();
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        unimplemented!();
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        unimplemented!();
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }
}
