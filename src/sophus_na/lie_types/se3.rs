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
