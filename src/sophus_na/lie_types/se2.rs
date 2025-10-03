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

// Finally, we start implementing, first a marker for the SE2 lie group
#[derive(Debug, Copy, Clone)]
pub struct SE2;

#[rustfmt::skip]
fn skew_symmetric(th: f64) -> na::SMatrix<f64, 2, 2> {
    na::SMatrix::<f64,2,2>::new(
        0.0, -th,
        th, 0.0,
    )
}
impl LieTrait for SE2 {
    type ManifoldT = na::SMatrix<f64, 3, 3>;
    type TangentT = na::SMatrix<f64, 3, 1>;
    type AlgebraT = na::SMatrix<f64, 3, 3>;
    type JacobianT = na::SMatrix<f64, 3, 3>;

    type CompositionT = CompositionProduct;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        unimplemented!();
    }
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        unimplemented!();
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.into_inner();
        na::SMatrix::<f64, 3, 1>::new(m[(0, 1)], m[(2, 0)], m[(2, 1)]).into()
    }

    #[rustfmt::skip]
    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let t = inpt.into_inner();
        na::SMatrix::<f64,3,3>::new(
            0.0, -t[2], t[0],
            t[2], 0.0, t[1],
            0.0, 0.0, 0.0,
        ).into()
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        unimplemented!();
    }
}
