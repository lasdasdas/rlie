#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use crate::rsophus::lie_types::ops::*;
use crate::rsophus::lie_types::rsophus_lie::*;
use nalgebra::{self as na, SMatrix};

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

impl SE2 {
    fn get_v(theta: f64) -> SMatrix<f64, 2, 2> {
        let I = SMatrix::<f64, 2, 2>::identity();
        let x1 = skew_symmetric(1.0);

        if theta.abs() < SE2::EPS {
            I
        } else {
            theta.sin() / theta * I + (1.0 - theta.cos()) / theta * x1
        }
    }
}

impl ManifoldW<SE2> {
    fn get_rotation(&self) -> na::SMatrix<f64, 2, 2> {
        // TODO implement into for views
        self.as_inner().fixed_view::<2, 2>(0, 0).into_owned()
    }
    fn get_translation(&self) -> na::SMatrix<f64, 2, 1> {
        self.as_inner().fixed_view::<2, 1>(0, 2).into()
    }
}

impl LieTrait for SE2 {
    type ManifoldT = na::SMatrix<f64, 3, 3>;
    type TangentT = na::SMatrix<f64, 3, 1>;
    type AlgebraT = na::SMatrix<f64, 3, 3>;
    type JacobianT = na::SMatrix<f64, 3, 3>;
    type PointT = na::SMatrix<f64, 3, 1>;

    type CompositionT = CompositionProduct;
    const OSIZE: usize = 3; // Optimization parameters
    const USIZE: usize = 3; // Underlying representation size

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = inpt.as_inner();

        let cos_th = M[(0, 0)].clamp(-1.0, 1.0);
        let sin_th = M[(1, 0)].clamp(-1.0, 1.0);

        let theta = f64::atan2(sin_th, cos_th);

        let Vinv = SE2::get_v(theta).try_inverse().unwrap();
        let Vinvp = Vinv * inpt.get_translation();

        SE2::new_t(Self::TangentT::new(Vinvp[0], Vinvp[1], theta)).hat()
    }

    #[rustfmt::skip]
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        //TODO: copy not needed but used
        let t = inpt.vee().into_inner();
        // println!("inexp {}", t);

        let cos_th = t[2].cos();
        let sin_th = t[2].sin();


        let V = Self::get_v(t[2]);
        // println!("dgb p {}", t.fixed_view::<2, 1>(0, 0));
        let Vp = V * t.fixed_view::<2, 1>(0, 0);

        na::SMatrix::<f64,3,3>::new(
            cos_th, -sin_th, Vp[0],
            sin_th, cos_th, Vp[1],
            0.0, 0.0, 1.0,
        ).into()


    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.as_inner();
        na::SMatrix::<f64, 3, 1>::new(m[(0, 2)], m[(1, 2)], m[(1, 0)]).into()
    }

    #[rustfmt::skip]
    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let t = inpt.as_inner();
        na::SMatrix::<f64,3,3>::new(
            0.0, -t[2], t[0],
            t[2], 0.0, t[1],
            0.0, 0.0, 0.0,
        ).into()
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let t = a.as_inner();
        let p1 = t[0];
        let p2 = t[1];
        let theta: f64 = t[2];

        if theta.abs() < SE2::EPS {
            na::SMatrix::<f64, 3, 3>::new(
                1.0,
                0.0,
                -t[1] / 2.0, // Col 1: (1, 0, 0)
                0.0,
                1.0,
                t[0] / 2.0, // Col 2: (0, 1, 0)
                0.0,
                0.0,
                1.0, // Col 3: (-p2/2, p1/2, 1)
            )
            .into()
        } else {
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let theta_sq = theta * theta;

            let f1 = sin_t / theta;
            let f2 = (cos_t - 1.0) / theta;

            let cx = (theta * p1 + p2 - p2 * cos_t - p1 * sin_t) / theta_sq;
            let cy = (-p1 + theta * p2 + p1 * cos_t - p2 * sin_t) / theta_sq;

            SMatrix::<f64, 3, 3>::new(
                //
                f1, f2, cx, //
                -f2, f1, cy, //
                0.0, 0.0, 1.0,
            )
            .into()
        }
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let m = {
            let mut m = a.into_inner();
            let x = m[(0, 2)];
            let y = m[(1, 2)];

            m[(0, 2)] = y;
            m[(1, 2)] = -x;
            m
        };
        // println!("adj{m}");
        // println!("og{}", a.into_inner());
        // println!("----------");

        m.into()
    }
}
