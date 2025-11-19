#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use crate::nalgebra_lie::lie::*;
use crate::rsophus::lie_types::ops::*;
use crate::rsophus::lie_types::rsophus_lie::*;
use crate::rsophus::utils::is_symetric;
use nalgebra::{self as na};

// Finally, we start implementing, first a marker for the SE2 lie group
#[derive(Debug, Copy, Clone)]
pub struct SE2;

fn wrap_to_pi(angle: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
    const PI: f64 = std::f64::consts::PI;
    let mut result = angle.rem_euclid(TWO_PI);
    if result > PI {
        result -= TWO_PI;
    }
    result
}

#[rustfmt::skip]
fn skew_symmetric(th: f64) -> na::SMatrix<f64, 2, 2> {
    na::SMatrix::<f64,2,2>::new(
        0.0, -th,
        th, 0.0,
    )
}

impl ManifoldW<SE2> {
    pub fn from_x(a: na::SMatrix<f64, 3, 3>) -> Self {
        let r = na::geometry::UnitComplex::from_matrix(&a.fixed_view::<2, 2>(0, 0).into());
        let t = na::geometry::Translation2::new(a[(0, 2)], a[(1, 2)]);

        ManifoldW::<SE2>::new(na::geometry::Isometry2::from_parts(t, r))
    }
    fn get_rotation(&self) -> na::SMatrix<f64, 2, 2> {
        // TODO implement into for views
        self.into_inner()
            .rotation
            .to_rotation_matrix()
            .matrix()
            .clone()
    }
    fn get_translation(&self) -> na::SMatrix<f64, 2, 1> {
        self.as_inner().translation.vector
    }
}

impl LieTrait for SE2 {
    type ManifoldT = na::geometry::Isometry2<f64>;
    type TangentT = na::SMatrix<f64, 3, 1>;
    type AlgebraT = na::SMatrix<f64, 3, 3>;
    type JacobianT = na::SMatrix<f64, 3, 3>;
    type PointT = na::SMatrix<f64, 3, 1>;

    type CompositionT = CompositionProduct;
    const OSIZE: usize = 3;
    const USIZE: usize = 3;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = inpt.as_inner().to_matrix();
        generic_log(&M).into()
    }

    #[rustfmt::skip]
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let M = inpt.into_inner();
        let exp = generic_exp(&M).into();
        ManifoldW::<Self>::from_x(exp)

    }

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        let update_mat = self_.as_inner().to_matrix() * a.Exp().into_inner().to_matrix();
        let t_x = update_mat[(0, 2)];
        let t_y = update_mat[(1, 2)];
        let theta = update_mat[(1, 0)].atan2(update_mat[(0, 0)]);
        let new_iso = na::Isometry2::new(na::Vector2::new(t_x, t_y), theta);
        ManifoldW::<SE2>::from_x(new_iso.into())
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.as_inner();
        na::SMatrix::<f64, 3, 1>::new(m[(0, 2)], m[(1, 2)], m[(1, 0)]).into()
    }

    #[rustfmt::skip]
    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let t = inpt.as_inner();
     let ang = wrap_to_pi(t[2]);

        na::SMatrix::<f64,3,3>::new(
            0.0, -ang, t[0],
            ang, 0.0, t[1],
            0.0, 0.0, 0.0,
        ).into()
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        // LJ will not be used so I am putting it in panic
        // just to make sure it is not used at the moment
        panic!();
        let t = a.as_inner();
        let p1 = t[0];
        let p2 = t[1];
        let theta: f64 = t[2];
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        if theta.abs() < SE2::EPS {
            // Taylor expansion for very small rotations and L'Hopital's rule
            // Until maximum 3rd order Taylor expansion, to smooth a bit
            <SE2 as LieTrait>::JacobianT::new(
                1.0 - theta * theta / 6.0,
                -theta / 2.0,
                (p2 / 2.0) + p1 * (theta / 6.0),
                -theta / 2.0,
                1.0 - theta * theta / 6.0,
                -(p1 / 2.0) + p2 * (theta / 6.0),
                0.0,
                0.0,
                1.0,
            )
            .into()
        } else {
            <SE2 as LieTrait>::JacobianT::new(
                sin_theta / theta,
                (cos_theta - 1.0) / theta,
                (theta * p1 + p2 - p2 * cos_theta - p1 * sin_theta) / (theta * theta),
                (1.0 - cos_theta) / theta,
                sin_theta / theta,
                (-p1 + theta * p2 + p1 * cos_theta - p2 * sin_theta) / (theta * theta),
                0.0,
                0.0,
                1.0,
            )
            .into()
        }
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let mut ret = na::SMatrix::<f64, 3, 3>::zeros();

        let R = a.get_rotation();
        let t = a.get_translation();

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&R);

        ret[(0, 2)] = t[1];
        ret[(1, 2)] = -t[0];

        ret[(2, 2)] = 1.0;

        ret.into()
    }
}

#[cfg(test)]
mod test_se2 {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn se2_vee_hat() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 3.0).into();
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }
    #[test]
    fn se2_exp_log() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 1e-10).into();
        let t2 = t1.Exp().Log();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }

    #[test]
    fn se2_adj() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 1.0).into();
        let t2 = t1.Exp();
        println!("{}", t2.as_inner());

        let t2 = t1.Exp().adjoint();
        println!("{}", t2.as_inner());
        // assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }
}
