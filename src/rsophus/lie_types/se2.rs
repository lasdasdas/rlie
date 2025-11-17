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
use nalgebra::{self as na, SMatrix};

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
impl SE2 {
    fn inv_v(theta: f64) -> SMatrix<f64, 2, 2> {
        let I = SMatrix::<f64, 2, 2>::identity();
        let J = skew_symmetric(1.0);

        if theta.abs() < SE2::EPS {
            return I + (-theta / 2.0) * J + (theta * theta / 12.0) * I;
        }

        let a = theta.sin() / theta;
        let b = (1.0 - theta.cos()) / theta;

        let denom = a * a + b * b;
        (a / denom) * I + (-b / denom) * J
    }
}

impl SE2 {
    fn get_v(theta: f64) -> SMatrix<f64, 2, 2> {
        let I = SMatrix::<f64, 2, 2>::identity();
        let x1 = skew_symmetric(1.0);

        if theta.abs() < SE2::EPS {
            I + (theta / 2.0) * x1
        } else {
            theta.sin() / theta * I + (1.0 - theta.cos()) / theta * x1
        }
    }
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
    const OSIZE: usize = 3; // Optimization parameters
    const USIZE: usize = 3; // Underlying representation size

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = inpt.as_inner().to_matrix();
        generic_log(&M).into()

        // let cos_th = M[(0, 0)];
        // let sin_th = M[(1, 0)];
        //
        // let theta = f64::atan2(sin_th, cos_th);
        //
        // let Vinv = SE2::inv_v(theta);
        // let Vinvp = Vinv * inpt.get_translation();
        //
        // SE2::new_t(Self::TangentT::new(Vinvp[0], Vinvp[1], theta)).hat()
    }

    #[rustfmt::skip]
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let M = inpt.into_inner();
        let exp = generic_exp(&M).into();
        ManifoldW::<Self>::from_x(exp)

        ////TODO: copy not needed but used
        //let t = inpt.vee().into_inner();
        //
        //let theta = wrap_to_pi(t[2]);
        //dbg!(theta);
        //assert!(theta.abs() < 3.15);
        //let cos_th = theta.cos();
        //let sin_th = theta.sin();
        //
        //
        //let V = Self::get_v(theta);
        //// println!("dgb p {}", t.fixed_view::<2, 1>(0, 0));
        //let Vp = V * t.fixed_view::<2, 1>(0, 0);
        //
        //
        //ManifoldW::<Self>::from_x(na::SMatrix::<f64,3,3>::new(
        //    cos_th, -sin_th, Vp[0],
        //    sin_th, cos_th, Vp[1],
        //    0.0, 0.0, 1.0,
        //))


    }

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        let a = self_.as_inner().to_matrix() * a.Exp().into_inner().to_matrix();
        ManifoldW::<SE2>::from_x(a)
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
        // let mut m = {
        //     let mut m = a.into_inner().to_matrix();
        //     let x = m[(0, 2)];
        //     let y = m[(1, 2)];
        //
        //     m
        // };

        let mut ret = na::SMatrix::<f64, 3, 3>::zeros();

        let t = a.get_translation();
        let r = a.get_rotation();
        let Ix = skew_symmetric(1.0);

        let t = a.get_translation(); // 2x1
        let J = skew_symmetric(1.0); // [[0,-1],[1,0]]
        let top_right = J * t; // 2x1
        ret.fixed_view_mut::<2, 1>(0, 2).copy_from(&top_right);
        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_matrices_approx_eq;
    use crate::assert_no_nan;

    use regex::Regex;
    use std::f64::consts::PI as pi;
    use std::str::FromStr;

    pub fn np_to_na<const R: usize, const C: usize>(input: &str) -> na::SMatrix<f64, R, C> {
        let clean_re = Regex::new(r"[\[\],]").unwrap();
        let number_re = Regex::new(r"[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?").unwrap();

        let joined_input = input.replace(['\n', '\r'], " ");
        let cleaned_joined_input = clean_re.replace_all(&joined_input, "").to_string();

        let iter = number_re
            .find_iter(&cleaned_joined_input)
            .map(|m| f64::from_str(m.as_str()).unwrap());

        na::SMatrix::<f64, C, R>::from_iterator_generic(na::Const::<C>, na::Const::<R>, iter)
            .transpose()
    }

    // #[test]
    // fn se2_structure_test() {
    //     // Create an instance of SE2; a point in manifold
    //     // x and y at 1.0; theta rotated by 0.0
    //     let x = SE2::from_xytheta(1.0, 1.0, 0.0);
    //
    //     // Test structure of data array of type Thattype
    //     assert_eq!(x.get_t()[0], 1.0);
    // }

    // #[test]
    // #[should_panic]
    // fn set_test() {
    // let mut init = SE2::from_iterator(&[1.0, 1.0, 1.0]);
    // let x = SSMatrix::<f64, 3>::new(1.0, 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9);
    //
    // // Expects error when initializing SE2 element with such a matrix
    // init = SE2::from_x(&x);
    // }

    // #[test]
    // fn inverse_test() {
    //     // This test verifies the group with
    //     // set element x and composition operation, here
    //     // multiplication, on eq. 3
    //     let x = SE2::from_xytheta(2.0, 3.0, 0.3);
    //     let x_inverse = SE2::inverse(&x);
    //
    //     // Expected output is the SE2 identity element
    //     let identity = SE2::from_xytheta(0.0, 0.0, 0.0);
    //     let test_identity: Isometry2<f64> = x.data * x_inverse.data;
    //
    //     assert_matrices_approx_eq!(identity.data.to_matrix(), test_identity.to_matrix(), 1e-5);
    // }
    //
    // #[test]
    // fn se2_rotation_test() {
    //     let X = SE2::from_xytheta(1.0, 1.0, 0.0);
    //
    //     let rot = X.get_rotation();
    //
    //     // Expects rotation matrix
    //     // cos 0.0  sin 0.0
    //     // -sin 0.0 cos 0.0
    //     // Which is the identity matrix in this case
    //     assert_eq!(rot[(0, 0)], 1.0);
    //     assert_eq!(rot[(1, 1)], 1.0);
    //     assert_eq!(rot[(0, 1)], 0.0);
    //     assert_eq!(rot[(1, 0)], 0.0);
    // }
    //
    // #[test]
    // fn se2_veehat_test() {
    //     let x = SE2::from_xytheta(1.0, 1.0, 0.0);
    //
    //     // eq.10, linear mapping from euclidean space R^2 to manifold space m
    //     let x_hat = SE2::hat(&x.get_t());
    //     // eq.11, linear mapping from manifold space m to euclidean space R^2
    //     let x_vee = SE2::vee(&x_hat);
    //
    //     // Expects the serial application of hat and vee
    //     // to be equal to original input data
    //     println!("{}", x.get_t());
    //     println!("{x_vee}");
    //
    //     let tau1 = x.get_t();
    //     let tau2 = SE2::vee(&SE2::hat(&tau1));
    //     assert_matrices_approx_eq!(tau1, tau2, 1e-5);
    // }

    // #[test]
    // fn se2_hat_test() {
    //     let X = SE2::from_xytheta(1.0, 1.0, 0.0);
    //
    //     let x_hat = SE2::hat(&X.Log().);
    //     assert_eq!(x_hat[(2, 2)], 0.0); // always 0
    //     assert_eq!(x_hat[(2, 1)], 0.0); // always 0
    //     assert_eq!(x_hat[(0, 0)], 0.0); // angle theta is 0
    //     assert_eq!(x_hat[(0, 1)], 0.0); // angle theta is 0
    //     assert_eq!(x_hat[(1, 0)], 0.0); // angle theta is 0
    //     assert_eq!(x_hat[(1, 1)], 0.0); // angle theta is 0
    // }

    // #[test]
    // fn left_jacobian_internal_test() {
    //     const EPSILON: f64 = 1e-4; // 1e-9;
    //     let jacobian_l = SE2::left_jacobian_internal(1.0, 1.0, pi / 2.0);
    //     let jacobian_l_small = SE2::left_jacobian_internal(1.0, 2.0, EPSILON);
    //
    //     // This assertions refers to eq.164
    //     assert_eq!(jacobian_l[(0, 0)], 2.0 / pi); // sin(pi/2) = 1
    //     assert!(jacobian_l[(0, 1)] - 0.0 < EPSILON); // cos(pi/2) = 0
    //     assert_eq!(jacobian_l[(0, 2)], (2.0 / pi)); // ((pi/2) + 1 - 1 - 0)/(pi/2)^2 = 2/pi
    //
    //     assert!(jacobian_l[(1, 0)] - 2.0 / pi < EPSILON); // 1 - cos(pi/2) = 1
    //     assert!(jacobian_l[(1, 1)] - 2.0 / pi < EPSILON); // sin(pi/2) = 1
    //     assert_eq!(jacobian_l[(1, 2)], (2.0 / pi) - (8.0 / (pi * pi))); // -1 + pi/2 + cos(pi/2) - sin(pi/2) = -2 + pi/2
    //
    //     // The last row vector is always [0, 0, 1]
    //     assert_eq!(jacobian_l[(2, 0)], 0.0);
    //     assert_eq!(jacobian_l[(2, 1)], 0.0);
    //     assert_eq!(jacobian_l[(2, 2)], 1.0);
    //
    //     // Check if the left Jacobian for very small rotations approximates the Taylor expansion
    //     assert!(1.0 - jacobian_l_small[(0, 0)] < EPSILON);
    //     assert!(jacobian_l_small[(0, 1)] - (EPSILON / 2.0) < EPSILON);
    //     assert!(jacobian_l_small[(0, 2)] - ((2.0 / 2.0) + 1.0 * (EPSILON / 6.0)) < EPSILON);
    // }
    //
    // #[test]
    // fn right_jacobian_internal_test() {
    //     let jacobian_r = SE2::right_jacobian_internal(1.0, 1.0, pi / 2.0);
    //
    //     // This assertions refers to eq.163
    //     assert_eq!(jacobian_r[(0, 0)], 2.0 / pi); // sin(pi/2) = 1
    //     assert!(jacobian_r[(0, 1)] - 2.0 / pi < 1e-9); // 1 - cos(pi/2) = 1
    //     assert_eq!(jacobian_r[(0, 2)], (2.0 / pi) - (8.0 / (pi * pi))); // ((pi/2) - 1 + 0 -1)/(pi/2)^2
    //
    //     assert!(jacobian_r[(1, 0)] - 0.0 < 1e-9); // cos(pi/2) = 0
    //     assert!(jacobian_r[(1, 1)] - 2.0 / pi < 1e-9); // sin(pi/2) = 1
    //     assert_eq!(jacobian_r[(1, 2)], 2.0 / pi); // 1 + pi/2 - 0 - 1 = pi/2
    //
    //     // The last row vector is always [0, 0, 1]
    //     assert_eq!(jacobian_r[(2, 0)], 0.0); // always 0
    //     assert_eq!(jacobian_r[(2, 1)], 0.0); // always 0
    //     assert_eq!(jacobian_r[(2, 2)], 1.0); // always 1
    // }
    //
    // #[test]
    // fn right_jacobian_test() {
    //     let x = SE2::from_xytheta(1.0, 1.0, pi / 2.0);
    //     let x_adj = x.right_jacobian();
    //
    //     assert_eq!(x_adj[(2, 0)], 0.0); // always 0
    //     assert_eq!(x_adj[(2, 1)], 0.0); // always 0
    //     assert_eq!(x_adj[(2, 2)], 1.0); // always 1
    // }
    //
    // #[test]
    // fn left_jacobian_test() {
    //     let x = SE2::from_xytheta(1.0, 1.0, pi / 2.0);
    //     let x_adj = x.left_jacobian();
    //
    //     assert_eq!(x_adj[(2, 0)], 0.0); // always 0
    //     assert_eq!(x_adj[(2, 1)], 0.0); // always 0
    //     assert_eq!(x_adj[(2, 2)], 1.0); // always 1
    // }
    //
    // #[test]
    // fn right_jacobian_inv_test() {
    //     let x = SE2::from_xytheta(1.4, 1.2, 5.3);
    //     let jacobian_inv = x.right_jacobian_inv();
    //     let jacobian = x.right_jacobian();
    //
    //     // The right jacobian inverse is the inverse of the right jacobian
    //     assert_matrices_approx_eq!(
    //         jacobian_inv * jacobian,
    //         na::SMatrix::<f64, 3, 3>::identity(),
    //         1e-5
    //     );
    // }
    //
    // #[test]
    // fn left_jacobian_inv_test() {
    //     let x = SE2::from_xytheta(67.0, 5.78, 78.9);
    //     let jacobian_inv = x.left_jacobian_inv();
    //     let jacobian = x.left_jacobian();
    //
    //     // The right jacobian inverse is the inverse of the right jacobian
    //     assert_matrices_approx_eq!(
    //         jacobian_inv * jacobian,
    //         na::SMatrix::<f64, 3, 3>::identity(),
    //         1e-5
    //     );
    // }

    // #[test]
    // fn se2_exp_log_test() {
    //     // let X = SE2::from_xytheta(1.0, 1.0, 2.0);
    //     // let tau1 = X.get_t();
    //     // let tau2 = SE2::Log(&SE2::Exp(&tau1));
    //     // assert_matrices_approx_eq!(tau1, tau2, 1e-5);
    //
    //     let tau1 = <SE2 as LieTrait>::Ttype::new(2.0, 1.1, 1.0);
    //     println!("tau1{tau1}");
    //     let tau2 = SE2::Log(&SE2::Exp(&tau1));
    //     println!("tau2{tau2}");
    //     assert_matrices_approx_eq!(tau1, tau2, 1e-5);
    // }

    #[test]
    // fn jacobians_nan_test() {
    //     let X = SE2::from_xytheta(0.0, 0.0, 0.0);
    //     assert_no_nan!(X.right_jacobian());
    //     assert_no_nan!(X.left_jacobian());
    //     assert_no_nan!(X.right_jacobian_inv());
    //     assert_no_nan!(X.left_jacobian_inv());
    // }

    // #[test]
    // fn adj_test() {
    //     let X = SE2::from_xytheta(1.0, 1.0, 0.0);
    //     let adj1 = <SE2 as LieAdjointTrait>::adjoint_matrix(&X);
    // }

    // TODO: Check this test
    // #[test]
    // fn se2_adj_test() {
    //     let X = SE2::from_x(&SE2::Exp(&<SE2 as LieTypes>::Ttype::new(1.0, 1.0, 1.0)));
    //
    //     println!("x{}", X.get_x());
    //     println!("adj{}", X.adjoint_matrix());
    //
    //     println!("rj{}", X.right_jacobian());
    //     println!("lj{}", X.left_jacobian());
    //     println!("rji{}", X.right_jacobian_inv());
    //     println!("lji{}", X.left_jacobian_inv());
    // }

    // #[test]
    // fn jacobian_properties() {
    //     let X = SE2::from_xytheta(1.0, 1.0, 1.0);
    //     let adj = X.adjoint_matrix();
    //
    //     let lj = X.left_jacobian();
    //     let lji = X.left_jacobian_inv();
    //     assert_matrices_approx_eq!(lj.try_inverse().unwrap(), lji, 1e-5);
    //
    //     let rj = X.right_jacobian();
    //     let rji = X.right_jacobian_inv();
    //     println!("{rji}");
    //     println!("{}", rj.try_inverse().unwrap());
    //
    //     assert_matrices_approx_eq!(rj.try_inverse().unwrap(), rji, 1e-5);
    //     println!("{adj}");
    //     println!("{}", lj * rji);
    //     assert_matrices_approx_eq!(adj, lj * rji, 1e-5);
    //
    //     //assert_matrices_approx_eq!(lji * adj, rj, 1e-5);
    // }
    //
    // #[test]
    // fn jacobian_boundaries() {
    //     let local_eps = 1e-3;
    //     let t_out = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, <SE2 as LieTypes>::EPS * 1.01);
    //     let se2_out = SE2::from_x(&SE2::Exp(&t_out));
    //
    //     let t_in = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, <SE2 as LieTypes>::EPS * 0.99);
    //     let se2_in = SE2::from_x(&SE2::Exp(&t_in));
    //
    //     assert_matrices_approx_eq!(se2_out.left_jacobian(), se2_in.left_jacobian(), local_eps);
    //     assert_matrices_approx_eq!(se2_out.right_jacobian(), se2_in.right_jacobian(), local_eps);
    //     assert_matrices_approx_eq!(
    //         se2_out.left_jacobian_inv(),
    //         se2_in.left_jacobian_inv(),
    //         local_eps
    //     );
    //     assert_matrices_approx_eq!(
    //         se2_out.right_jacobian_inv(),
    //         se2_in.right_jacobian_inv(),
    //         local_eps
    //     );
    //
    //     let local_eps = 1e-3;
    //     let t_out = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, -<SE2 as LieTypes>::EPS * 1.01);
    //     let se2_out = SE2::from_x(&SE2::Exp(&t_out));
    //
    //     let t_in = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, -<SE2 as LieTypes>::EPS * 0.99);
    //     let se2_in = SE2::from_x(&SE2::Exp(&t_in));
    //
    //     assert_matrices_approx_eq!(se2_out.left_jacobian(), se2_in.left_jacobian(), local_eps);
    //     assert_matrices_approx_eq!(se2_out.right_jacobian(), se2_in.right_jacobian(), local_eps);
    //     assert_matrices_approx_eq!(
    //         se2_out.left_jacobian_inv(),
    //         se2_in.left_jacobian_inv(),
    //         local_eps
    //     );
    //     assert_matrices_approx_eq!(
    //         se2_out.right_jacobian_inv(),
    //         se2_in.right_jacobian_inv(),
    //         local_eps
    //     );
    // }
    #[test]
    fn cmp_pymlg1() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let t: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 2.0, 0.1).into();
        let x = t.Exp();
        //exp
        let exp_test = np_to_na::<3, 3>(
            " 
            [[ 0.995004165278 -0.099833416647  0.898417472029]
            [ 0.099833416647  0.995004165278  2.046626680156]
            [ 0.              0.              1.            ]] ",
        );
        //ljac
        let test_lj = np_to_na::<3, 3>(
            " 
            [[ 0.998334166468 -0.04995834722   1.015825279712]
            [ 0.04995834722   0.998334166468 -0.466266801563]
            [ 0.              0.              1.            ]] ",
        );
        //rjac
        let test_rj = np_to_na::<3, 3>(
            " 
            [[ 0.998334166468  0.04995834722  -0.982508609078]
            [-0.04995834722   0.998334166468  0.532900142832]
            [ 0.              0.              1.            ]] ",
        );
        //lji
        let test_lji = np_to_na::<3, 3>(
            " 
            [[ 9.991665277447e-01  5.000000000000e-02 -9.916652774470e-01]
            [-5.000000000000e-02  9.991665277447e-01  5.166694451060e-01]
            [ 1.092927146822e-16  0.000000000000e+00  1.000000000000e+00]] ",
        );
        //rji
        let test_rji = np_to_na::<3, 3>(
            " 
            [[ 0.999166527745 -0.05            1.008334722553]
            [ 0.05            0.999166527745 -0.483330554894]
            [ 0.              0.              1.            ]] ",
        );
        //adj
        let test_adj = np_to_na::<3, 3>(
            " 
                [[ 0.995004165278 -0.099833416647  2.046626680156]
                [ 0.099833416647  0.995004165278 -0.898417472029]
                [ 0.              0.              1.            ]] ",
        );

        assert_matrices_approx_eq!(x.Log().into_inner(), t, 1e-5);
        assert_matrices_approx_eq!(x.into_inner().to_matrix(), exp_test, 1e-5);
        assert_matrices_approx_eq!(x.Log().left_jacobian(), test_lj, 1e-5);
        assert_matrices_approx_eq!(x.Log().right_jacobian(), test_rj, 1e-5);
        assert_matrices_approx_eq!(x.Log().left_jacobian_inv(), test_lji, 1e-5);
        assert_matrices_approx_eq!(x.Log().right_jacobian_inv(), test_rji, 1e-5);
        assert_matrices_approx_eq!(x.adjoint(), test_adj, 1e-5);
    }

    // #[test]
    // fn cmp_pymlg2() {
    //     // This test verifies the group with
    //     // set element x and composition operation, here
    //     // multiplication, on eq. 3
    //     let t = <SE2 as LieTypes>::Ttype::new(0.0, 0.0, 0.0);
    //     let x = SE2::from_x(&SE2::Exp(&t));
    //     //exp
    //     let exp_test = np_to_na::<3, 3>(
    //         "
    //         [[ 1. -0.  0.]
    //         [ 0.  1.  0.]
    //         [ 0.  0.  1.]] ",
    //     );
    //     //ljac
    //     let test_lj = np_to_na::<3, 3>(
    //         "
    //         [[ 1. -0.  0.]
    //         [ 0.  1.  0.]
    //         [ 0.  0.  1.]] ",
    //     );
    //     //rjac
    //     let test_rj = np_to_na::<3, 3>(
    //         "
    //         [[ 1. -0.  0.]
    //         [ 0.  1.  0.]
    //         [ 0.  0.  1.]] ",
    //     );
    //     //lji
    //     let test_lji = np_to_na::<3, 3>(
    //         "
    //         [[1. 0. 0.]
    //         [0. 1. 0.]
    //         [0. 0. 1.]] ",
    //     );
    //     //rji
    //     let test_rji = np_to_na::<3, 3>(
    //         "
    //         [[1. 0. 0.]
    //         [0. 1. 0.]
    //         [0. 0. 1.]] ",
    //     );
    //     //adj
    //     let test_adj = np_to_na::<3, 3>(
    //         "
    //         [[ 1. -0. -0.]
    //         [ 0.  1. -0.]
    //         [ 0.  0.  1.]] ",
    //     );
    //     assert_matrices_approx_eq!(x.get_t(), t, 1e-5);
    //     assert_matrices_approx_eq!(x.get_x(), exp_test, 1e-5);
    //     assert_matrices_approx_eq!(x.left_jacobian(), test_lj, 1e-5);
    //     assert_matrices_approx_eq!(x.right_jacobian(), test_rj, 1e-5);
    //     assert_matrices_approx_eq!(x.left_jacobian_inv(), test_lji, 1e-5);
    //     assert_matrices_approx_eq!(x.right_jacobian_inv(), test_rji, 1e-5);
    //     assert_matrices_approx_eq!(x.adjoint_matrix(), test_adj, 1e-5);
    // }

    #[test]
    fn cmp_pymlg3() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let t: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(-1.0, -3.0, -1.1).into();
        let x = t.Exp();
        //exp
        let exp_test = np_to_na::<3, 3>(
            " 
                [[ 0.453596121426  0.891207360061 -2.300380905259]
                [-0.891207360061  0.453596121426 -1.933834728736]
                [ 0.              0.              1.            ]] ",
        );
        //ljac
        let test_lj = np_to_na::<3, 3>(
            " 
                [[ 0.810188509147  0.496730798704 -1.182164459326]
                [-0.496730798704  0.810188509147  0.969241155694]
                [ 0.              0.              1.            ]] ",
        );
        //rjac
        let test_rj = np_to_na::<3, 3>(
            " 
                [[ 0.810188509147 -0.496730798704  1.527276260878]
                [ 0.496730798704  0.810188509147  0.06609424896 ]
                [ 0.              0.              1.            ]] ",
        );
        //lji
        let test_lji = np_to_na::<3, 3>(
            " 
                [[ 0.897072783071 -0.55            1.593570197208]
                [ 0.55            0.897072783071 -0.219289408377]
                [-0.             -0.              1.            ]] ",
        );
        //rji
        let test_rji = np_to_na::<3, 3>(
            " 
                [[ 8.970727830714e-01  5.500000000000e-01 -1.406429802792e+00]
                [-5.500000000000e-01  8.970727830714e-01  7.807105916233e-01]
                [-7.269300604379e-17 -3.634650302190e-17  1.000000000000e+00]] ",
        );
        //adj
        let test_adj = np_to_na::<3, 3>(
            " 
                [[ 0.453596121426  0.891207360061 -1.933834728736]
                [-0.891207360061  0.453596121426  2.300380905259]
                [ 0.              0.              1.            ]] ",
        );
        assert_matrices_approx_eq!(x.Log().into_inner(), t, 1e-5);
        assert_matrices_approx_eq!(x.into_inner().to_matrix(), exp_test, 1e-5);
        assert_matrices_approx_eq!(x.Log().left_jacobian(), test_lj, 1e-5);
        assert_matrices_approx_eq!(x.Log().right_jacobian(), test_rj, 1e-5);
        assert_matrices_approx_eq!(x.Log().left_jacobian_inv(), test_lji, 1e-5);
        assert_matrices_approx_eq!(x.Log().right_jacobian_inv(), test_rji, 1e-5);
        assert_matrices_approx_eq!(x.adjoint(), test_adj, 1e-5);
    }
}
