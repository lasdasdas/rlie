#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
use core::f64;

use crate::sophus_na::lie_types::core::*;
use nalgebra as na;

pub struct SO3;

/// Rodrigues' rotation matrix
pub fn rotation_matrix(n: na::Vector3<f64>, theta: f64) -> na::SMatrix<f64, 3, 3> {
    let n = n.normalize(); // ensure n is a unit vector
    let (n1, n2, n3) = (n[0], n[1], n[2]);

    let cos_theta = theta.cos();
    let sin_theta = theta.sin();

    na::SMatrix::<f64, 3, 3>::new(
        cos_theta + n1 * n1 * (1.0 - cos_theta),
        n1 * n2 * (1.0 - cos_theta) - n3 * sin_theta,
        n1 * n3 * (1.0 - cos_theta) + n2 * sin_theta,
        n2 * n1 * (1.0 - cos_theta) + n3 * sin_theta,
        cos_theta + n2 * n2 * (1.0 - cos_theta),
        n2 * n3 * (1.0 - cos_theta) - n1 * sin_theta,
        n3 * n1 * (1.0 - cos_theta) - n2 * sin_theta,
        n3 * n2 * (1.0 - cos_theta) + n1 * sin_theta,
        cos_theta + n3 * n3 * (1.0 - cos_theta),
    )
}

impl LieTrait for SO3 {
    type ManifoldT = na::SMatrix<f64, 3, 3>;
    type TangentT = na::SMatrix<f64, 3, 1>;
    type AlgebraT = na::SMatrix<f64, 3, 3>;

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = a.as_inner();

        let tr = M.trace();

        let cos_th = 0.5 * (tr - 1.0).clamp(-1.0, 1.0);
        let sin_th = (1.0 - cos_th.powi(2)).sqrt();

        let theta = cos_th.acos();

        let ret = if theta.abs() < SO3::EPS {
            0.5 * (M - M.transpose())
        } else if (theta.abs() - f64::consts::PI).abs() < SO3::EPS {
            //
            //
            //
            let m_div = (M + M.transpose() + (1.0 - tr) * Self::AlgebraT::identity()) / (3.0 - tr);
            let (axis_max_index, axis_max_val) = m_div.diagonal().argmax();

            let mut n = m_div.column(axis_max_index).into_owned();

            debug_assert!((tr + 1.0).abs() < 0.05);
            debug_assert!((n.norm() - axis_max_val.sqrt()).abs() < 0.05);

            n.try_normalize_mut(SO3::EPS);

            f64::consts::PI * SO3::hat(&(n).into()).as_inner()
        } else {
            theta / (2.0 * sin_th) * (M - M.transpose())
        };

        ret.into()
    }
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
        let M = a.as_inner();
        let theta = a.vee().as_inner().norm();
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        let ret = if theta.abs() < SO3::EPS {
            Self::ManifoldT::identity() + M + 0.5 * M * M
        } else {
            Self::ManifoldT::identity()  // Arg1
                + (sin_theta / theta) * M  // Arg2
                +  ((1.0- cos_theta) / (theta * theta)) * M * M
        };

        ret.into()
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let a = inpt.as_inner();
        Self::TangentT::new(a[(2, 1)], a[(0, 2)], a[(1, 0)]).into()
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let a = inpt.as_inner();
        let r = Self::AlgebraT::new(
            0.0, -a[2], a[1], //
            a[2], 0.0, -a[0], //
            -a[1], a[0], 0.0,
        );
        r.into()
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use super::*;
    use crate::assert_matrices_approx_eq;
    use nalgebra as na;

    #[test]
    fn edge_cases_so3() {
        let a1: TangentW<SO3> = <SO3 as LieTrait>::TangentT::new(0.0, 0.0, 0.0).into();
        let a1_cmp = a1.Exp().Log();
        assert_matrices_approx_eq!(a1.as_inner(), a1_cmp.as_inner(), 1e-5);
    }

    #[test]
    fn cvt_test() {}

    const CMP_E: f64 = 1e-4; // A common, small tolerance
    fn roundtrip_log_exp(t: TangentW<SO3>, tol: f64) {
        let R = t.Exp();
        let t_back = R.Log();
        assert_matrices_approx_eq!(t.as_inner(), t_back.as_inner(), tol);
    }

    fn roundtrip_exp_log(R: ManifoldW<SO3>, tol: f64) {
        let t = R.Log();
        let R_back = t.Exp();
        assert_matrices_approx_eq!(R.as_inner(), R_back.as_inner(), tol);
    }

    fn axis_angle(axis: [f64; 3], theta: f64) -> TangentW<SO3> {
        let v = na::Vector3::from(axis).normalize() * theta;
        <SO3 as LieTrait>::TangentT::new(v[0], v[1], v[2]).into()
    }

    #[test]
    fn test_so3_edge_cases1() {
        // 1. Zero tangent vector
        roundtrip_log_exp(axis_angle([1.0, 0.0, 0.0], 0.0), 1e-8);
    }

    #[test]
    fn test_so3_edge_cases2() {
        roundtrip_log_exp(axis_angle([0.0, 1.0, 0.0], 1e-10), 1e-8);
    }

    #[test]
    fn test_so3_edge_cases3() {
        roundtrip_log_exp(axis_angle([0.0, 0.0, 1.0], 1e-6), 1e-8);
    }

    #[test]
    fn test_so3_edge_cases4() {
        roundtrip_log_exp(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI - 1e-8),
            1e-6,
        );
    }

    #[test]
    fn test_so3_edge_cases5() {
        roundtrip_log_exp(
            axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI - 1e-8),
            1e-6,
        );
    }

    #[test]
    fn test_so3_edge_cases6() {
        roundtrip_log_exp(
            axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI - 1e-8),
            1e-6,
        );
    }

    #[test]
    fn test_so3_edge_cases7() {
        roundtrip_log_exp(axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI), 1e-6);
    }

    #[test]
    fn test_so3_edge_cases8() {
        roundtrip_log_exp(axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI), 1e-6);
    }

    #[test]
    fn test_so3_edge_cases9() {
        roundtrip_log_exp(axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI), 1e-6);
    }

    #[test]
    fn test_so3_edge_cases10() {
        roundtrip_log_exp(
            axis_angle([1.0, 2.0, 3.0], std::f64::consts::FRAC_PI_4),
            1e-8,
        );
    }

    #[test]
    fn test_so3_edge_cases11() {
        roundtrip_log_exp(
            axis_angle([-2.0, 1.0, 0.5], 2.0 * std::f64::consts::PI / 3.0),
            1e-8,
        );
    }

    #[test]
    fn test_so3_edge_cases12() {
        roundtrip_log_exp(axis_angle([0.0, 0.0, 1.0], -1e-6), 1e-8);
    }

    #[test]
    fn test_so3_edge_cases13() {
        roundtrip_log_exp(axis_angle([1.0, 1.0, 0.0], -std::f64::consts::PI), 1e-6);
    }

    #[test]
    fn test_so3_edge_cases14() {
        roundtrip_log_exp(
            axis_angle([0.0, 1.0, 0.0], 4.0 * std::f64::consts::PI),
            1e-6,
        );
    }

    #[test]
    fn test_so3_edge_cases15() {
        let t = axis_angle([1.0, 0.0, 0.0], 0.3);
        let h = SO3::hat(&t);
        let v = SO3::vee(&h);
        assert_matrices_approx_eq!(t.as_inner(), v.as_inner(), 1e-12);
    }

    #[test]
    fn test_so3_edge_cases16() {
        let v2 = <SO3 as LieTrait>::TangentT::new(0.2, -0.5, 1.1).into();
        let h2 = SO3::hat(&v2);
        let v2_back = SO3::vee(&h2);
        assert_matrices_approx_eq!(v2.as_inner(), v2_back.as_inner(), 1e-12);
    }

    #[test]
    fn test_so3_edge_cases17() {
        roundtrip_exp_log(
            ManifoldW::<SO3>::from(<SO3 as LieTrait>::ManifoldT::identity()),
            1e-8,
        );
    }

    #[test]
    fn test_so3_edge_cases18() {
        roundtrip_exp_log(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2).Exp(),
            1e-8,
        );
    }

    #[test]
    fn test_so3_edge_cases19() {
        roundtrip_exp_log(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI).Exp(),
            1e-6,
        );
    }
    #[test]
    fn test_so3_edge_cases20() {
        roundtrip_log_exp(axis_angle([0.3, 0.4, 0.5], 1e-12), 1e-8);
    }

    #[test]
    fn near_zero() {
        let eps = 1.1 * SO3::EPS;
        let t_small = axis_angle([1.0, 0.0, 0.0], eps);
        let t_normal = axis_angle([1.0, 0.0, 0.0], 1e-6);

        let R_small = t_small.Exp();
        let R_normal = t_normal.Exp();

        assert_matrices_approx_eq!(R_small.as_inner(), R_normal.as_inner(), CMP_E);
    }

    #[test]
    fn pi_below() {
        let eps = 1.1 * SO3::EPS;
        let t_below = axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI - eps);
        let t_pi = axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI);

        let R_below = t_below.Exp();
        let R_pi = t_pi.Exp();

        // should be nearly equal
        assert_matrices_approx_eq!(R_below.as_inner(), R_pi.as_inner(), CMP_E);
    }

    #[test]
    fn pi_above() {
        let eps = 1.1 * SO3::EPS;
        let t_above = axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI + eps);
        let t_pi = axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI);

        let R_above = t_above.Exp();
        let R_pi = t_pi.Exp();

        assert_matrices_approx_eq!(R_above.as_inner(), R_pi.as_inner(), CMP_E);
    }
}
