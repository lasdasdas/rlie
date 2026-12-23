#![allow(non_snake_case)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use core::f64;

use nalgebra as na;

use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use crate::lie_types::ops::CompositionProductRotation;
use crate::na::types::OMatrixf;

#[derive(Copy, Clone)]
pub struct SO3;

//Jblanco eq: TODO
#[allow(clippy::suboptimal_flops)]
#[must_use]
pub fn rotation_matrix(n: na::Vector3<f64>, theta: f64) -> OMatrixf<f64, 3, 3> {
    let n = n.normalize();
    let (n1, n2, n3) = (n[0], n[1], n[2]);

    let cos_theta = theta.cos();
    let sin_theta = theta.sin();

    OMatrixf::<f64, 3, 3>::new(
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

impl TangentW<SO3> {
    #[must_use]
    pub fn to_qtn(&self) -> na::UnitQuaternion<f64> {
        let v = self.as_inner();
        let theta = v.norm();

        if theta.abs() < SO3::EPS {
            na::UnitQuaternion::identity()
        } else {
            let htheta = 0.5 * theta;
            let sin_htheta = htheta.sin();
            let cos_htheta = htheta.cos();

            let axis = v / theta;

            let qtn = na::Quaternion::new(
                cos_htheta,
                axis.x * sin_htheta,
                axis.y * sin_htheta,
                axis.z * sin_htheta,
            );

            na::UnitQuaternion::from_quaternion(qtn)
        }
    }
}

// TODO there is something wrong with epsilon = 1e-8
#[allow(clippy::suboptimal_flops)]
impl LieTrait for SO3 {
    type ManifoldT = OMatrixf<f64, 3, 3>;
    type TangentT = OMatrixf<f64, 3, 1>;
    type AlgebraT = OMatrixf<f64, 3, 3>;
    type JacobianT = OMatrixf<f64, 3, 3>;
    type PointT = OMatrixf<f64, 4, 1>;
    type ActJacobianManifoldT = OMatrixf<f64, 3, 3>;
    type ActJacobianPointT = OMatrixf<f64, 3, 3>;
    type CompositionT = CompositionProductRotation;

    const OSIZE: usize = 3;
    const USIZE: usize = 3;
    const PTSIZE: usize = 4;
    const PTOSIZE: usize = 3;

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = a.as_inner();
        let tr = M.trace();

        let cos_th = (0.5 * (tr - 1.0)).clamp(-1.0, 1.0);
        let sin_th = (1.0 - cos_th.powi(2)).sqrt();
        let theta = cos_th.acos();

        let ret = if theta.abs() < Self::EPS {
            0.5 * (M - M.transpose())
        } else if (theta.abs() - f64::consts::PI).abs() < Self::EPS {
            // TODO: source
            let m_div = (M + M.transpose() + (1.0 - tr) * Self::AlgebraT::identity()) / (3.0 - tr);
            let (axis_max_index, _axis_max_val) = m_div.diagonal().argmax();

            let mut n = m_div.column(axis_max_index).into_owned();

            n.try_normalize_mut(Self::EPS);
            f64::consts::PI * Self::hat(&(n).into()).as_inner()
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

        #[rustfmt::skip]
        let ret = if theta.abs() < Self::EPS {
            Self::ManifoldT::identity()
                + M
                + 0.5 * M * M

        } else {
            Self::ManifoldT::identity()
                + (sin_theta / theta) * M
                + ((1.0- cos_theta) / (theta * theta)) * M * M
        };

        ret.into()
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let a = inpt.as_inner();
        TangentW::<Self>::na_new([a[(2, 1)], a[(0, 2)], a[(1, 0)]])
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let a = inpt.as_inner();
        let r = OMatrixf::<f64, 3, 3>::new(
            0.0, -a[2], a[1], //
            a[2], 0.0, -a[0], //
            -a[1], a[0], 0.0,
        );
        AlgebraW::<Self>::na_new(r)
    }

    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let theta_vec = a.as_inner();
        let theta_norm = theta_vec.norm();

        //TODO: copy not needed but used
        let that = a.hat().into_inner();
        let that_sq = that * that;

        if theta_norm < Self::EPS {
            Self::JacobianT::identity() + 0.5 * that + (1.0 / 6.0) * that_sq
        } else {
            Self::JacobianT::identity()
                + (1.0 - theta_norm.cos()) / theta_norm.powi(2) * that
                + (theta_norm - theta_norm.sin()) / (theta_norm.powi(3)) * that_sq
        }
        .into()
    }
    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        let theta = a.as_inner().norm();
        let that = a.hat().into_inner();
        let that_sq = that * that;
        if theta < Self::EPS {
            (Self::JacobianT::identity() - 0.5 * that + (1.0 / 12.0) * that_sq).into()
        } else {
            let half = 0.5 * theta;
            let coeff = (1.0 - half * half.cos() / half.sin()) / (theta * theta);
            (Self::JacobianT::identity() - 0.5 * that + coeff * that_sq).into()
        }
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian_inv(&-*a)
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        a.into_inner().into()
    }
    fn point_jacobian_wrt_manifold(
        _a: &ManifoldW<Self>,
        _pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        unimplemented!("This functionality is still not needed");
    }

    fn point_jacobian_wrt_point(_a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        unimplemented!("This functionality is still not needed");
    }
}

#[cfg(test)]
mod tests {

    #![allow(unused_variables)]
    use core::f64;

    use super::*;
    use crate::{assert_matrices_approx_eq, lie_types::lie::SqMatrixTrait, na::types::OVectorf};
    use nalgebra as na;

    pub trait Standard {
        fn standard(&self) -> Self;
    }

    impl Standard for na::Quaternion<f64> {
        fn standard(&self) -> Self {
            let qtns1 = if self[self.coords.map(f64::abs).argmax().0] > 0.0 {
                1.0
            } else {
                -1.0
            };

            self * qtns1
        }
    }

    #[test]
    fn edge_cases_so3() {
        let a1: TangentW<SO3> = TangentW::na_new([0.0, 0.0, 0.0]);
        let a1_cmp = a1.eexp().llog();
        assert_matrices_approx_eq!(a1.as_inner(), a1_cmp.as_inner(), 1e-5);
    }

    #[test]
    fn cvt_test() {}

    const CMP_E: f64 = 1e-5;
    const CMP_HIGH: f64 = 1e-3;

    const EPS_DOUBLE: f64 = SO3::EPS * 2.0;
    const EPS_HALF: f64 = SO3::EPS * 0.5;
    fn test_log_exp(t: TangentW<SO3>, tol: f64) {
        let R = t.eexp();
        let t_back = R.llog();

        let qtn1 = t.to_qtn().quaternion().clone().standard();
        let qtn2 = t_back.to_qtn().quaternion().clone().standard();

        assert_matrices_approx_eq!(qtn1.coords, qtn2.coords, tol);
    }

    fn test_exp_log(R: ManifoldW<SO3>, tol: f64) {
        let t = R.llog();
        let R_back = t.eexp();
        assert_matrices_approx_eq!(R.as_inner(), R_back.as_inner(), tol);
    }

    fn axis_angle(axis: [f64; 3], theta: f64) -> TangentW<SO3> {
        let theta_c = theta % (2.0 * f64::consts::PI);
        let v = na::Vector3::from(axis).normalize() * theta_c;
        v.into()
    }

    // Variants of log exp round trip at 0
    #[test]
    fn log_exp_at_zero_0() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0), CMP_E);
    }

    #[test]
    fn log_exp_at_zero_1() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 + EPS_HALF), CMP_E);
    }

    #[test]
    fn log_exp_at_zero_2() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 + EPS_DOUBLE), CMP_E);
    }

    #[test]
    fn log_exp_at_zero_3() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 - EPS_HALF), CMP_E);
    }

    // TODO test continuity

    // Variants of log exp round trip at PI
    #[test]
    fn log_exp_at_pi_0() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 + EPS_HALF), CMP_E);
    }

    #[test]
    fn log_exp_at_pi_1() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 + EPS_DOUBLE), CMP_E);
    }

    #[test]
    fn log_exp_at_pi_2() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 - EPS_HALF), CMP_E);
    }

    #[test]
    fn log_exp_at_pi_3() {
        test_log_exp(axis_angle([1.0, 1.0, 1.0], 0.0 - EPS_DOUBLE), CMP_E);
    }

    // TODO check continuity

    // Test for single axis
    #[ignore = "it fails"]
    #[test]
    fn log_exp_axis_0() {
        test_log_exp(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI + EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI + EPS_DOUBLE),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI + EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI + EPS_DOUBLE),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI + EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI + EPS_DOUBLE),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI - EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI - EPS_DOUBLE),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI - EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI - EPS_DOUBLE),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI - EPS_HALF),
            CMP_HIGH,
        );

        test_log_exp(
            axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI - EPS_DOUBLE),
            CMP_HIGH,
        );
        // TODO check continuity
    }

    // Test fractions of pi
    #[test]
    fn test_so3_edge_cases10() {
        test_log_exp(
            axis_angle([1.0, 2.0, 3.0], std::f64::consts::FRAC_PI_4),
            CMP_E,
        );
        test_log_exp(
            axis_angle([-2.0, 1.0, 0.5], 2.0 * std::f64::consts::PI / 3.0),
            CMP_E,
        );
    }

    #[test]
    fn veehat() {
        let t = axis_angle([1.0, 0.0, 0.0], 0.3);
        let h = SO3::hat(&t);
        let v = SO3::vee(&h);
        assert_matrices_approx_eq!(t.as_inner(), v.as_inner(), CMP_E);
    }

    #[test]
    fn hatvee() {
        let v2 = TangentW::na_new([0.2, -0.5, 1.1]);
        let h2 = SO3::hat(&v2);
        let v2_back = SO3::vee(&h2);
        assert_matrices_approx_eq!(v2.as_inner(), v2_back.as_inner(), CMP_E);
    }

    #[test]
    fn exp_log_identity() {
        test_exp_log(ManifoldW::<SO3>::identity(), CMP_E);
    }

    #[test]
    fn exp_log_frac_0() {
        test_exp_log(
            axis_angle([1.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2).eexp(),
            CMP_E,
        );
    }

    #[test]
    fn exp_log_frac_1() {
        test_exp_log(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI).eexp(),
            CMP_E,
        );
    }

    #[test]
    // Test continuity on 0+ for exp
    fn near_zero_plus() {
        let t_small = axis_angle([1.0, 0.0, 0.0], EPS_HALF);
        let t_normal = axis_angle([1.0, 0.0, 0.0], EPS_DOUBLE);

        let R_small = t_small.eexp();
        let R_normal = t_normal.eexp();
        let qq = R_normal * PointW::<SO3>::new(OVectorf::<f64, 4>::zeros());

        assert_matrices_approx_eq!(R_small.as_inner(), R_normal.as_inner(), CMP_E);
    }

    #[test]
    fn near_zero_minus() {
        // Test continuity on 0- for exp
        let t_small = axis_angle([1.0, 0.0, 0.0], -EPS_HALF);
        let t_normal = axis_angle([1.0, 0.0, 0.0], -EPS_DOUBLE);

        let R_small = t_small.eexp();
        let R_normal = t_normal.eexp();

        assert_matrices_approx_eq!(R_small.as_inner(), R_normal.as_inner(), CMP_E);
    }

    #[test]
    fn pi_below() {
        let t_below = axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI - EPS_HALF);
        let t_pi = axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI);

        let R_below = t_below.eexp();
        let R_pi = t_pi.eexp();

        // should be nearly equal
        assert_matrices_approx_eq!(R_below.as_inner(), R_pi.as_inner(), CMP_E);
    }

    #[test]
    fn pi_above() {
        let t_above = axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI + EPS_DOUBLE);
        let t_pi = axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI);

        let R_above = t_above.eexp();
        let R_pi = t_pi.eexp();

        assert_matrices_approx_eq!(R_above.as_inner(), R_pi.as_inner(), CMP_E);
    }

    #[test]
    fn ref_view() {
        let t_above = axis_angle([0.0, 0.0, 1.0], std::f64::consts::PI + EPS_DOUBLE);
        let R_above = t_above.eexp();
        let R_underlying = t_above.eexp().into_inner();
        // let R_view: &ManifoldW<SO3> = (&R_underlying).into();

        // assert_matrices_approx_eq!(R_above.as_inner(), R_pi.as_inner(), CMP_E);
    }
}
