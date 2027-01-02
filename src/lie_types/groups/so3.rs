// SO3 math uses conventional upper/lower-case variable names.
#![allow(non_snake_case)]

use core::f64;

use nalgebra as na;

use crate::lie_types::composition::CompositionSO3;
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW, assert_lie_shapes_all,
};
use crate::lie_types::matrix::ScalarMatrix;
use crate::lie_types::scalar::{LIE_EPS_F64, LieScalar, RealLift, RealPart};
use crate::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SO3<S: LieScalar + RealLift + RealPart + 'static = f64>(
    core::marker::PhantomData<fn() -> S>,
);

const SO3_SMALL_ANGLE: f64 = 1e-3;

/// Returns `(sin θ/θ, (1-cos θ)/θ², (θ-sin θ)/θ³)`.
fn so3_coeffs<S: LieScalar + RealLift + RealPart>(theta: S) -> (S, S, S) {
    let theta2 = theta * theta;
    if theta.real_f64().abs() < SO3_SMALL_ANGLE {
        let theta4 = theta2 * theta2;
        let theta6 = theta4 * theta2;
        (
            S::one() - theta2 / S::from_f64(6.0) + theta4 / S::from_f64(120.0)
                - theta6 / S::from_f64(5040.0),
            S::from_f64(0.5) - theta2 / S::from_f64(24.0) + theta4 / S::from_f64(720.0)
                - theta6 / S::from_f64(40320.0),
            S::from_f64(1.0 / 6.0) - theta2 / S::from_f64(120.0) + theta4 / S::from_f64(5040.0)
                - theta6 / S::from_f64(362880.0),
        )
    } else {
        let (sin, cos) = (theta.sin(), theta.cos());
        (
            sin / theta,
            (S::one() - cos) / theta2,
            (theta - sin) / (theta2 * theta),
        )
    }
}

fn so3_left_jacobian_inv_coeff<S: LieScalar + RealLift + RealPart>(theta: S) -> S {
    let theta2 = theta * theta;
    if theta.real_f64().abs() < SO3_SMALL_ANGLE {
        let theta4 = theta2 * theta2;
        let theta6 = theta4 * theta2;
        S::from_f64(1.0 / 12.0)
            + theta2 / S::from_f64(720.0)
            + theta4 / S::from_f64(30240.0)
            + theta6 / S::from_f64(1_209_600.0)
    } else {
        let half = S::from_f64(0.5) * theta;
        (S::one() - half * half.cos() / half.sin()) / theta2
    }
}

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

impl TangentW<SO3<f64>> {
    #[must_use]
    pub fn to_qtn(&self) -> na::UnitQuaternion<f64> {
        let v = self.as_inner();
        let theta = v.norm();

        if theta.abs() < LIE_EPS_F64 {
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

#[allow(clippy::suboptimal_flops)]
impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for SO3<S> {
    type Scalar = S;
    type Of<S2: LieScalar + RealLift + RealPart + 'static> = SO3<S2>;

    type ManifoldT = OMatrixf<S, 3, 3>;
    type TangentT = OMatrixf<S, 3, 1>;
    type AlgebraT = OMatrixf<S, 3, 3>;
    type JacobianT = OMatrixf<S, 3, 3>;
    type PointT = OMatrixf<S, 4, 1>;
    type ActJacobianManifoldT = OMatrixf<S, 3, 3>;
    type ActJacobianPointT = OMatrixf<S, 3, 3>;
    type CompositionT = CompositionSO3<S>;

    type ODim = nalgebra::Const<3>;
    type UDim = nalgebra::Const<3>;
    type PtDim = nalgebra::Const<4>;
    type PtODim = nalgebra::Const<3>;

    const SHAPE_CONTRACT: () = assert_lie_shapes_all::<Self>();

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        let m = a.as_inner();
        let trace = m[(0, 0)] + m[(1, 1)] + m[(2, 2)];
        let cos_theta = ((trace - S::one()) * S::from_f64(0.5)).clamp_unit();

        let w = m - m.transpose();
        let vee = OVectorf::<S, 3>::new(w[(2, 1)], w[(0, 2)], w[(1, 0)]);
        let sin_theta_abs = vee.dot(&vee).sqrt() * S::from_f64(0.5);

        let v = if cos_theta.real_f64() > 1.0 - 1e-8 {
            // Near identity: theta/sin(theta) ~ 1 + theta^2/6 + 7*theta^4/360.
            // Use sin_theta_abs^2 as a stable theta^2 proxy.
            let s2 = sin_theta_abs * sin_theta_abs;
            let factor = S::from_f64(0.5)
                + s2 / S::from_f64(12.0)
                + s2 * s2 * (S::from_f64(7.0) / S::from_f64(720.0));
            vee * factor
        } else if sin_theta_abs.real_f64() < 1e-5 && cos_theta.real_f64() < 0.0 {
            // Near pi: vee direction is noisy. Recover axis from symmetric part
            // (R + R^T + (1-trace)*I) / (3-trace) = n*n^T, then restore sign
            // from vee = 2*sin(theta)*n and use the actual angle.
            let one = S::one();
            let m_div = (m + m.transpose() + OMatrixf::<S, 3, 3>::identity() * (one - trace))
                / (S::from_f64(3.0) - trace);
            let mut axis_idx = 0usize;
            let mut best = m_div[(0, 0)].real_f64();
            for i in 1..3 {
                let v = m_div[(i, i)].real_f64();
                if v > best {
                    best = v;
                    axis_idx = i;
                }
            }
            let mut axis = m_div.column(axis_idx).into_owned();
            let norm = axis.dot(&axis).sqrt();
            if norm.real_f64() > 0.0 {
                axis /= norm;
            } else {
                axis = OVectorf::<S, 3>::zeros();
                axis[axis_idx] = one;
            }
            if sin_theta_abs.real_f64() >= 5e-8 {
                // Away from exact pi, vee = 2*sin(theta)*n carries the true
                // axis sign; use the principal log branch.
                if axis.dot(&vee).real_f64() < 0.0 {
                    axis = -axis;
                }
            } else {
                // Within roundoff of pi (including the existing SE3
                // test_around_pi perturbing PI by +/-2e-8) the skew-part sign
                // is ambiguous. Canonicalize the leading axis component
                // positive so log(exp(t)) stays on one branch across pi.
                let mut lead = 0usize;
                while lead < 2 && axis[lead].real_f64().abs() <= 1e-12 {
                    lead += 1;
                }
                if axis[lead].real_f64() < 0.0 {
                    axis = -axis;
                }
            }
            let theta = sin_theta_abs.atan2(cos_theta);
            // If the canonical axis sign is opposite to vee, use the equivalent
            // non-principal angle 2*pi - theta so exp(log(R)) == R exactly.
            let theta = if axis.dot(&vee).real_f64() < 0.0 {
                S::from_f64(core::f64::consts::TAU) - theta
            } else {
                theta
            };
            axis * theta
        } else {
            let theta = sin_theta_abs.atan2(cos_theta);
            vee * (theta / (S::from_f64(2.0) * sin_theta_abs))
        };
        Self::hat(&TangentW::<Self>::new(v))
    }

    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
        let m = a.as_inner();
        let phi = OVectorf::<S, 3>::new(m[(2, 1)], m[(0, 2)], m[(1, 0)]);
        // Pure-dual fast path: when all real parts of phi are zero, eps_i*eps_j == 0 implies
        // exp(a) = I + hat(phi) (first-order nilpotent algebra element).
        // Uses extracted phi only (diagonal entries are ignored, like the general path).
        if phi[0].real_f64() == 0.0 && phi[1].real_f64() == 0.0 && phi[2].real_f64() == 0.0 {
            return ManifoldW::<Self>::new(
                OMatrixf::<S, 3, 3>::identity()
                    + Self::hat(&TangentW::<Self>::new(phi)).into_inner(),
            );
        }
        let theta = phi.dot(&phi).sqrt();
        let phi_hat = Self::hat(&TangentW::<Self>::new(phi)).into_inner();
        let phi_hat2 = phi_hat * phi_hat;
        let (a1, b1, _) = so3_coeffs(theta);
        ManifoldW::<Self>::new(OMatrixf::<S, 3, 3>::identity() + phi_hat * a1 + phi_hat2 * b1)
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let a = inpt.as_inner();
        TangentW::<Self>::new(OVectorf::<S, 3>::new(a[(2, 1)], a[(0, 2)], a[(1, 0)]))
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let v = inpt.as_inner();
        AlgebraW::<Self>::new(OMatrixf::<S, 3, 3>::new(
            S::zero(),
            -v[2],
            v[1],
            v[2],
            S::zero(),
            -v[0],
            -v[1],
            v[0],
            S::zero(),
        ))
    }

    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let theta = a.as_inner().dot(a.as_inner()).sqrt();
        let that = Self::hat(a).into_inner();
        let that_sq = that * that;
        let (_, c1, c2) = so3_coeffs(theta);
        JacobianW::<Self>::new(OMatrixf::<S, 3, 3>::identity() + that * c1 + that_sq * c2)
    }

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        let theta = a.as_inner().dot(a.as_inner()).sqrt();
        let that = Self::hat(a).into_inner();
        let that_sq = that * that;
        let coeff = so3_left_jacobian_inv_coeff(theta);
        JacobianW::<Self>::new(
            OMatrixf::<S, 3, 3>::identity() - that * S::from_f64(0.5) + that_sq * coeff,
        )
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian_inv(&-*a)
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(*a.as_inner())
    }

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let r = *a.as_inner();
        let p = OVectorf::<S, 3>::new(pt.as_inner()[0], pt.as_inner()[1], pt.as_inner()[2]);
        let sk = Self::hat(&TangentW::<Self>::new(p)).into_inner();
        ActJacobianManifoldW::<Self>::new(-r * sk)
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        ActJacobianPointW::<Self>::new(*a.as_inner())
    }

    fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self> {
        // SO(3) inverse is transpose (closed form; avoids generic Gauss-Jordan).
        ManifoldW::new(a.as_inner().transpose())
    }
}

// Storage/shape metadata must match the actual nalgebra storage.
const _: () = {
    // Matrix-group manifold representation is a 3x3 rotation matrix.
    assert!(<<SO3<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NROWS == 3);
    assert!(<<SO3<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NCOLS == 3);
};

const _: () = <SO3<f64> as LieTrait>::SHAPE_CONTRACT;

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    #![allow(unused_variables)]
    use core::f64;

    use super::*;
    use crate::{assert_matrices_approx_eq, lie_types::matrix::SqMatrixTrait, na::types::OVectorf};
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

    const CMP_E: f64 = 1e-5;
    const CMP_HIGH: f64 = 1e-3;

    const EPS_DOUBLE: f64 = crate::lie_types::scalar::LIE_EPS_F64 * 2.0;
    const EPS_HALF: f64 = crate::lie_types::scalar::LIE_EPS_F64 * 0.5;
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
        TangentW::<SO3>::new(OVectorf::<f64, 3>::new(v.x, v.y, v.z))
    }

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

    #[test]
    fn log_exp_at_pi_0() {
        test_log_exp(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI + EPS_HALF),
            CMP_E,
        );
    }

    #[test]
    fn log_exp_at_pi_1() {
        test_log_exp(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI + EPS_DOUBLE),
            CMP_E,
        );
    }

    #[test]
    fn log_exp_at_pi_2() {
        test_log_exp(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI - EPS_HALF),
            CMP_E,
        );
    }

    #[test]
    fn log_exp_at_pi_3() {
        test_log_exp(
            axis_angle([1.0, 1.0, 1.0], std::f64::consts::PI - EPS_DOUBLE),
            CMP_E,
        );
    }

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
    }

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
        let r_above = t_above.eexp();
        let r_underlying = t_above.eexp().into_inner();
        assert_matrices_approx_eq!(r_above.as_inner(), &r_underlying, 0.0);
    }

    #[test]
    fn so3_point_jacobians() {
        let t: TangentW<SO3> = TangentW::na_new([0.2, -0.1, 0.3]);
        let g = t.eexp();
        let pt: PointW<SO3> = PointW::na_new([1.0, 2.0, 3.0, 1.0]);

        let j_manifold = g.point_jacobian_wrt_manifold(&pt);
        let j_point = g.point_jacobian_wrt_point();
        assert_matrices_approx_eq!(j_point.as_inner(), g.as_inner(), 1e-12);

        let base = g * pt;
        let eps = 1e-7;
        for k in 0..3 {
            let mut delta = [0.0_f64; 3];
            delta[k] = eps;
            let tau = TangentW::<SO3>::na_new(delta);
            let g_pert = g * tau.eexp();
            let p_pert = g_pert * pt;
            let num = (*p_pert.as_inner() - *base.as_inner()) / eps;
            for r in 0..3 {
                assert!(
                    (num[r] - j_manifold.as_inner()[(r, k)]).abs() < 1e-5,
                    "so3 manifold jacobian mismatch at ({r},{k})"
                );
            }
        }
    }

    #[test]
    fn log_near_pi_preserves_axis_sign() {
        // Regression for L2: near-pi log must preserve axis direction.
        let axis = na::Vector3::new(1.0, 2.0, -3.0).normalize();
        let theta = std::f64::consts::PI - 1e-7;
        let t = TangentW::<SO3>::new(OVectorf::<f64, 3>::new(
            axis.x * theta,
            axis.y * theta,
            axis.z * theta,
        ));
        let r = t.eexp();
        let t_back = r.llog();
        assert_matrices_approx_eq!(t.as_inner(), t_back.as_inner(), 1e-6);
    }

    #[test]
    fn log_near_pi_wide_range_accuracy() {
        // Regression for L3: general branch near pi must be stable.
        for &delta in &[1e-3, 1e-4, 1e-5, 2e-6, 1.5e-6, 1e-6, 1e-7] {
            let theta = std::f64::consts::PI - delta;
            let t = axis_angle([1.0, 2.0, 3.0], theta);
            let r = t.eexp();
            let t_back = r.llog();
            assert_matrices_approx_eq!(t.as_inner(), t_back.as_inner(), 1e-5);
        }
    }

    #[test]
    fn small_angle_log_exp_stability() {
        // Regression for L1: small angles around 1e-8 must not cancel.
        for &theta in &[0.0, 1e-12, 1e-10, 1e-8, 2e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
            let t = axis_angle([1.0, 0.5, -0.2], theta);
            let r = t.eexp();
            let t_back = r.llog();
            assert_matrices_approx_eq!(t.as_inner(), t_back.as_inner(), 1e-9);
        }
    }

    #[test]
    fn small_angle_jacobians_stable() {
        // Regression for L1: jacobians must not collapse at 1e-8.
        for &theta in &[1e-8, 2e-8, 1e-6, 1e-4, 1e-3] {
            let t = axis_angle([1.0, 0.5, -0.2], theta);
            let jl = SO3::left_jacobian(&t);
            let jl_inv = SO3::left_jacobian_inv(&t);
            let id = na::SMatrix::<f64, 3, 3>::identity();
            let prod = *jl.as_inner() * *jl_inv.as_inner();
            assert_matrices_approx_eq!(&prod, &id, 1e-8);
        }
    }

    #[test]
    fn small_angle_threshold_parity_dual() {
        use crate::lie_types::scalar::DualN;

        let thetas = [
            0.0,
            1e-10,
            1e-6,
            1e-4,
            1e-3 - 1e-9,
            1e-3,
            1e-3 + 1e-9,
            1e-2,
            1.0,
        ];
        for &theta in &thetas {
            let values = [theta, -0.5 * theta, 0.25 * theta];
            let phi =
                TangentW::<SO3>::new(OVectorf::<f64, 3>::new(values[0], values[1], values[2]));
            let r = phi.eexp();
            let jl = SO3::left_jacobian(&phi);
            let log_back = r.llog();
            assert_matrices_approx_eq!(phi.as_inner(), log_back.as_inner(), 1e-9);

            let phi_dual =
                TangentW::<SO3<DualN<2>>>::new(OVectorf::<DualN<2>, 3>::from_fn(|i, _| {
                    DualN::<2>::from_lanes(
                        values[i],
                        [
                            if i == 0 { 1.0 } else { 0.0 },
                            if i == 1 { 1.0 } else { 0.0 },
                        ],
                    )
                }));
            let r_dual = phi_dual.eexp().into_inner();
            let jl_dual = SO3::<DualN<2>>::left_jacobian(&phi_dual).into_inner();
            assert_matrices_approx_eq!(&r_dual.map(|v| v.re), r.as_inner(), 1e-9);
            assert_matrices_approx_eq!(&jl_dual.map(|v| v.re), jl.as_inner(), 1e-9);

            let h = 1e-6;
            for (lane, comp) in [(0usize, 0usize), (1, 1)] {
                let mut plus = values;
                let mut minus = values;
                plus[comp] += h;
                minus[comp] -= h;
                let eval = |v: [f64; 3]| {
                    let t = TangentW::<SO3>::new(OVectorf::<f64, 3>::new(v[0], v[1], v[2]));
                    (t.eexp().into_inner(), SO3::left_jacobian(&t).into_inner())
                };
                let (r_plus, jl_plus) = eval(plus);
                let (r_minus, jl_minus) = eval(minus);
                let dr_fd = (r_plus - r_minus) / (2.0 * h);
                let djl_fd = (jl_plus - jl_minus) / (2.0 * h);
                let dr_eps = r_dual.map(|v| v.eps[lane]);
                let djl_eps = jl_dual.map(|v| v.eps[lane]);
                assert_matrices_approx_eq!(&dr_eps, &dr_fd, 1e-5);
                assert_matrices_approx_eq!(&djl_eps, &djl_fd, 1e-5);
            }
        }
    }
}
