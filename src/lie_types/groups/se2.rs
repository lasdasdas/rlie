use crate::lie_types::composition::CompositionSE2;
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use crate::lie_types::matrix::ScalarMatrix;
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SE2<S: LieScalar + RealLift + RealPart + 'static = f64>(
    core::marker::PhantomData<fn() -> S>,
);

/// Skew-symmetric 2x2 of a scalar, over any scalar.
pub fn skew_symmetric2<S: LieScalar + RealLift + RealPart + 'static>(th: S) -> OMatrixf<S, 2, 2> {
    OMatrixf::<S, 2, 2>::new(S::zero(), -th, th, S::zero())
}

/// Angle below which the SE2 series branches are used. The closed forms for
/// `(1 - cos θ)/θ` and the Jacobian translation terms suffer catastrophic
/// cancellation near `sqrt(f64::EPSILON)`; at this threshold both the series
/// and closed forms agree to near machine precision.
const SE2_SMALL_ANGLE_EPS_F64: f64 = 1.0e-3;

/// The SE2 `V` matrix `exp(θ ẑ)`, over any scalar.
fn get_v<S: LieScalar + RealLift + RealPart + 'static>(theta: S) -> OMatrixf<S, 2, 2> {
    let i = OMatrixf::<S, 2, 2>::identity();
    let x1 = skew_symmetric2(S::one());

    if theta.real_f64().abs() < SE2_SMALL_ANGLE_EPS_F64 {
        let theta2 = theta * theta;
        let theta4 = theta2 * theta2;
        let a = S::one() - theta2 / S::from_f64(6.0) + theta4 / S::from_f64(120.0);
        let b =
            theta * (S::from_f64(0.5) - theta2 / S::from_f64(24.0) + theta4 / S::from_f64(720.0));
        return i * a + x1 * b;
    }

    i * (theta.sin() / theta) + x1 * ((S::one() - theta.cos()) / theta)
}

/// Closed-form inverse of [`get_v`].
///
/// `V = a*I + b*J` with `J=[[0,-1],[1,0]]` has inverse `(a*I - b*J)/(a^2+b^2)`.
/// This avoids generic Gauss-Jordan and keeps the singularity check explicit.
fn get_v_inv<S: LieScalar + RealLift + RealPart + 'static>(theta: S) -> OMatrixf<S, 2, 2> {
    let i = OMatrixf::<S, 2, 2>::identity();
    let x1 = skew_symmetric2(S::one());

    let (a, b) = if theta.real_f64().abs() < SE2_SMALL_ANGLE_EPS_F64 {
        let theta2 = theta * theta;
        let theta4 = theta2 * theta2;
        (
            S::one() - theta2 / S::from_f64(6.0) + theta4 / S::from_f64(120.0),
            theta * (S::from_f64(0.5) - theta2 / S::from_f64(24.0) + theta4 / S::from_f64(720.0)),
        )
    } else {
        (theta.sin() / theta, (S::one() - theta.cos()) / theta)
    };
    let det = a * a + b * b;
    let det_re = det.real_f64().abs();
    assert!(
        det_re > 1e-14,
        "singular SE2 V matrix in get_v_inv (|det|={det_re})"
    );
    i * (a / det) - x1 * (b / det)
}

impl<S: LieScalar + RealLift + RealPart + 'static> ManifoldW<SE2<S>> {
    #[must_use]
    pub fn get_rotation(&self) -> ActJacobianPointW<SE2<S>> {
        ActJacobianPointW::<SE2<S>>::new(self.as_inner().fixed_view::<2, 2>(0, 0).into_owned())
    }

    #[must_use]
    pub fn get_translation(&self) -> PointW<SE2<S>> {
        PointW::<SE2<S>>::new(self.as_inner().fixed_view::<2, 1>(0, 2).into_owned())
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for SE2<S> {
    type Scalar = S;
    type Of<S2: LieScalar + RealLift + RealPart + 'static> = SE2<S2>;

    type ActJacobianManifoldT = OMatrixf<S, 2, 3>;
    type ActJacobianPointT = OMatrixf<S, 2, 2>;
    type AlgebraT = OMatrixf<S, 3, 3>;
    type JacobianT = OMatrixf<S, 3, 3>;
    type ManifoldT = OMatrixf<S, 3, 3>;
    type PointT = OVectorf<S, 2>;
    type TangentT = OMatrixf<S, 3, 1>;

    type CompositionT = CompositionSE2<S>;
    type ODim = nalgebra::Const<3>;
    type UDim = nalgebra::Const<3>;
    type PtDim = nalgebra::Const<2>;
    type PtODim = nalgebra::Const<2>;

    const SHAPE_CONTRACT: () = crate::lie_types::lie::assert_lie_shapes_all::<Self>();

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let m = inpt.as_inner();

        let cos_th = m[(0, 0)].clamp_unit();
        let sin_th = m[(1, 0)].clamp_unit();

        let theta = sin_th.atan2(cos_th);

        let v_inv = get_v_inv(theta);
        let translation = OVectorf::<S, 2>::new(m[(0, 2)], m[(1, 2)]);
        let v_invp = v_inv * translation;

        TangentW::<Self>::new(OVectorf::<S, 3>::new(v_invp[0], v_invp[1], theta)).hat()
    }

    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let t = Self::vee(inpt).into_inner();

        let cos_th = t[2].cos();
        let sin_th = t[2].sin();

        let v = get_v(t[2]);
        let vp = v * t.fixed_view::<2, 1>(0, 0);

        ManifoldW::<Self>::new(OMatrixf::<S, 3, 3>::new(
            cos_th,
            -sin_th,
            vp[0],
            sin_th,
            cos_th,
            vp[1],
            S::zero(),
            S::zero(),
            S::one(),
        ))
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.as_inner();
        TangentW::<Self>::new(OVectorf::<S, 3>::new(m[(0, 2)], m[(1, 2)], m[(1, 0)]))
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let t = inpt.as_inner();
        let ang = t[2];

        AlgebraW::<Self>::new(OMatrixf::<S, 3, 3>::new(
            S::zero(),
            -ang,
            t[0],
            ang,
            S::zero(),
            t[1],
            S::zero(),
            S::zero(),
            S::zero(),
        ))
    }

    #[allow(clippy::suboptimal_flops)]
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let t = a.as_inner();
        let p1 = t[0];
        let p2 = t[1];
        let theta: S = t[2];
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        let theta2 = theta * theta;
        let small = S::from_f64(SE2_SMALL_ANGLE_EPS_F64);
        if theta > -small && theta < small {
            // Series through the degree needed for the full 3x3 block.
            let theta3 = theta2 * theta;
            let theta4 = theta2 * theta2;
            let rot = S::one() - theta2 / S::from_f64(6.0) + theta4 / S::from_f64(120.0);
            let skew = theta / S::from_f64(2.0) - theta3 / S::from_f64(24.0);
            let trans_linear = theta / S::from_f64(6.0) - theta3 / S::from_f64(120.0);
            let trans_const =
                S::from_f64(0.5) - theta2 / S::from_f64(24.0) + theta4 / S::from_f64(720.0);
            JacobianW::<Self>::new(OMatrixf::<S, 3, 3>::new(
                rot,
                -skew,
                p2 * trans_const + p1 * trans_linear,
                skew,
                rot,
                -p1 * trans_const + p2 * trans_linear,
                S::zero(),
                S::zero(),
                S::one(),
            ))
        } else {
            JacobianW::<Self>::new(OMatrixf::<S, 3, 3>::new(
                sin_theta / theta,
                (cos_theta - S::one()) / theta,
                (theta * p1 + p2 - p2 * cos_theta - p1 * sin_theta) / theta2,
                (S::one() - cos_theta) / theta,
                sin_theta / theta,
                (-p1 + theta * p2 + p1 * cos_theta - p2 * sin_theta) / theta2,
                S::zero(),
                S::zero(),
                S::one(),
            ))
        }
    }

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        let theta: S = a.as_inner()[2];
        let jl = Self::left_jacobian(a).into_inner();
        let v_inv = get_v_inv(theta);
        let m_col = jl.fixed_view::<2, 1>(0, 2).into_owned();
        let mut out = OMatrixf::<S, 3, 3>::zeros();
        out.fixed_view_mut::<2, 2>(0, 0).copy_from(&v_inv);
        out.fixed_view_mut::<2, 1>(0, 2)
            .copy_from(&(-v_inv * m_col));
        out[(2, 2)] = S::one();
        JacobianW::<Self>::new(out)
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian_inv(&-*a)
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let mut ret = OMatrixf::<S, 3, 3>::zeros();

        let r = a.as_inner().fixed_view::<2, 2>(0, 0).into_owned();
        let t = OVectorf::<S, 2>::new(a.as_inner()[(0, 2)], a.as_inner()[(1, 2)]);

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);

        ret[(0, 2)] = t[1];
        ret[(1, 2)] = -t[0];

        ret[(2, 2)] = S::one();

        JacobianW::<Self>::new(ret)
    }

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let mut ret = OMatrixf::<S, 2, 3>::zeros();
        let r = a.as_inner().fixed_view::<2, 2>(0, 0).into_owned();

        let sk = skew_symmetric2(S::one());

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);

        let col = r * sk * pt.as_inner().fixed_view::<2, 1>(0, 0);
        ret.fixed_view_mut::<2, 1>(0, 2).copy_from(&col);
        ActJacobianManifoldW::<Self>::new(ret)
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        ActJacobianPointW::<Self>::new(a.as_inner().fixed_view::<2, 2>(0, 0).into_owned())
    }

    fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self> {
        let r = a.as_inner().fixed_view::<2, 2>(0, 0).into_owned();
        let t = a.as_inner().fixed_view::<2, 1>(0, 2).into_owned();
        let rt = r.transpose();
        let mut out = OMatrixf::<S, 3, 3>::identity();
        out.fixed_view_mut::<2, 2>(0, 0).copy_from(&rt);
        out.fixed_view_mut::<2, 1>(0, 2).copy_from(&(-rt * t));
        ManifoldW::new(out)
    }
}

// Storage/shape metadata must match the actual nalgebra storage.
const _: () = {
    // Matrix-group manifold representation is a 3x3 homogeneous matrix.
    assert!(<<SE2<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NROWS == 3);
    assert!(<<SE2<f64> as LieTrait>::ManifoldT as ScalarMatrix>::NCOLS == 3);
};

const _: () = <SE2<f64> as crate::lie_types::lie::LieTrait>::SHAPE_CONTRACT;

#[cfg(test)]
mod test_se2 {

    #![allow(unused_variables)]
    use nalgebra as na;

    use crate::{
        assert_matrices_approx_eq,
        lie_types::matrix::{FromDMatrix, ToDMatrix},
    };

    use super::*;
    #[test]
    fn se2_vee_hat() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.0, 3.0]);
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }

    #[test]
    #[allow(clippy::float_cmp)] // Exact round-trip expected for linear hat/vee.
    fn se2_hat_vee_does_not_wrap_angles() {
        // `hat` is linear; angles beyond (-pi, pi] must round-trip unchanged.
        for theta in [4.0, -4.0, 10.0] {
            let t = TangentW::<SE2>::na_new([0.5, -0.25, theta]);
            let back = t.hat().vee();
            assert_matrices_approx_eq!(t.as_inner(), back.as_inner(), 1e-12);
            assert_eq!(back.as_inner()[2], theta);
        }

        let t1 = TangentW::<SE2>::na_new([0.3, -0.2, 2.0]);
        let t2 = TangentW::<SE2>::na_new([-0.1, 0.4, 2.5]);
        let sum = TangentW::<SE2>::na_new([0.2, 0.2, 4.5]);
        let hats = t1.hat().into_inner() + t2.hat().into_inner();
        assert_matrices_approx_eq!(hats, sum.hat().into_inner(), 1e-12);
    }

    #[test]
    fn se2_left_jacobian_matches_dual_and_finite_difference() {
        use crate::lie_types::scalar::Dual;

        let p = [0.4, -0.3];
        for theta in [
            0.0,
            1.0e-10,
            SE2_SMALL_ANGLE_EPS_F64 * 0.5,
            SE2_SMALL_ANGLE_EPS_F64,
            SE2_SMALL_ANGLE_EPS_F64 * 2.0,
            0.7,
            -1.2,
        ] {
            let tangent = na::SVector::<f64, 3>::new(p[0], p[1], theta);
            let base = SE2::<f64>::left_jacobian(&TangentW::<SE2>::na_new(tangent)).into_inner();
            assert!(base.iter().all(|x| x.is_finite()));

            // Away from the tiny-angle branch, f64 `left_jacobian` uses the
            // closed form; `h = 1e-4` keeps its cancellation near θ = 0
            // tractable while still giving a stable central difference.
            let h = 1.0e-4;
            for k in 0..3 {
                let seeded = na::SVector::<Dual, 3>::from_fn(|i, _| {
                    if i == k {
                        Dual::seed(tangent[i])
                    } else {
                        Dual::constant(tangent[i])
                    }
                });
                let dual =
                    SE2::<Dual>::left_jacobian(&TangentW::<SE2<Dual>>::new(seeded)).into_inner();

                let mut plus = tangent;
                let mut minus = tangent;
                plus[k] += h;
                minus[k] -= h;
                let jp = SE2::<f64>::left_jacobian(&TangentW::<SE2>::na_new(plus)).into_inner();
                let jm = SE2::<f64>::left_jacobian(&TangentW::<SE2>::na_new(minus)).into_inner();
                let numeric = (jp - jm) / (2.0 * h);

                for r in 0..3 {
                    for c in 0..3 {
                        let analytic = dual[(r, c)].eps_lane(0);
                        let expected = numeric[(r, c)];
                        assert!(
                            (analytic - expected).abs() < 1.0e-3,
                            "theta={theta}, k={k}, ({r},{c}): dual {analytic} vs fd {expected}",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn se2_left_and_right_jacobian_match_exp_derivative() {
        use crate::lie_types::scalar::Dual;

        let p = [0.4, -0.3];
        for theta in [
            0.0,
            1.0e-8,
            SE2_SMALL_ANGLE_EPS_F64 * 0.5,
            SE2_SMALL_ANGLE_EPS_F64,
            SE2_SMALL_ANGLE_EPS_F64 * 2.0,
            0.7,
            -1.2,
        ] {
            let tangent = na::SVector::<f64, 3>::new(p[0], p[1], theta);
            let exp =
                SE2::<f64>::exp(&SE2::<f64>::hat(&TangentW::<SE2>::na_new(tangent))).into_inner();
            let left = SE2::<f64>::left_jacobian(&TangentW::<SE2>::na_new(tangent)).into_inner();
            let right = SE2::<f64>::right_jacobian(&TangentW::<SE2>::na_new(tangent)).into_inner();

            for k in 0..3 {
                let seeded = na::SVector::<Dual, 3>::from_fn(|i, _| {
                    if i == k {
                        Dual::seed(tangent[i])
                    } else {
                        Dual::constant(tangent[i])
                    }
                });
                let dual_exp =
                    SE2::<Dual>::exp(&SE2::<Dual>::hat(&TangentW::<SE2<Dual>>::new(seeded)))
                        .into_inner();
                let derivative = dual_exp.map(|d: Dual| d.eps_lane(0));

                let mut basis = na::SVector::<f64, 3>::zeros();
                basis[k] = 1.0;

                // Exp(t + e_k) = Exp(t) Exp(J_r(t) e_k)
                // and Exp(t + e_k) = Exp(J_l(t) e_k) Exp(t).
                let right_step =
                    SE2::<f64>::hat(&TangentW::<SE2>::na_new(right * basis)).into_inner();
                let expected_right = exp * right_step;
                assert_matrices_approx_eq!(derivative, expected_right, 1.0e-6);

                let left_step =
                    SE2::<f64>::hat(&TangentW::<SE2>::na_new(left * basis)).into_inner();
                let expected_left = left_step * exp;
                assert_matrices_approx_eq!(derivative, expected_left, 1.0e-6);
            }
        }
    }

    #[test]
    fn se2_exp_log() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.0, 1e-10]);
        let t2 = t1.eexp().llog();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // Small integer loop index to f64.
    fn se2_dual_exp_log() {
        use crate::lie_types::scalar::Dual;
        use crate::lie_types::se3::SE3;
        use crate::lie_types::so3::SO3;

        fn assert_lie<T: LieTrait>() {}
        assert_lie::<SE2<Dual>>();
        assert_lie::<SE3<Dual>>();
        assert_lie::<SO3<Dual>>();

        // Seed one component at a time: exp then log is the identity, so the
        // derivative lane must come back as the identity matrix.
        for k in 0..3 {
            let t = OVectorf::<Dual, 3>::from_fn(|i, _| {
                let value = 0.2 * (i as f64 + 1.0);
                if i == k {
                    Dual::seed(value)
                } else {
                    Dual::constant(value)
                }
            });
            let back = TangentW::<SE2<Dual>>::new(t).eexp().llog();
            for i in 0..3 {
                let expected = if i == k { 1.0 } else { 0.0 };
                assert!(
                    (back.as_inner()[i].eps_lane(0) - expected).abs() < 1e-6,
                    "k={k} i={i}: eps {} != {expected}",
                    back.as_inner()[i].eps_lane(0)
                );
            }
        }
    }

    #[test]
    fn se2_adj() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.0, 1.0]);
        let t2 = t1.eexp();
        println!("{}", t2.as_inner());

        let t2 = t1.eexp().adjoint();
        println!("{}", t2.as_inner());
        // assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }
    #[test]
    fn dimtest() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.2, 1.3]);

        dbg!(&t1.as_inner());
        dbg!(&t1.to_dm());

        let shape = t1.as_inner().shape();
        let dshape = t1.to_dm().shape();

        dbg!(shape);
        dbg!(dshape);
        let t1fdm = TangentW::<SE2>::from_dm(t1.to_dm());
        dbg!(&t1fdm.to_dm());
        assert_eq!(shape, dshape);

        let mut a = na::DVector::<f64>::zeros(2);
        a[0] = 4.0;
        a[1] = 5.0;

        dbg!(&a);

        let ptfdm = PointW::<SE2>::from_dv(a);
        dbg!(&ptfdm.as_inner());
    }
}
