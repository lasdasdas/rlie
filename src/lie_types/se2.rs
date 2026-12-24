#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, CompositionTrait, JacobianW, LieTrait,
    ManifoldW, PointW, SqMatrixTrait, TangentW,
};
use crate::lie_types::ops::CompositionProductEuclideanExtra;
use crate::lie_types::scalar::{Dual, LieScalar};
use crate::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SE2<S: LieScalar = f64>(core::marker::PhantomData<fn() -> S>);

fn wrap_to_pi(angle: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
    const PI: f64 = std::f64::consts::PI;
    let mut result = angle.rem_euclid(TWO_PI);
    if result > PI {
        result -= TWO_PI;
    }
    result
}

/// Angle reduction for any scalar: the wrap is a constant shift almost
/// everywhere, so a dual keeps its derivative.
fn wrap_to_pi_generic<S: LieScalar>(angle: S) -> S {
    let a = angle.to_f64();
    let wrapped = wrap_to_pi(a);
    if wrapped == a {
        angle
    } else {
        angle + S::from_f64(wrapped - a)
    }
}

/// Skew-symmetric 2x2 of a scalar, over any scalar.
pub fn skew_symmetric2_generic<S: LieScalar>(th: S) -> OMatrixf<S, 2, 2> {
    OMatrixf::<S, 2, 2>::new(S::zero(), -th, th, S::zero())
}

/// The SE2 `V` matrix `exp(θ ẑ)`, over any scalar.
fn get_v_generic<S: LieScalar>(theta: S) -> OMatrixf<S, 2, 2> {
    let i = OMatrixf::<S, 2, 2>::identity();
    let x1 = skew_symmetric2_generic(S::one());

    if theta.to_f64().abs() < S::eps().to_f64() {
        return i;
    }

    i * (theta.sin() / theta) + x1 * ((S::one() - theta.cos()) / theta)
}

impl CompositionProductEuclideanExtra<Self> for SE2<f64> {
    fn get_rotation(rhs: ManifoldW<Self>) -> ActJacobianPointW<Self> {
        rhs.into_inner()
            .fixed_view::<2, 2>(0, 0)
            .into_owned()
            .into()
    }
    fn get_translation(rhs: ManifoldW<Self>) -> PointW<Self> {
        rhs.into_inner()
            .fixed_view::<2, 1>(0, 2)
            .into_owned()
            .into()
    }
}
impl ManifoldW<SE2<f64>> {
    #[must_use]
    pub fn from_x(a: OMatrixf<f64, 3, 3>) -> Self {
        a.into()
    }
    fn get_rotation(&self) -> ActJacobianPointW<SE2<f64>> {
        SE2::<f64>::get_rotation(*self)
    }
    fn get_translation(&self) -> PointW<SE2<f64>> {
        SE2::<f64>::get_translation(*self)
    }
}

impl<S: LieScalar> LieTrait for SE2<S> {
    type Of<S2: LieScalar> = SE2<S2>;

    fn map_manifold_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: ManifoldW<SE2<S1>>,
        f: F,
    ) -> ManifoldW<SE2<S2>> {
        ManifoldW::new(x.into_inner().map(f))
    }

    fn map_tangent_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: TangentW<SE2<S1>>,
        f: F,
    ) -> TangentW<SE2<S2>> {
        TangentW::new(x.into_inner().map(f))
    }

    fn map_point_scalar<S1: LieScalar, S2: LieScalar, F: Fn(S1) -> S2>(
        x: PointW<SE2<S1>>,
        f: F,
    ) -> PointW<SE2<S2>> {
        PointW::new(x.into_inner().map(f))
    }

    fn seed_point(k: usize) -> PointW<SE2<Dual>> {
        PointW::new(OVectorf::<Dual, 2>::from_fn(|i, _| {
            if i == k {
                Dual::seed(0.0)
            } else {
                Dual::constant(0.0)
            }
        }))
    }

    fn point_to_dvector<S2: LieScalar>(p: PointW<SE2<S2>>) -> na::DVector<S2> {
        na::DVector::from_iterator(
            Self::PTOSIZE,
            p.as_inner().iter().take(Self::PTOSIZE).copied(),
        )
    }

    fn tangent_to_dvector<S2: LieScalar>(t: TangentW<SE2<S2>>) -> na::DVector<S2> {
        na::DVector::from_iterator(3, t.as_inner().iter().copied())
    }

    fn seed_tangent(k: usize) -> TangentW<SE2<Dual>> {
        TangentW::new(OVectorf::<Dual, 3>::from_fn(|i, _| {
            if i == k {
                Dual::seed(0.0)
            } else {
                Dual::constant(0.0)
            }
        }))
    }

    type ActJacobianManifoldT = OMatrixf<S, 2, 3>;
    type ActJacobianPointT = OMatrixf<S, 2, 2>;
    type AlgebraT = OMatrixf<S, 3, 3>;
    type JacobianT = OMatrixf<S, 3, 3>;
    type ManifoldT = OMatrixf<S, 3, 3>;
    type PointT = OVectorf<S, 2>;
    type TangentT = OMatrixf<S, 3, 1>;

    type CompositionT = CompositionSE2<S>;
    const OSIZE: usize = 3;
    const USIZE: usize = 3;
    const PTSIZE: usize = 3;
    const PTOSIZE: usize = 2;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let m = inpt.as_inner();

        let cos_th = m[(0, 0)].clamp_unit();
        let sin_th = m[(1, 0)].clamp_unit();

        let theta = sin_th.atan2(cos_th);

        let v_inv = get_v_generic(theta).inverse();
        let translation = OVectorf::<S, 2>::new(m[(0, 2)], m[(1, 2)]);
        let v_invp = v_inv * translation;

        TangentW::<Self>::new(OVectorf::<S, 3>::new(v_invp[0], v_invp[1], theta)).hat()
    }

    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let t = Self::vee(inpt).into_inner();

        let cos_th = t[2].cos();
        let sin_th = t[2].sin();

        let v = get_v_generic(t[2]);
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
        let ang = wrap_to_pi_generic(t[2]);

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
        if theta.to_f64().abs() < S::eps().to_f64() {
            // Taylor expansion for very small rotations and L'Hopital's rule
            // Until maximum 3rd order Taylor expansion, to smooth a bit
            JacobianW::<Self>::new(OMatrixf::<S, 3, 3>::new(
                S::one() - theta2 / S::from_f64(6.0),
                -theta / S::from_f64(2.0),
                p2 / S::from_f64(2.0) + p1 * (theta / S::from_f64(6.0)),
                -theta / S::from_f64(2.0),
                S::one() - theta2 / S::from_f64(6.0),
                -(p1 / S::from_f64(2.0)) + p2 * (theta / S::from_f64(6.0)),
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
        JacobianW::<Self>::new(Self::left_jacobian(a).into_inner().inverse())
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(Self::right_jacobian(a).into_inner().inverse())
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let mut ret = OMatrixf::<S, 3, 3>::zeros();

        let r = a.as_inner().fixed_view::<2, 2>(0, 0).into_owned();
        let t = OVectorf::<S, 2>::new(a.as_inner()[(0, 2)], a.as_inner()[(1, 2)]);

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);

        ret[(0, 2)] = t[1];
        ret[(1, 2)] = -t[0];

        ret[(2, 2)] = S::one();

        ret.into()
    }

    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let mut ret = OMatrixf::<S, 2, 3>::zeros();
        let r = a.as_inner().fixed_view::<2, 2>(0, 0).into_owned();

        let sk = skew_symmetric2_generic(S::one());

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&r);

        let col = r * sk * pt.as_inner().fixed_view::<2, 1>(0, 0);
        ret.fixed_view_mut::<2, 1>(0, 2).copy_from(&col);
        ActJacobianManifoldW::<Self>::new(ret)
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        ActJacobianPointW::<Self>::new(a.as_inner().fixed_view::<2, 2>(0, 0).into_owned())
    }
}

/// Planar rigid composition for a scalar-parameterized `SE2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionSE2<S: LieScalar>(core::marker::PhantomData<S>);

impl<S: LieScalar> CompositionTrait<SE2<S>> for CompositionSE2<S> {
    fn comp(rhs: ManifoldW<SE2<S>>, lhs: ManifoldW<SE2<S>>) -> ManifoldW<SE2<S>> {
        ManifoldW::new(rhs.into_inner() * lhs.into_inner())
    }

    fn comp_assign(self_: &mut ManifoldW<SE2<S>>, rhs: ManifoldW<SE2<S>>) {
        self_.inner *= rhs.inner;
    }

    fn comp_pt(rhs: ManifoldW<SE2<S>>, lhs: PointW<SE2<S>>) -> PointW<SE2<S>> {
        let m = rhs.inner;
        let p = lhs.inner;
        PointW::new(OVectorf::<S, 2>::new(
            m[(0, 0)] * p[0] + m[(0, 1)] * p[1] + m[(0, 2)],
            m[(1, 0)] * p[0] + m[(1, 1)] * p[1] + m[(1, 2)],
        ))
    }

    fn comp_pt_assign(self_: &mut PointW<SE2<S>>, rhs: ManifoldW<SE2<S>>) {
        *self_ = Self::comp_pt(rhs, *self_);
    }
}

#[cfg(test)]
mod test_se2 {

    #![allow(unused_variables)]
    use nalgebra as na;

    use crate::{
        assert_matrices_approx_eq,
        lie_types::lie::{FromDMatrix, ToDMatrix},
    };

    use super::*;
    #[test]
    fn se2_vee_hat() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.0, 3.0]);
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }
    #[test]
    fn se2_exp_log() {
        let t1: TangentW<SE2> = TangentW::na_new([1.0, 1.0, 1e-10]);
        let t2 = t1.eexp().llog();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }

    #[test]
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
                    (back.as_inner()[i].eps - expected).abs() < 1e-6,
                    "k={k} i={i}: eps {} != {expected}",
                    back.as_inner()[i].eps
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
