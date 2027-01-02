//! Unique edge-parity and Lie-boundary coverage beyond the contract suite:
//! external custom Lie type/edge support, identity-config SE3 parity, and
//! small-angle/near-pi exp/log boundaries.
#![allow(clippy::items_after_statements)] // Test keeps helper closures/fns near scenarios.

#[path = "../support/assertions.rs"]
mod assertions;
#[path = "../support/edge_contract.rs"]
mod edge_contract;
#[path = "../support/fd.rs"]
mod fd;

use rlie::edges::impls::binary_lie_between::{BetweenSE3EdgeAnalytic, BetweenSE3EdgeAutodiff};
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::lie::{LieTrait, ManifoldW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::vertices::vertex::{BoxedVertex, LieVertex};

macro_rules! se3_identity_fixture {
    ($edge_ty:ty) => {{
        let edge = <$edge_ty>::try_new_raw(
            ManifoldW::<SE3>::identity(),
            [0, 1],
            <SE3 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        edge_contract::EdgeFixture::new(
            edge,
            vec![
                Box::new(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true)) as BoxedVertex,
                Box::new(LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true)) as BoxedVertex,
            ],
            edge_contract::EdgeTolerances::default(),
            Box::new(|e| e.set_meas(ManifoldW::<SE3>::identity())),
            Box::new(|e| e.try_set_info(<SE3 as LieTrait>::JacobianT::identity())),
            Box::new(|e, ids| {
                let arr: [usize; 2] = ids.try_into().unwrap();
                e.set_vertices(arr);
            }),
            Box::new(|e, k| e.set_kernel(k)),
        )
    }};
}

#[test]
fn se3_between_identity_parity() {
    edge_contract::check_edge_parity::<BetweenSE3EdgeAnalytic, BetweenSE3EdgeAutodiff>(
        || se3_identity_fixture!(BetweenSE3EdgeAnalytic),
        || se3_identity_fixture!(BetweenSE3EdgeAutodiff),
    );
}

/// Proof of external extensibility: a completely new Lie group `R1<S>` with
/// no changes to any hardcoded rlie list. Implementing `LieTrait` (with its
/// `Of<S>` GAT and scalar-mapping methods) automatically supplies
/// `VertexDataFamily`, `VertexSpec`, `VertexTuple`, the blanket `EdgeEvaluateTrait`
/// and the `Autodiff` `ComputeJacobianTrait`.
mod external_lie_type {
    use nalgebra::SVector;
    use rlie::edges::edge::{TypedEdge, VertexSpec, VertexTuple, dual_jacobian};
    use rlie::lie_types::composition::CompositionAdditive;
    use rlie::lie_types::lie::{
        ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieScalar, LieTrait,
        ManifoldW, PointW, TangentW,
    };
    use rlie::lie_types::matrix::SqMatrixTrait;
    use rlie::lie_types::scalar::{RealLift, RealPart};
    use rlie::na::types::{OMatrixf, OVectorf};
    use rlie::vertices::vertex::{LieVertex, VertexTrait};

    #[derive(Clone, Copy, Debug, Default)]
    pub struct R1<S: LieScalar + RealLift + RealPart + 'static = f64>(
        core::marker::PhantomData<fn() -> S>,
    );

    impl<S: LieScalar + RealLift + RealPart + 'static> LieTrait for R1<S> {
        type Scalar = S;
        type Of<S2: LieScalar + RealLift + RealPart + 'static> = R1<S2>;
        type ActJacobianManifoldT = OMatrixf<S, 1, 1>;
        type ActJacobianPointT = OMatrixf<S, 1, 1>;
        type AlgebraT = OMatrixf<S, 1, 1>;
        type JacobianT = OMatrixf<S, 1, 1>;
        type ManifoldT = OMatrixf<S, 1, 1>;
        type PointT = OVectorf<S, 1>;
        type TangentT = OMatrixf<S, 1, 1>;
        type CompositionT = CompositionAdditive;

        type ODim = nalgebra::Const<1>;
        type UDim = nalgebra::Const<1>;
        type PtDim = nalgebra::Const<1>;
        type PtODim = nalgebra::Const<1>;

        const SHAPE_CONTRACT: () = rlie::lie_types::lie::assert_lie_shapes_all::<Self>();

        fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
            AlgebraW::new(*a.as_inner())
        }
        fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
            ManifoldW::new(*a.as_inner())
        }
        fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
            TangentW::new(*a.as_inner())
        }
        fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
            AlgebraW::new(*a.as_inner())
        }
        fn left_jacobian(_: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::identity()
        }
        fn left_jacobian_inv(_: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::identity()
        }
        fn right_jacobian_inv(_: &TangentW<Self>) -> JacobianW<Self> {
            JacobianW::identity()
        }
        fn adjoint(_: &ManifoldW<Self>) -> JacobianW<Self> {
            JacobianW::identity()
        }
        fn point_jacobian_wrt_manifold(
            _: &ManifoldW<Self>,
            _: &PointW<Self>,
        ) -> ActJacobianManifoldW<Self> {
            // The additive group's derivative w.r.t. the point is identity.
            ActJacobianManifoldW::new(OMatrixf::<S, 1, 1>::identity())
        }
        fn point_jacobian_wrt_point(_: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
            ActJacobianPointW::new(OMatrixf::identity())
        }

        fn manifold_inverse(m: &ManifoldW<Self>) -> ManifoldW<Self> {
            ManifoldW::new(-*m.as_inner())
        }
    }

    // Force evaluation of the shape contract (associated const bodies are lazy in Rust).
    const _: () = <R1<f64> as LieTrait>::SHAPE_CONTRACT;

    // Comes for free from the blanket impls in rlie:
    const fn assert_data<T: rlie::lie_types::lie::VertexDataFamily>() {}
    const fn assert_spec<T: VertexSpec>() {}
    // `VertexTuple` is blanket-implemented for 1..=4 tuples of any VertexSpec:
    const fn assert_tuple<T: VertexTuple>() {}

    struct NonlinearR1Edge;
    impl TypedEdge<(LieVertex<R1>,)> for NonlinearR1Edge {
        #[allow(refining_impl_trait)]
        fn residual<S: LieScalar + RealLift + RealPart + 'static>(
            &self,
            (x,): &(ManifoldW<R1<S>>,),
            _refs: &<(LieVertex<R1>,) as VertexTuple>::RefTuple<'_>,
        ) -> SVector<S, 1> {
            let v = x.as_inner()[(0, 0)];
            SVector::<S, 1>::new(v * v * v)
        }
    }

    #[test]
    fn external_lie_type_gets_autodiff_for_free() {
        assert_data::<ManifoldW<R1>>();
        assert_spec::<LieVertex<R1>>();
        assert_tuple::<(LieVertex<R1>,)>();
        let v = LieVertex::<R1>::new(ManifoldW::<R1>::new(OMatrixf::<f64, 1, 1>::new(2.0)), true);
        let vs: [&dyn VertexTrait; 1] = [&v];
        let refs = <(LieVertex<R1>,) as VertexTuple>::try_downcast(&vs).unwrap();
        let mut blocks = (nalgebra::SMatrix::<f64, 1, 1>::zeros(),);
        let mut residual = nalgebra::DVector::<f64>::zeros(0);
        dual_jacobian::<NonlinearR1Edge, (LieVertex<R1>,), _, 1>(
            &NonlinearR1Edge,
            &refs,
            &mut blocks,
            &mut residual,
        );
        assert!((blocks.0[(0, 0)] - 12.0).abs() < 1e-12); // d/dx x^3 at x=2
        assert!((residual[0] - 8.0).abs() < 1e-12); // x^3 at x=2
    }

    #[test]
    fn so3_small_angle_exp_log_roundtrip() {
        use rlie::lie_types::groups::so3::SO3;
        for theta in [
            0.0,
            1e-12,
            1e-8,
            1e-6,
            1e-3,
            1.0,
            std::f64::consts::PI - 1e-5,
        ] {
            let t = TangentW::<SO3>::na_new([theta, 0.0, 0.0]);
            let g = t.eexp();
            let back = g.llog();
            let err = (t.as_inner() - back.as_inner()).norm();
            assert!(err < 1e-6, "theta={theta} err={err}");
        }
    }

    #[test]
    fn se3_small_angle_exp_log_roundtrip() {
        for theta in [0.0, 1e-12, 1e-8, 1e-6, 1e-3] {
            let t = rlie::lie_types::lie::TangentW::<rlie::lie_types::groups::se3::SE3>::na_new([
                0.1, -0.2, 0.3, theta, 0.0, 0.0,
            ]);
            let g = t.eexp();
            let back = g.llog();
            let err = (t.as_inner() - back.as_inner()).norm();
            assert!(err < 1e-8, "theta={theta} err={err}");
        }
    }
}

#[test]
fn lie_roundtrip_boundaries() {
    use nalgebra as na;
    use rlie::lie_types::groups::se2::SE2;
    use rlie::lie_types::groups::se3::SE3;
    use rlie::lie_types::groups::so3::SO3;
    use rlie::lie_types::lie::TangentW;

    fn check_so3(axis: [f64; 3], angle: f64) {
        let n = axis[2]
            .mul_add(axis[2], axis[0].mul_add(axis[0], axis[1] * axis[1]))
            .sqrt();
        let v = [
            axis[0] / n * angle,
            axis[1] / n * angle,
            axis[2] / n * angle,
        ];
        let t = TangentW::<SO3>::na_new(v);
        let m = t.eexp();
        let back = m.llog().to_opt_dvector();
        let err = (&back - na::DVector::from_column_slice(&v)).norm();
        let near_pi = (std::f64::consts::PI - angle.abs()).abs() < 1e-5;
        let tol = if angle.abs() < 1e-6 {
            1e-9
        } else if near_pi {
            2e-5
        } else {
            1e-8
        };
        assert!(
            err < tol,
            "SO3 angle={angle} err={err} back={back:?} tol={tol}"
        );
        let m2 = m.llog().eexp();
        let errm = (m.inverse() * m2).llog().to_opt_dvector().norm();
        let mtol = if near_pi { 2e-6 } else { 1e-8 };
        assert!(
            errm < mtol,
            "SO3 manifold roundtrip angle={angle} err={errm}"
        );
    }
    for angle in [0.0, 1e-12, 1e-8, 1e-2, 1.0, std::f64::consts::PI - 1e-6] {
        check_so3([1.0, 2.0, 3.0], angle);
        check_so3([0.0, 0.0, 1.0], angle);
    }
    // near-pi boundary (log/exp roundtrip is numerically sensitive here)
    check_so3([0.0, 0.0, 1.0], std::f64::consts::PI - 1e-8);

    fn check_se2(v: [f64; 3]) {
        let t = TangentW::<SE2>::na_new(v);
        let m = t.eexp();
        let back = m.llog().to_opt_dvector();
        let err = (&back - na::DVector::from_column_slice(&v)).norm();
        let tol = if v[2].abs() < 1e-6 { 1e-9 } else { 1e-8 };
        assert!(err < tol, "SE2 v={v:?} err={err} back={back:?}");
    }
    for th in [0.0, 1e-12, 1e-8, 1e-2, std::f64::consts::PI - 1e-6] {
        check_se2([0.1, -0.2, th]);
        check_se2([0.0, 0.0, th]);
    }

    fn check_se3(v: [f64; 6]) {
        let t = TangentW::<SE3>::na_new(v);
        let m = t.eexp();
        let back = m.llog().to_opt_dvector();
        let err = (&back - na::DVector::from_column_slice(&v)).norm();
        let ang = v[5].mul_add(v[5], v[3].mul_add(v[3], v[4] * v[4])).sqrt();
        let near_pi = (std::f64::consts::PI - ang).abs() < 1e-5;
        let tol = if ang < 1e-6 {
            1e-8
        } else if near_pi {
            2e-5
        } else {
            1e-7
        };
        assert!(err < tol, "SE3 v={v:?} err={err} back={back:?} tol={tol}");
        let m2 = m.llog().eexp();
        let errm = (m.inverse() * m2).llog().to_opt_dvector().norm();
        let mtol = if near_pi { 2e-6 } else { 1e-7 };
        assert!(errm < mtol, "SE3 manifold roundtrip ang={ang} err={errm}");
    }
    for ang in [0.0, 1e-12, 1e-8, 1e-2, std::f64::consts::PI - 1e-6] {
        check_se3([0.1, -0.2, 0.3, 0.0, 0.0, ang]);
        check_se3([1.0, 0.0, -1.0, ang * 0.3, ang * 0.2, ang * 0.1]);
    }
}
