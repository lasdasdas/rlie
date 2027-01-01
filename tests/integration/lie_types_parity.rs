//! Parametric comparisons between analytic and dual-linearized edge
//! implementations. Each invocation supplies the two edge types and the data
//! (measurement, information, vertices) and checks residual + every Jacobian
//! block against each other at identical vertex states.
#![allow(clippy::items_after_statements)] // Test keeps helper closures/fns near scenarios.

use nalgebra as na;
use rlie::io::G2oParse;

use rlie::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::lie::ManifoldW;
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::vertices::vertex::LieVertex;

/// Generate a test comparing an analytic edge against its dual-autodiff twin.
macro_rules! compare_edge_impls {
    (
        $name:ident,
        analytic = $analytic:ty,
        dual = $dual:ty,
        info = $info:expr,
        measurement = $z:expr,
        vertices = [$($v:expr),+ $(,)?],
        tol = $tol:expr,
    ) => {
        #[test]
        fn $name() {
            // One set of concrete vertices, shared by both edges.
            let verts: Vec<rlie::vertices::vertex::BoxedVertex> =
                vec![$(Box::new($v) as rlie::vertices::vertex::BoxedVertex),+];
            let vrefs: Vec<&dyn rlie::vertices::vertex::VertexTrait> = verts.iter().map(|v| v.as_ref() as &dyn rlie::vertices::vertex::VertexTrait).collect();

            let mut analytic = <$analytic>::try_new_raw($z, core::array::from_fn(|i| i), $info).unwrap();
            let mut dual = <$dual>::try_new_raw($z, core::array::from_fn(|i| i), $info).unwrap();
            <$analytic as ComputeJacobianTrait>::compute_jacobians(&mut analytic, &vrefs);
            <$dual as ComputeJacobianTrait>::compute_jacobians(&mut dual, &vrefs);

            let ra = <$analytic as EdgeEvaluateTrait>::get_residual(&analytic, &vrefs);
            let rb = <$dual as EdgeEvaluateTrait>::get_residual(&dual, &vrefs);
            assert!(
                (&ra - &rb).abs().max() < $tol,
                "residual mismatch: analytic {ra} vs dual {rb}"
            );

            for idx in 0..vrefs.len() {
                let ja = <$analytic as EdgeTraitBase>::get_jacobian(&analytic, idx);
                let jb = <$dual as EdgeTraitBase>::get_jacobian(&dual, idx);
                assert_eq!(ja.shape(), jb.shape(), "block {idx} shape mismatch");
                assert!(
                    (&ja - &jb).abs().max() < $tol,
                    "block {idx} mismatch: analytic\n{ja}\nvs dual\n{jb}"
                );
            }
        }
    };
}

fn se3(v: [f64; 6]) -> ManifoldW<SE3> {
    rlie::lie_types::lie::TangentW::<rlie::lie_types::groups::se3::SE3>::na_new(v).eexp()
}

compare_edge_impls!(
    se3_between_nontrivial,
    analytic = rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAnalytic,
    dual = rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAutodiff,
    info = na::SMatrix::<f64, 6, 6>::identity(),
    measurement = se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
    vertices = [
        LieVertex::<SE3>::new(se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]), true),
        LieVertex::<SE3>::new(se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]), true),
    ],
    tol = 1e-6,
);

compare_edge_impls!(
    se3_between_identity,
    analytic = rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAnalytic,
    dual = rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAutodiff,
    info = na::SMatrix::<f64, 6, 6>::identity(),
    measurement = ManifoldW::<SE3>::identity(),
    vertices = [
        LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true),
        LieVertex::<SE3>::new(ManifoldW::<SE3>::identity(), true),
    ],
    tol = 1e-6,
);

const fn se3_pt(v: [f64; 3]) -> rlie::lie_types::lie::PointW<SE3> {
    rlie::lie_types::lie::PointW::new(rlie::na::types::OVectorf::<f64, 3>::new(v[0], v[1], v[2]))
}

compare_edge_impls!(
    point_lie_heterogeneous,
    analytic = rlie::edges::impls::pt_lie::PointLieSE3EdgeAnalytic,
    dual = rlie::edges::impls::pt_lie::PointLieSE3EdgeAutodiff,
    info = rlie::lie_types::lie::ActJacobianPointW::<SE3>::identity(),
    measurement = se3_pt([0.2, 0.1, -0.3]),
    vertices = [
        LieVertex::<SE3>::new(se3([0.3, -0.2, 0.5, 0.1, -0.05, 0.07]), true),
        rlie::vertices::vertex::PointLieVertex::<SE3>::new(se3_pt([2.0, -1.5, 4.0]), true),
    ],
    tol = 1e-6,
);

compare_edge_impls!(
    point_cam_storage_heterogeneous,
    analytic = rlie::edges::impls::cam_edge::PointCam3dEdgeAnalytic,
    dual = rlie::edges::impls::cam_edge::PointCam3dEdgeAutodiff,
    info = na::Matrix2::identity(),
    measurement =
        rlie::lie_types::lie::PointW::<rlie::lie_types::groups::se2::SE2>::try_from_iterator(&[
            220.0, 190.0
        ])
        .unwrap(),
    vertices = [
        rlie::vertices::vertex::PointLieVertex::<SE3>::new(se3_pt([1.0, 2.0, 6.0]), true),
        rlie::vertices::vertex::CamVertex::new_with_storage(
            se3([0.2, -0.1, 0.3, 0.05, -0.02, 0.03]),
            true,
            rlie::vertices::vertex::CameraIntrinsics {
                fx: 500.0,
                fy: 520.0,
                cx: 320.0,
                cy: 240.0,
                baseline: 0.1,
            },
        ),
    ],
    tol = 1e-5,
);

compare_edge_impls!(
    se3_unary,
    analytic = rlie::edges::impls::unary_lie::UnarySE3EdgeAnalytic,
    dual = rlie::edges::impls::unary_lie::UnarySE3EdgeAutodiff,
    info = na::SMatrix::<f64, 6, 6>::identity(),
    measurement = se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
    vertices = [LieVertex::<SE3>::new(
        se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]),
        true
    )],
    tol = 1e-6,
);

fn se2(v: [f64; 3]) -> rlie::lie_types::lie::ManifoldW<rlie::lie_types::groups::se2::SE2> {
    rlie::lie_types::lie::TangentW::<rlie::lie_types::groups::se2::SE2>::na_new(v).eexp()
}

const fn se2_pt(v: [f64; 2]) -> rlie::lie_types::lie::PointW<rlie::lie_types::groups::se2::SE2> {
    rlie::lie_types::lie::PointW::new(rlie::na::types::OVectorf::<f64, 2>::new(v[0], v[1]))
}

compare_edge_impls!(
    se2_unary,
    analytic = rlie::edges::impls::unary_lie::UnarySE2EdgeAnalytic,
    dual = rlie::edges::impls::unary_lie::UnarySE2EdgeAutodiff,
    info = na::SMatrix::<f64, 3, 3>::identity(),
    measurement = se2([0.1, -0.2, 0.03]),
    vertices = [LieVertex::<rlie::lie_types::groups::se2::SE2>::new(
        se2([0.5, 0.1, -0.02]),
        true
    )],
    tol = 1e-6,
);

compare_edge_impls!(
    se2_between,
    analytic = rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic,
    dual = rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAutodiff,
    info = na::SMatrix::<f64, 3, 3>::identity(),
    measurement = se2([0.1, -0.2, 0.03]),
    vertices = [
        LieVertex::<rlie::lie_types::groups::se2::SE2>::new(se2([0.5, 0.1, -0.02]), true),
        LieVertex::<rlie::lie_types::groups::se2::SE2>::new(se2([0.2, -0.1, 0.04]), true),
    ],
    tol = 1e-6,
);

compare_edge_impls!(
    se2_point_lie,
    analytic = rlie::edges::impls::pt_lie::PointLieSE2EdgeAnalytic,
    dual = rlie::edges::impls::pt_lie::PointLieSE2EdgeAutodiff,
    info = rlie::lie_types::lie::ActJacobianPointW::<rlie::lie_types::groups::se2::SE2>::identity(),
    measurement = se2_pt([0.2, -0.1]),
    vertices = [
        LieVertex::<rlie::lie_types::groups::se2::SE2>::new(se2([0.3, -0.2, 0.05]), true),
        rlie::vertices::vertex::PointLieVertex::<rlie::lie_types::groups::se2::SE2>::new(
            se2_pt([2.0, -1.5]),
            true
        ),
    ],
    tol = 1e-6,
);

const fn cam_vertex(pose: ManifoldW<SE3>) -> rlie::vertices::vertex::CamVertex {
    rlie::vertices::vertex::CamVertex::new_with_storage(
        pose,
        true,
        rlie::vertices::vertex::CameraIntrinsics {
            fx: 500.0,
            fy: 520.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.1,
        },
    )
}

compare_edge_impls!(
    cam_relative_se3,
    analytic = rlie::edges::impls::cam_relative_edge::CamRelativeSE3EdgeAnalytic,
    dual = rlie::edges::impls::cam_relative_edge::CamRelativeSE3EdgeAutodiff,
    info = na::SMatrix::<f64, 6, 6>::identity(),
    measurement = se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
    vertices = [
        cam_vertex(se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05])),
        cam_vertex(se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02])),
    ],
    tol = 1e-6,
);

compare_edge_impls!(
    cam_relative_scale_free_se3,
    analytic =
        rlie::edges::impls::cam_relative_scale_free_edge::CamRelativeScaleFreeSE3EdgeAnalytic,
    dual = rlie::edges::impls::cam_relative_scale_free_edge::CamRelativeScaleFreeSE3EdgeAutodiff,
    info = na::SMatrix::<f64, 6, 6>::identity(),
    measurement = se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
    vertices = [
        cam_vertex(se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05])),
        cam_vertex(se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02])),
    ],
    tol = 1e-5,
);

compare_edge_impls!(
    point_cam_calib_3d,
    analytic = rlie::edges::impls::cam_edge::PointCamCalib3dEdgeAnalytic,
    dual = rlie::edges::impls::cam_edge::PointCamCalib3dEdgeAutodiff,
    info = na::Matrix2::new(2.0, 0.1, 0.1, 1.5),
    measurement =
        rlie::lie_types::lie::PointW::<rlie::lie_types::groups::se2::SE2>::try_from_iterator(&[
            310.0, 245.0
        ])
        .unwrap(),
    vertices = [
        rlie::vertices::vertex::PointLieVertex::<SE3>::new(se3_pt([0.4, -0.2, 3.0]), true),
        rlie::vertices::vertex::SE3Vertex::new(se3([0.1, -0.05, 0.2, 0.02, -0.01, 0.03]), true),
        rlie::vertices::vertex::CamCalibVertex::from_intrinsics(
            rlie::vertices::vertex::CameraIntrinsics {
                fx: 100.0,
                fy: 100.0,
                cx: 320.0,
                cy: 240.0,
                baseline: 0.1,
            },
            true
        ),
    ],
    tol = 1e-5,
);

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
