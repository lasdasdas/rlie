#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::items_after_statements
)]

#[path = "../support/assertions.rs"]
mod assertions;
#[path = "../support/edge_contract.rs"]
mod edge_contract;
#[path = "../support/fd.rs"]
mod fd;

use nalgebra as na;
use rlie::edges::impls::binary_lie_between::{
    BetweenSE2EdgeAnalytic, BetweenSE2EdgeAutodiff, BetweenSE3EdgeAnalytic, BetweenSE3EdgeAutodiff,
};
use rlie::edges::impls::cam_edge::{
    PointCam3dEdgeAnalytic, PointCam3dEdgeAutodiff, PointCamCalib3dEdgeAnalytic,
    PointCamCalib3dEdgeAutodiff,
};
use rlie::edges::impls::cam_relative_edge::{
    CamRelativeSE3EdgeAnalytic, CamRelativeSE3EdgeAutodiff,
};
use rlie::edges::impls::cam_relative_scale_free_edge::{
    CamRelativeScaleFreeSE3EdgeAnalytic, CamRelativeScaleFreeSE3EdgeAutodiff,
};
use rlie::edges::impls::pt_lie::{
    PointLieEdgeAnalytic, PointLieEdgeAutodiff, PointLieSE2EdgeAnalytic, PointLieSE2EdgeAutodiff,
    PointLieSE3EdgeAnalytic, PointLieSE3EdgeAutodiff,
};
use rlie::edges::impls::unary_lie::{
    UnarySE2EdgeAnalytic, UnarySE2EdgeAutodiff, UnarySE3EdgeAnalytic, UnarySE3EdgeAutodiff,
};
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::{ActJacobianPointW, ManifoldW, PointW, TangentW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::vertices::vertex::{
    BoxedVertex, CamCalibVertex, CamVertex, CameraIntrinsics, LieVertex, PointLieVertex, SE3Vertex,
};

fn se2(v: [f64; 3]) -> ManifoldW<SE2> {
    TangentW::<SE2>::na_new(v).eexp()
}
fn se3(v: [f64; 6]) -> ManifoldW<SE3> {
    TangentW::<SE3>::na_new(v).eexp()
}
fn so3(v: [f64; 3]) -> ManifoldW<SO3> {
    TangentW::<SO3>::na_new(v).eexp()
}
fn se2_pt(v: [f64; 2]) -> PointW<SE2> {
    PointW::new(na::Vector2::new(v[0], v[1]))
}
fn se3_pt(v: [f64; 3]) -> PointW<SE3> {
    PointW::new(na::Vector3::new(v[0], v[1], v[2]))
}
fn so3_pt(v: [f64; 3]) -> PointW<SO3> {
    PointW::new(na::Vector4::new(v[0], v[1], v[2], 1.0))
}

fn cam_vertex(pose: ManifoldW<SE3>) -> CamVertex {
    CamVertex::new_with_storage(
        pose,
        true,
        CameraIntrinsics {
            fx: 500.0,
            fy: 520.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.1,
        },
    )
}

fn strict_parity_tol() -> edge_contract::EdgeTolerances {
    edge_contract::EdgeTolerances {
        jacobian_dual: 1e-8,
        ..edge_contract::EdgeTolerances::default()
    }
}

fn loose_tol() -> edge_contract::EdgeTolerances {
    edge_contract::EdgeTolerances {
        residual: 1e-9,
        jacobian_fd: 2e-4,
        jacobian_dual: 1e-8,
        hessian: 1e-7,
        linear_term: 1e-7,
        cost: 1e-9,
    }
}

macro_rules! set_ids_1 {
    ($edge:expr, $ids:expr) => {{
        let arr: [usize; 1] = $ids.try_into().unwrap();
        $edge.set_vertices(arr);
    }};
}
macro_rules! set_ids_2 {
    ($edge:expr, $ids:expr) => {{
        let arr: [usize; 2] = $ids.try_into().unwrap();
        $edge.set_vertices(arr);
    }};
}
macro_rules! set_ids_3 {
    ($edge:expr, $ids:expr) => {{
        let arr: [usize; 3] = $ids.try_into().unwrap();
        $edge.set_vertices(arr);
    }};
}

fn between_se2_analytic() -> edge_contract::EdgeFixture<BetweenSE2EdgeAnalytic> {
    let edge = BetweenSE2EdgeAnalytic::try_new_raw(
        se2([0.1, -0.2, 0.03]),
        [0, 1],
        na::SMatrix::<f64, 3, 3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE2>::new(se2([0.5, 0.1, -0.02]), true)) as BoxedVertex,
            Box::new(LieVertex::<SE2>::new(se2([0.2, -0.1, 0.04]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2([0.2, 0.0, -0.01]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 3, 3>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn between_se2_autodiff() -> edge_contract::EdgeFixture<BetweenSE2EdgeAutodiff> {
    let edge = BetweenSE2EdgeAutodiff::try_new_raw(
        se2([0.1, -0.2, 0.03]),
        [0, 1],
        na::SMatrix::<f64, 3, 3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE2>::new(se2([0.5, 0.1, -0.02]), true)) as BoxedVertex,
            Box::new(LieVertex::<SE2>::new(se2([0.2, -0.1, 0.04]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2([0.2, 0.0, -0.01]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 3, 3>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn between_se3_analytic() -> edge_contract::EdgeFixture<BetweenSE3EdgeAnalytic> {
    let edge = BetweenSE3EdgeAnalytic::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE3>::new(
                se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]),
                true,
            )) as BoxedVertex,
            Box::new(LieVertex::<SE3>::new(
                se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]),
                true,
            )) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn between_se3_autodiff() -> edge_contract::EdgeFixture<BetweenSE3EdgeAutodiff> {
    let edge = BetweenSE3EdgeAutodiff::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE3>::new(
                se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]),
                true,
            )) as BoxedVertex,
            Box::new(LieVertex::<SE3>::new(
                se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]),
                true,
            )) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn unary_se2_analytic() -> edge_contract::EdgeFixture<UnarySE2EdgeAnalytic> {
    let edge = UnarySE2EdgeAnalytic::try_new_raw(
        se2([0.1, -0.2, 0.03]),
        [0],
        na::SMatrix::<f64, 3, 3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![Box::new(LieVertex::<SE2>::new(se2([0.5, 0.1, -0.02]), true)) as BoxedVertex],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2([0.2, 0.0, -0.01]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 3, 3>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_1!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn unary_se2_autodiff() -> edge_contract::EdgeFixture<UnarySE2EdgeAutodiff> {
    let edge = UnarySE2EdgeAutodiff::try_new_raw(
        se2([0.1, -0.2, 0.03]),
        [0],
        na::SMatrix::<f64, 3, 3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![Box::new(LieVertex::<SE2>::new(se2([0.5, 0.1, -0.02]), true)) as BoxedVertex],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2([0.2, 0.0, -0.01]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 3, 3>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_1!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn unary_se3_analytic() -> edge_contract::EdgeFixture<UnarySE3EdgeAnalytic> {
    let edge = UnarySE3EdgeAnalytic::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![Box::new(LieVertex::<SE3>::new(
            se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]),
            true,
        )) as BoxedVertex],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_1!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn unary_se3_autodiff() -> edge_contract::EdgeFixture<UnarySE3EdgeAutodiff> {
    let edge = UnarySE3EdgeAutodiff::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![Box::new(LieVertex::<SE3>::new(
            se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]),
            true,
        )) as BoxedVertex],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_1!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn point_lie_se2_analytic() -> edge_contract::EdgeFixture<PointLieSE2EdgeAnalytic> {
    let edge = PointLieSE2EdgeAnalytic::try_new_raw(
        se2_pt([0.2, -0.1]),
        [0, 1],
        ActJacobianPointW::<SE2>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE2>::new(se2([0.3, -0.2, 0.05]), true)) as BoxedVertex,
            Box::new(PointLieVertex::<SE2>::new(se2_pt([2.0, -1.5]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2_pt([0.1, 0.2]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SE2>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn point_lie_se2_autodiff() -> edge_contract::EdgeFixture<PointLieSE2EdgeAutodiff> {
    let edge = PointLieSE2EdgeAutodiff::try_new_raw(
        se2_pt([0.2, -0.1]),
        [0, 1],
        ActJacobianPointW::<SE2>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE2>::new(se2([0.3, -0.2, 0.05]), true)) as BoxedVertex,
            Box::new(PointLieVertex::<SE2>::new(se2_pt([2.0, -1.5]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se2_pt([0.1, 0.2]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SE2>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn point_lie_se3_analytic() -> edge_contract::EdgeFixture<PointLieSE3EdgeAnalytic> {
    let edge = PointLieSE3EdgeAnalytic::try_new_raw(
        se3_pt([0.2, 0.1, -0.3]),
        [0, 1],
        ActJacobianPointW::<SE3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE3>::new(
                se3([0.3, -0.2, 0.5, 0.1, -0.05, 0.07]),
                true,
            )) as BoxedVertex,
            Box::new(PointLieVertex::<SE3>::new(se3_pt([2.0, -1.5, 4.0]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3_pt([0.1, 0.0, 0.1]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SE3>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn point_lie_se3_autodiff() -> edge_contract::EdgeFixture<PointLieSE3EdgeAutodiff> {
    let edge = PointLieSE3EdgeAutodiff::try_new_raw(
        se3_pt([0.2, 0.1, -0.3]),
        [0, 1],
        ActJacobianPointW::<SE3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SE3>::new(
                se3([0.3, -0.2, 0.5, 0.1, -0.05, 0.07]),
                true,
            )) as BoxedVertex,
            Box::new(PointLieVertex::<SE3>::new(se3_pt([2.0, -1.5, 4.0]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3_pt([0.1, 0.0, 0.1]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SE3>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

type PointLieSO3EdgeAnalytic = PointLieEdgeAnalytic<SO3>;
type PointLieSO3EdgeAutodiff = PointLieEdgeAutodiff<SO3>;

fn point_lie_so3_analytic() -> edge_contract::EdgeFixture<PointLieSO3EdgeAnalytic> {
    let edge = PointLieSO3EdgeAnalytic::try_new_raw(
        so3_pt([0.2, 0.1, -0.3]),
        [0, 1],
        ActJacobianPointW::<SO3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SO3>::new(so3([0.2, -0.1, 0.15]), true)) as BoxedVertex,
            Box::new(PointLieVertex::<SO3>::new(so3_pt([1.0, -0.5, 2.0]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(so3_pt([0.1, 0.0, 0.1]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SO3>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn point_lie_so3_autodiff() -> edge_contract::EdgeFixture<PointLieSO3EdgeAutodiff> {
    let edge = PointLieSO3EdgeAutodiff::try_new_raw(
        so3_pt([0.2, 0.1, -0.3]),
        [0, 1],
        ActJacobianPointW::<SO3>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(LieVertex::<SO3>::new(so3([0.2, -0.1, 0.15]), true)) as BoxedVertex,
            Box::new(PointLieVertex::<SO3>::new(so3_pt([1.0, -0.5, 2.0]), true)) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(so3_pt([0.1, 0.0, 0.1]))),
        Box::new(|e| e.try_set_info(ActJacobianPointW::<SO3>::identity())),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn cam_relative_se3_analytic() -> edge_contract::EdgeFixture<CamRelativeSE3EdgeAnalytic> {
    let edge = CamRelativeSE3EdgeAnalytic::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(cam_vertex(se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]))) as BoxedVertex,
            Box::new(cam_vertex(se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]))) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn cam_relative_se3_autodiff() -> edge_contract::EdgeFixture<CamRelativeSE3EdgeAutodiff> {
    let edge = CamRelativeSE3EdgeAutodiff::try_new_raw(
        se3([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]),
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(cam_vertex(se3([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]))) as BoxedVertex,
            Box::new(cam_vertex(se3([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]))) as BoxedVertex,
        ],
        strict_parity_tol(),
        Box::new(|e| e.set_meas(se3([0.0, 0.1, -0.1, 0.01, 0.0, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn cam_relative_scale_free_analytic()
-> edge_contract::EdgeFixture<CamRelativeScaleFreeSE3EdgeAnalytic> {
    let xi = se3([0.3, -0.2, 0.1, 0.02, -0.01, 0.03]);
    let xj = se3([1.1, 0.4, -0.3, 0.05, 0.02, -0.04]);
    let xi_inv = xi.as_inner().try_inverse().unwrap();
    let truth = xj * ManifoldW::<SE3>::na_new(xi_inv);
    let z = truth * se3([0.2, -0.1, 0.05, 0.01, 0.02, -0.01]);
    let edge = CamRelativeScaleFreeSE3EdgeAnalytic::try_new_raw(
        z,
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(cam_vertex(xi)) as BoxedVertex,
            Box::new(cam_vertex(xj)) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se3([0.1, 0.0, 0.0, 0.0, 0.01, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn cam_relative_scale_free_autodiff()
-> edge_contract::EdgeFixture<CamRelativeScaleFreeSE3EdgeAutodiff> {
    let xi = se3([0.3, -0.2, 0.1, 0.02, -0.01, 0.03]);
    let xj = se3([1.1, 0.4, -0.3, 0.05, 0.02, -0.04]);
    let xi_inv = xi.as_inner().try_inverse().unwrap();
    let truth = xj * ManifoldW::<SE3>::na_new(xi_inv);
    let z = truth * se3([0.2, -0.1, 0.05, 0.01, 0.02, -0.01]);
    let edge = CamRelativeScaleFreeSE3EdgeAutodiff::try_new_raw(
        z,
        [0, 1],
        na::SMatrix::<f64, 6, 6>::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(cam_vertex(xi)) as BoxedVertex,
            Box::new(cam_vertex(xj)) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se3([0.1, 0.0, 0.0, 0.0, 0.01, 0.0]))),
        Box::new(|e| e.try_set_info(na::SMatrix::<f64, 6, 6>::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn point_cam_3d_analytic() -> edge_contract::EdgeFixture<PointCam3dEdgeAnalytic> {
    let edge = PointCam3dEdgeAnalytic::try_new_raw(
        se2_pt([220.0, 190.0]),
        [0, 1],
        na::Matrix2::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(PointLieVertex::<SE3>::new(se3_pt([1.0, 2.0, 6.0]), true)) as BoxedVertex,
            Box::new(CamVertex::new_with_storage(
                se3([0.2, -0.1, 0.3, 0.05, -0.02, 0.03]),
                true,
                CameraIntrinsics {
                    fx: 500.0,
                    fy: 520.0,
                    cx: 320.0,
                    cy: 240.0,
                    baseline: 0.1,
                },
            )) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se2_pt([210.0, 200.0]))),
        Box::new(|e| e.try_set_info(na::Matrix2::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn point_cam_3d_autodiff() -> edge_contract::EdgeFixture<PointCam3dEdgeAutodiff> {
    let edge = PointCam3dEdgeAutodiff::try_new_raw(
        se2_pt([220.0, 190.0]),
        [0, 1],
        na::Matrix2::identity(),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(PointLieVertex::<SE3>::new(se3_pt([1.0, 2.0, 6.0]), true)) as BoxedVertex,
            Box::new(CamVertex::new_with_storage(
                se3([0.2, -0.1, 0.3, 0.05, -0.02, 0.03]),
                true,
                CameraIntrinsics {
                    fx: 500.0,
                    fy: 520.0,
                    cx: 320.0,
                    cy: 240.0,
                    baseline: 0.1,
                },
            )) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se2_pt([210.0, 200.0]))),
        Box::new(|e| e.try_set_info(na::Matrix2::identity() * 2.0)),
        Box::new(|e, ids| set_ids_2!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

fn point_cam_calib_analytic() -> edge_contract::EdgeFixture<PointCamCalib3dEdgeAnalytic> {
    let edge = PointCamCalib3dEdgeAnalytic::try_new_raw(
        se2_pt([310.0, 245.0]),
        [0, 1, 2],
        na::Matrix2::new(2.0, 0.1, 0.1, 1.5),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(PointLieVertex::<SE3>::new(se3_pt([0.4, -0.2, 3.0]), true)) as BoxedVertex,
            Box::new(SE3Vertex::new(
                se3([0.1, -0.05, 0.2, 0.02, -0.01, 0.03]),
                true,
            )) as BoxedVertex,
            Box::new(CamCalibVertex::from_intrinsics(
                CameraIntrinsics {
                    fx: 100.0,
                    fy: 100.0,
                    cx: 320.0,
                    cy: 240.0,
                    baseline: 0.1,
                },
                true,
            )) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se2_pt([300.0, 250.0]))),
        Box::new(|e| e.try_set_info(na::Matrix2::identity())),
        Box::new(|e, ids| set_ids_3!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}
fn point_cam_calib_autodiff() -> edge_contract::EdgeFixture<PointCamCalib3dEdgeAutodiff> {
    let edge = PointCamCalib3dEdgeAutodiff::try_new_raw(
        se2_pt([310.0, 245.0]),
        [0, 1, 2],
        na::Matrix2::new(2.0, 0.1, 0.1, 1.5),
    )
    .unwrap();
    edge_contract::EdgeFixture::new(
        edge,
        vec![
            Box::new(PointLieVertex::<SE3>::new(se3_pt([0.4, -0.2, 3.0]), true)) as BoxedVertex,
            Box::new(SE3Vertex::new(
                se3([0.1, -0.05, 0.2, 0.02, -0.01, 0.03]),
                true,
            )) as BoxedVertex,
            Box::new(CamCalibVertex::from_intrinsics(
                CameraIntrinsics {
                    fx: 100.0,
                    fy: 100.0,
                    cx: 320.0,
                    cy: 240.0,
                    baseline: 0.1,
                },
                true,
            )) as BoxedVertex,
        ],
        loose_tol(),
        Box::new(|e| e.set_meas(se2_pt([300.0, 250.0]))),
        Box::new(|e| e.try_set_info(na::Matrix2::identity())),
        Box::new(|e, ids| set_ids_3!(e, ids.to_vec())),
        Box::new(|e, k| e.set_kernel(k)),
    )
}

edge_contract_tests!(
    between_se2,
    analytic = BetweenSE2EdgeAnalytic,
    dual = BetweenSE2EdgeAutodiff,
    fixture = between_se2_analytic,
    dual_fixture = between_se2_autodiff
);

edge_contract_tests!(
    between_se3,
    analytic = BetweenSE3EdgeAnalytic,
    dual = BetweenSE3EdgeAutodiff,
    fixture = between_se3_analytic,
    dual_fixture = between_se3_autodiff
);

edge_contract_tests!(
    unary_se2,
    analytic = UnarySE2EdgeAnalytic,
    dual = UnarySE2EdgeAutodiff,
    fixture = unary_se2_analytic,
    dual_fixture = unary_se2_autodiff
);

edge_contract_tests!(
    unary_se3,
    analytic = UnarySE3EdgeAnalytic,
    dual = UnarySE3EdgeAutodiff,
    fixture = unary_se3_analytic,
    dual_fixture = unary_se3_autodiff
);

edge_contract_tests!(
    point_lie_se2,
    analytic = PointLieSE2EdgeAnalytic,
    dual = PointLieSE2EdgeAutodiff,
    fixture = point_lie_se2_analytic,
    dual_fixture = point_lie_se2_autodiff
);

edge_contract_tests!(
    point_lie_se3,
    analytic = PointLieSE3EdgeAnalytic,
    dual = PointLieSE3EdgeAutodiff,
    fixture = point_lie_se3_analytic,
    dual_fixture = point_lie_se3_autodiff
);

edge_contract_tests!(
    point_lie_so3,
    analytic = PointLieSO3EdgeAnalytic,
    dual = PointLieSO3EdgeAutodiff,
    fixture = point_lie_so3_analytic,
    dual_fixture = point_lie_so3_autodiff
);

edge_contract_tests!(
    cam_relative_se3,
    analytic = CamRelativeSE3EdgeAnalytic,
    dual = CamRelativeSE3EdgeAutodiff,
    fixture = cam_relative_se3_analytic,
    dual_fixture = cam_relative_se3_autodiff
);

edge_contract_tests!(
    cam_relative_scale_free_se3,
    analytic = CamRelativeScaleFreeSE3EdgeAnalytic,
    dual = CamRelativeScaleFreeSE3EdgeAutodiff,
    fixture = cam_relative_scale_free_analytic,
    dual_fixture = cam_relative_scale_free_autodiff
);

edge_contract_tests!(
    point_cam_3d,
    analytic = PointCam3dEdgeAnalytic,
    dual = PointCam3dEdgeAutodiff,
    fixture = point_cam_3d_analytic,
    dual_fixture = point_cam_3d_autodiff
);

edge_contract_tests!(
    point_cam_calib_3d,
    analytic = PointCamCalib3dEdgeAnalytic,
    dual = PointCamCalib3dEdgeAutodiff,
    fixture = point_cam_calib_analytic,
    dual_fixture = point_cam_calib_autodiff
);
