#![allow(clippy::items_after_statements)]

#[path = "../support/vertex_contract.rs"]
#[macro_use]
mod vertex_contract;

use nalgebra as na;
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::{LieTrait, ManifoldW, PointW, TangentW};
use rlie::lie_types::matrix::FromDMatrix;
use rlie::vertices::vertex::{
    CamCalibVertex, CamVertex, CameraIntrinsics, CameraIntrinsicsError, LieVertex, PointLieVertex,
    SE2PtVertex, SE2Vertex, SE3PtVertex, SE3Vertex, SO3PtVertex, SO3Vertex, VertexMeta,
    VertexTrait,
};

fn se2_pose(x: f64, y: f64, th: f64) -> ManifoldW<SE2> {
    TangentW::<SE2>::na_new([x, y, th]).eexp()
}
fn se3_pose(vals: [f64; 6]) -> ManifoldW<SE3> {
    TangentW::<SE3>::na_new(vals).eexp()
}
fn so3_pose(vals: [f64; 3]) -> ManifoldW<SO3> {
    TangentW::<SO3>::na_new(vals).eexp()
}

struct Se2Fixture;
impl vertex_contract::VertexFixture for Se2Fixture {
    type Vertex = SE2Vertex;
    fn make(optimizable: bool) -> Self::Vertex {
        LieVertex::<SE2>::new(se2_pose(0.1, -0.2, 0.3), optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.01, -0.02, 0.015])
    }
    fn expected_optim_size() -> usize {
        <SE2 as LieTrait>::OSIZE
    }
    fn io_roundtrip_line() -> Option<String> {
        Some("VERTEX_SE2 1 0.1 -0.2 0.3".to_string())
    }
}

struct Se3Fixture;
impl vertex_contract::VertexFixture for Se3Fixture {
    type Vertex = SE3Vertex;
    fn make(optimizable: bool) -> Self::Vertex {
        LieVertex::<SE3>::new(se3_pose([0.1, -0.2, 0.3, 0.01, -0.02, 0.03]), optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.01, -0.02, 0.03, 0.004, -0.005, 0.006])
    }
    fn expected_optim_size() -> usize {
        <SE3 as LieTrait>::OSIZE
    }
}

struct So3Fixture;
impl vertex_contract::VertexFixture for So3Fixture {
    type Vertex = SO3Vertex;
    fn make(optimizable: bool) -> Self::Vertex {
        LieVertex::<SO3>::new(so3_pose([0.1, -0.2, 0.3]), optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.01, -0.02, 0.03])
    }
    fn expected_optim_size() -> usize {
        <SO3 as LieTrait>::OSIZE
    }
}

struct Se2PtFixture;
impl vertex_contract::VertexFixture for Se2PtFixture {
    type Vertex = SE2PtVertex;
    fn make(optimizable: bool) -> Self::Vertex {
        let p = PointW::<SE2>::from_dv(na::DVector::from_vec(vec![1.0, 2.0]));
        PointLieVertex::<SE2>::new(p, optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.1, -0.2])
    }
    fn expected_optim_size() -> usize {
        <SE2 as LieTrait>::PTOSIZE
    }
    fn io_roundtrip_line() -> Option<String> {
        Some("VERTEX_XY 1 1.0 2.0".to_string())
    }
}

struct Se3PtFixture;
impl vertex_contract::VertexFixture for Se3PtFixture {
    type Vertex = SE3PtVertex;
    fn make(optimizable: bool) -> Self::Vertex {
        let p = PointW::<SE3>::from_dv(na::DVector::from_vec(vec![1.0, 2.0, 3.0]));
        PointLieVertex::<SE3>::new(p, optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.1, -0.2, 0.3])
    }
    fn expected_optim_size() -> usize {
        <SE3 as LieTrait>::PTOSIZE
    }
    fn io_roundtrip_line() -> Option<String> {
        Some("VERTEX_TRACKXYZ 1 1.0 2.0 3.0".to_string())
    }
}

struct So3PtFixture;
impl vertex_contract::VertexFixture for So3PtFixture {
    type Vertex = SO3PtVertex;
    fn make(optimizable: bool) -> Self::Vertex {
        let p = PointW::<SO3>::from_dv(na::DVector::from_vec(vec![1.0, 2.0, 3.0, 1.0]));
        PointLieVertex::<SO3>::new(p, optimizable)
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.1, -0.2, 0.3])
    }
    fn expected_optim_size() -> usize {
        <SO3 as LieTrait>::PTOSIZE
    }
}

struct CamFixture;
impl vertex_contract::VertexFixture for CamFixture {
    type Vertex = CamVertex;
    fn make(optimizable: bool) -> Self::Vertex {
        let intr = CameraIntrinsics {
            fx: 500.0,
            fy: 510.0,
            cx: 320.0,
            cy: 240.0,
            baseline: 0.1,
        };
        CamVertex::try_new_with_storage(se3_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), optimizable, intr)
            .unwrap()
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![0.01, -0.02, 0.03, 0.004, -0.005, 0.006])
    }
    fn expected_optim_size() -> usize {
        <SE3 as LieTrait>::OSIZE
    }
    fn io_roundtrip_line() -> Option<String> {
        Some("VERTEX_CAM 1 0 0 0 0 0 0 1 500 510 320 240 0.1".to_string())
    }
}

struct CamCalibFixture;
impl vertex_contract::VertexFixture for CamCalibFixture {
    type Vertex = CamCalibVertex;
    fn make(optimizable: bool) -> Self::Vertex {
        CamCalibVertex::from_intrinsics(
            CameraIntrinsics {
                fx: 500.0,
                fy: 510.0,
                cx: 320.0,
                cy: 240.0,
                baseline: 0.0,
            },
            optimizable,
        )
    }
    fn sample_delta() -> na::DVector<f64> {
        na::DVector::from_vec(vec![1.0, -2.0, 0.5, -0.5])
    }
    fn expected_optim_size() -> usize {
        4
    }
}

vertex_contract_tests!(se2_vertex, crate::Se2Fixture);
vertex_contract_tests!(se3_vertex, crate::Se3Fixture);
vertex_contract_tests!(so3_vertex, crate::So3Fixture);
vertex_contract_tests!(se2_pt_vertex, crate::Se2PtFixture);
vertex_contract_tests!(se3_pt_vertex, crate::Se3PtFixture);
vertex_contract_tests!(so3_pt_vertex, crate::So3PtFixture);
vertex_contract_tests!(cam_vertex, crate::CamFixture);
vertex_contract_tests!(cam_calib_vertex, crate::CamCalibFixture);

#[test]
fn se2_vertex_io_roundtrip() {
    vertex_contract::check_vertex_io_contract::<Se2Fixture>("se2_vertex");
}
#[test]
fn se2_pt_vertex_io_roundtrip() {
    vertex_contract::check_vertex_io_contract::<Se2PtFixture>("se2_pt_vertex");
}
#[test]
fn se3_pt_vertex_io_roundtrip() {
    vertex_contract::check_vertex_io_contract::<Se3PtFixture>("se3_pt_vertex");
}
#[test]
fn cam_vertex_io_roundtrip() {
    vertex_contract::check_vertex_io_contract::<CamFixture>("cam_vertex");
}

#[test]
fn camera_intrinsics_validation_and_storage() {
    let bad = CameraIntrinsics {
        fx: f64::NAN,
        fy: 1.0,
        cx: 0.0,
        cy: 0.0,
        baseline: 0.0,
    };
    assert!(matches!(
        bad.validate(),
        Err(CameraIntrinsicsError::NonFinite { field: "fx" })
    ));
    let zero = CameraIntrinsics {
        fx: 0.0,
        fy: 1.0,
        cx: 0.0,
        cy: 0.0,
        baseline: 0.0,
    };
    assert!(matches!(
        zero.validate(),
        Err(CameraIntrinsicsError::ZeroFocal { field: "fx" })
    ));
    let ok = CameraIntrinsics {
        fx: 100.0,
        fy: 110.0,
        cx: 1.0,
        cy: 2.0,
        baseline: 0.3,
    };
    ok.validate().unwrap();
    let v = CamVertex::try_new_with_storage(se3_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), true, ok)
        .unwrap();
    let borrowed: &CameraIntrinsics = &v.storage;
    borrowed.validate().unwrap();
    assert_eq!(borrowed.fx, 100.0);
    assert_eq!(borrowed.fy, 110.0);
    assert_eq!(borrowed.cx, 1.0);
    assert_eq!(borrowed.cy, 2.0);
    assert_eq!(borrowed.baseline, 0.3);
    let err = CamVertex::try_new_with_storage(se3_pose([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), true, bad);
    assert!(matches!(err, Err(CameraIntrinsicsError::NonFinite { .. })));
}

#[test]
fn cam_calib_mapping_and_storage() {
    let intr = CameraIntrinsics {
        fx: 500.0,
        fy: 510.0,
        cx: 320.0,
        cy: 240.0,
        baseline: 0.7,
    };
    let mut v = CamCalibVertex::from_intrinsics(intr, true);
    assert_eq!(v.as_intrinsics(), (500.0, 510.0, 320.0, 240.0));
    assert_eq!(v.get_optim_size(), 4);
    assert!(v.is_optimizable());
    let delta = na::DVector::from_vec(vec![1.0, -2.0, 3.0, -4.0]);
    v.delta_update(&delta);
    assert_eq!(v.as_intrinsics(), (501.0, 508.0, 323.0, 236.0));
}
