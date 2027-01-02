#![allow(clippy::float_cmp)]

#[path = "../support/io_contract.rs"]
mod io_contract;

use rlie::edges::impls::binary_lie_between::{BetweenSE2EdgeAnalytic, BetweenSE2EdgeAutodiff};
use rlie::edges::impls::cam_edge::PointCam3dEdgeAnalytic;
use rlie::io::{G2oParse, IO, ParseError};
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::lie::{ManifoldW, PointW};
use rlie::vertices::vertex::{CamVertex, SE2Vertex, SE3PtVertex, SE3Vertex, VertexMeta};

fn assert_err<T, F>(res: Result<T, ParseError>, pred: F, ctx: &str)
where
    F: Fn(&ParseError) -> bool,
{
    let err = io_contract::expect_parse_err(res);
    assert!(pred(&err), "{ctx}: unexpected error {err:?}");
}

#[test]
fn manifold_vertex_io_contract_se2() {
    let line = io_contract::vertex_se2_line(7, &["1.0", "2.0", "0.5"]);
    let (id, v) = <SE2Vertex as IO>::read(&line).unwrap();
    assert_eq!(id, 7);
    assert!(v.is_optimizable());

    // missing tag
    assert_err(
        <SE2Vertex as IO>::read(""),
        io_contract::is_missing,
        "missing tag",
    );
    // missing id
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2"),
        io_contract::is_missing,
        "missing id",
    );
    // bad id
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 nope 0 0 0"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    // missing value
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 0 1.0 2.0"),
        io_contract::is_missing,
        "missing value",
    );
    // bad float
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 0 nope 0 0"),
        |e| matches!(e, ParseError::BadFloat { .. }),
        "bad float",
    );
    // non-finite
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 0 nan 0 0"),
        io_contract::is_non_finite,
        "nan",
    );
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 0 inf 0 0"),
        io_contract::is_non_finite,
        "inf",
    );
    // extra token
    assert_err(
        <SE2Vertex as IO>::read("VERTEX_SE2 0 0 0 0 1"),
        io_contract::is_unexpected,
        "extra token",
    );
    // wrong layout count (too few / too many handled by missing/extra above; explicit wrong-count from parser)
    let err = ManifoldW::<SE2>::try_from_iterator(&[1.0, 2.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 3,
            actual: 2
        }
    ));
}

#[test]
fn manifold_vertex_io_contract_se3() {
    let line = io_contract::vertex_se3_line(2, &["0", "0", "0", "0", "0", "0", "1"]);
    let (id, v) = <SE3Vertex as IO>::read(&line).unwrap();
    assert_eq!(id, 2);
    assert!(v.is_optimizable());

    assert_err(
        <SE3Vertex as IO>::read(""),
        io_contract::is_missing,
        "missing tag",
    );
    assert_err(
        <SE3Vertex as IO>::read("VERTEX_SE3:QUAT bad 0 0 0 0 0 0 1"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    assert_err(
        <SE3Vertex as IO>::read("VERTEX_SE3:QUAT 0 0 0 0 0 0 0"),
        io_contract::is_missing,
        "missing value",
    );
    assert_err(
        <SE3Vertex as IO>::read("VERTEX_SE3:QUAT 0 x 0 0 0 0 0 1"),
        io_contract::is_bad_float,
        "bad float",
    );
    assert_err(
        <SE3Vertex as IO>::read("VERTEX_SE3:QUAT 0 nan 0 0 0 0 0 1"),
        io_contract::is_non_finite,
        "non-finite",
    );
    assert_err(
        <SE3Vertex as IO>::read("VERTEX_SE3:QUAT 0 0 0 0 0 0 0 1 9"),
        io_contract::is_unexpected,
        "extra token",
    );
    // wrong layout count surfaced as wrong-value-count from iterator
    let err = ManifoldW::<SE3>::try_from_iterator(&[0.0; 6]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 7,
            actual: 6
        }
    ));
}

#[test]
fn point_vertex_io_contract() {
    let line = io_contract::vertex_xyz_line(5, &["1", "2", "3"]);
    let (id, v) = <SE3PtVertex as IO>::read(&line).unwrap();
    assert_eq!(id, 5);
    assert!(v.is_optimizable());

    assert_err(
        <SE3PtVertex as IO>::read(""),
        io_contract::is_missing,
        "missing tag",
    );
    assert_err(
        <SE3PtVertex as IO>::read("VERTEX_XYZ nope 1 2 3"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    assert_err(
        <SE3PtVertex as IO>::read("VERTEX_XYZ 0 1 2"),
        io_contract::is_missing,
        "missing value",
    );
    assert_err(
        <SE3PtVertex as IO>::read("VERTEX_XYZ 0 a 2 3"),
        io_contract::is_bad_float,
        "bad float",
    );
    assert_err(
        <SE3PtVertex as IO>::read("VERTEX_XYZ 0 1 inf 3"),
        io_contract::is_non_finite,
        "non-finite",
    );
    assert_err(
        <SE3PtVertex as IO>::read("VERTEX_XYZ 0 1 2 3 4"),
        io_contract::is_unexpected,
        "extra token",
    );
    let err = PointW::<SE3>::try_from_iterator(&[1.0, 2.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 3,
            actual: 2
        }
    ));
}

fn valid_se2_edge_line() -> String {
    // EDGE_SE2 v0 v1  dx dy dtheta  i00 i01 i02 i11 i12 i22
    io_contract::edge_se2_line(0, 1, &["0.1", "0.2", "0.3", "1", "0", "0", "1", "0", "1"])
}

fn assert_baseedge_contract<T: IO>(valid: &str) {
    let (_id, _e) = T::read(valid).unwrap();

    // missing tag
    assert_err(T::read(""), io_contract::is_missing, "missing tag");
    // missing id / value (truncated)
    assert_err(T::read("EDGE_SE2 0"), io_contract::is_missing, "truncated");
    // bad id
    assert_err(
        T::read("EDGE_SE2 x 1 0 0 0 1 0 0 1 0 1"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    // bad float
    assert_err(
        T::read("EDGE_SE2 0 1 nope 0 0 1 0 0 1 0 1"),
        io_contract::is_bad_float,
        "bad float",
    );
    // non-finite
    assert_err(
        T::read("EDGE_SE2 0 1 nan 0 0 1 0 0 1 0 1"),
        io_contract::is_non_finite,
        "non-finite",
    );
    // extra token
    assert_err(
        T::read("EDGE_SE2 0 1 0 0 0 1 0 0 1 0 1 99"),
        io_contract::is_unexpected,
        "extra token",
    );
    // wrong layout (too few info/meas values -> missing)
    assert_err(
        T::read("EDGE_SE2 0 1 0 0 0 1 0 0 1 0"),
        io_contract::is_missing,
        "wrong layout short",
    );
}

#[test]
fn baseedge_analytic_io_contract() {
    assert_baseedge_contract::<BetweenSE2EdgeAnalytic>(&valid_se2_edge_line());
}

#[test]
fn baseedge_dual_io_contract() {
    assert_baseedge_contract::<BetweenSE2EdgeAutodiff>(&valid_se2_edge_line());
}

#[test]
fn pointcam_edge_io_contract() {
    // 5-value legacy layout
    let line5 =
        io_contract::pointcam_line("EDGE_PROJECT_P2MC", 10, 20, &["100", "200", "1", "0", "2"]);
    let (_id, e) = <PointCam3dEdgeAnalytic as IO>::read(&line5).unwrap();
    let meas = e.meas().into_inner();
    assert_eq!(meas[0], 100.0);
    assert_eq!(meas[1], 200.0);
    let info = e.info_ref();
    assert_eq!(info[(0, 0)], 1.0);
    assert_eq!(info[(0, 1)], 0.0);
    assert_eq!(info[(1, 1)], 2.0);

    // 9-value inline intrinsics layout (intrinsics ignored)
    let line9 = io_contract::pointcam_line(
        "EDGE_PROJECT_XYZ2UVU",
        10,
        20,
        &["500", "600", "320", "240", "100", "200", "1", "0", "2"],
    );
    let (_id, e) = <PointCam3dEdgeAnalytic as IO>::read(&line9).unwrap();
    let meas = e.meas().into_inner();
    assert_eq!(meas[0], 100.0);
    assert_eq!(meas[1], 200.0);

    // wrong layout count
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_XYZ2UVU 10 20 1 2 3 4 5 6"),
        io_contract::is_invalid_value,
        "wrong layout count",
    );
    // missing tag/id/value (short value list is reported as wrong layout count)
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read(""),
        io_contract::is_missing,
        "missing tag",
    );
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC 10"),
        io_contract::is_missing,
        "missing id",
    );
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC 10 20 100 200 1 0"),
        io_contract::is_invalid_value,
        "wrong layout/missing value",
    );
    // bad id/float
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC x 20 100 200 1 0 2"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC 10 20 nope 200 1 0 2"),
        io_contract::is_bad_float,
        "bad float",
    );
    // non-finite
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC 10 20 nan 200 1 0 2"),
        io_contract::is_non_finite,
        "non-finite",
    );
    // extra token (10th value after ids makes 10 values, unsupported)
    assert_err(
        <PointCam3dEdgeAnalytic as IO>::read("EDGE_PROJECT_P2MC 10 20 100 200 1 0 2 3 4 5"),
        io_contract::is_invalid_value,
        "extra/wrong count",
    );
}

#[test]
fn cam_vertex_io_contract() {
    let line = io_contract::vertex_cam_line(
        7,
        &[
            "0", "0", "0", "0", "0", "0", "1", "500", "500", "320", "240", "0.1",
        ],
    );
    let (id, v) = <CamVertex as IO>::read(&line).unwrap();
    assert_eq!(id, 7);
    assert!(v.is_optimizable());

    assert_err(
        <CamVertex as IO>::read(""),
        io_contract::is_missing,
        "missing tag",
    );
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM nope 0 0 0 0 0 0 1 500 500 320 240 0.1"),
        |e| matches!(e, ParseError::BadId { .. }),
        "bad id",
    );
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM 0 0 0 0 0 0 0 1 500 500 320 240"),
        io_contract::is_missing,
        "missing value",
    );
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM 0 0 0 0 0 0 0 1 bad 500 320 240 0.1"),
        io_contract::is_bad_float,
        "bad float",
    );
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM 0 0 0 0 0 0 0 1 nan 500 320 240 0.1"),
        io_contract::is_non_finite,
        "non-finite",
    );
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM 0 0 0 0 0 0 0 1 500 500 320 240 0.1 99"),
        io_contract::is_unexpected,
        "extra token",
    );
    // wrong layout / invalid intrinsics
    assert_err(
        <CamVertex as IO>::read("VERTEX_CAM 0 0 0 0 0 0 0 1 0 500 320 240 0.1"),
        io_contract::is_invalid_value,
        "invalid intrinsics",
    );
}
