use super::*;

#[test]
fn se2_try_from_iterator_rejects_short_input() {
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
fn parse_f64_rejects_non_finite() {
    let err = parse_f64("nan").unwrap_err();
    assert!(matches!(err, ParseError::NonFiniteFloat { .. }));
    let err = parse_f64("inf").unwrap_err();
    assert!(matches!(err, ParseError::NonFiniteFloat { .. }));
}

#[test]
fn try_parse_to_solver_reports_malformed_vertex() {
    let path = std::env::temp_dir().join("rlie_bad_graph.g2o");
    std::fs::write(&path, "VERTEX_SE2 1\n").unwrap();
    let res = parse_to_solver(path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    let Err(err) = res else {
        panic!("expected parse error")
    };
    match err {
        IoParseError::Parse { .. } => {}
        other => panic!("unexpected error: {other}"),
    }
}

fn parse_err(contents: &str) -> IoParseError {
    let path = std::env::temp_dir().join(format!("rlie_io_{}.g2o", rand::random::<u64>()));
    std::fs::write(&path, contents).unwrap();
    let res = parse_to_solver(path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    }
}

#[test]
fn parse_rejects_extra_field() {
    let err = parse_err("VERTEX_SE2 0 0 0 0 1\n");
    match err {
        IoParseError::Parse { source, .. } => assert!(source.to_string().contains("extra token")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_bad_float() {
    let err = parse_err("VERTEX_SE2 0 nope 0 0\n");
    match err {
        IoParseError::Parse { source, .. } => assert!(source.to_string().contains("bad float")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_unknown_tag() {
    let err = parse_err("VERTEX_UNKNOWN 0 1 2 3\n");
    match err {
        IoParseError::Parse { source, .. } => assert!(source.to_string().contains("unknown tag")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_skips_unknown_tag_when_enabled() {
    use std::io::Write;
    let mut path = std::env::temp_dir();
    path.push(format!(
        "rlie_io_skip_unknown_{}_{}.g2o",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut file = std::fs::File::create(&path).unwrap();
    writeln!(file, "VERTEX_UNKNOWN 0 1 2 3").unwrap();
    writeln!(file, "VERTEX_SE2 0 0 0 0").unwrap();
    drop(file);

    let graph = super::parse_to_solver_with_options(
        &path,
        super::G2oParseOptions {
            skip_unknown_tags: true,
        },
    )
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(graph.vertex_raw(0).is_some());
}

#[test]
fn parse_rejects_duplicate_id() {
    let err = parse_err("VERTEX_SE2 0 0 0 0\nVERTEX_SE2 0 1 0 0\n");
    match err {
        IoParseError::Graph { source, .. } => {
            assert!(matches!(source, GraphError::DuplicateVertex { id: 0 }));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_missing_vertex_ref() {
    let err = parse_err("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 1 0 0 0 1 0 0 1 0 1\n");
    match err {
        IoParseError::Graph { source, .. } => {
            assert!(matches!(source, GraphError::MissingVertex { .. }));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_truncated_edge() {
    let err = parse_err("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 0\n");
    match err {
        IoParseError::Parse { source, .. } => assert!(source.to_string().contains("missing")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_bad_info_size_extra_token() {
    // valid SE2 edge has 2 ids + 3 meas + 6 info = 11 values after tag; add one extra
    let err =
        parse_err("VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\nEDGE_SE2 0 1 0 0 0 1 0 0 1 0 1 999\n");
    match err {
        IoParseError::Parse { source, .. } => assert!(source.to_string().contains("extra token")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn pointcam_edge_parses_legacy_layout() {
    use crate::edges::edge::EdgeTraitBase;
    // tag point_id cam_id u v info00 info01 info11
    let line = "EDGE_PROJECT_P2MC 10 20 100 200 1 0 2";
    let (_id, edge) =
        <crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line).unwrap();
    assert_eq!(edge.get_vertices(), &[10, 20]);
    let meas = edge.meas().into_inner();
    assert_eq!(meas[0], 100.0);
    assert_eq!(meas[1], 200.0);
    let info = edge.info_ref();
    assert_eq!(info[(0, 0)], 1.0);
    assert_eq!(info[(0, 1)], 0.0);
    assert_eq!(info[(1, 0)], 0.0);
    assert_eq!(info[(1, 1)], 2.0);
}

#[test]
fn pointcam_edge_parses_inline_intrinsics_layout() {
    use crate::edges::edge::EdgeTraitBase;
    // g2o XYZ2UVU dialect: tag point_id cam_id fx fy cx cy u v info00 info01 info11
    // Intrinsics are carried inline in the file but are owned by CamVertex; parser must
    // ignore them and read the actual pixel measurement (u,v).
    let line = "EDGE_PROJECT_XYZ2UVU 10 20 500 600 320 240 100 200 1 0 2";
    let (_id, edge) =
        <crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line).unwrap();
    assert_eq!(edge.get_vertices(), &[10, 20]);
    let meas = edge.meas().into_inner();
    assert_eq!(meas[0], 100.0);
    assert_eq!(meas[1], 200.0);
    let info = edge.info_ref();
    assert_eq!(info[(0, 0)], 1.0);
    assert_eq!(info[(0, 1)], 0.0);
    assert_eq!(info[(1, 0)], 0.0);
    assert_eq!(info[(1, 1)], 2.0);
}

#[test]
fn pointcam_edge_rejects_wrong_token_count() {
    // 6 values after ids is neither legacy (5) nor inline-intrinsics (9)
    let line = "EDGE_PROJECT_XYZ2UVU 10 20 1 2 3 4 5 6";
    let err = match <crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("expected 5 or 9 values"), "{err}");
}

#[test]
fn vertex_cam_is_optimizable_by_default() {
    use crate::vertices::vertex::VertexMeta;
    let line = "VERTEX_CAM 7 0 0 0 0 0 0 1 500 500 320 240 0.1";
    let (id, v) = <crate::vertices::vertex::CamVertex as IO>::read(line).unwrap();
    assert_eq!(id, 7);
    assert!(v.is_optimizable());
}

#[test]
fn pointw_try_from_iterator_rejects_short_and_long() {
    use crate::lie_types::lie::PointW;
    let err = PointW::<SE3>::try_from_iterator(&[1.0, 2.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 3,
            actual: 2
        }
    ));
    let err = PointW::<SE3>::try_from_iterator(&[1.0, 2.0, 3.0, 4.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 3,
            actual: 4
        }
    ));
}

#[test]
fn se3_try_from_iterator_rejects_wrong_length() {
    let err = ManifoldW::<SE3>::try_from_iterator(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 7,
            actual: 6
        }
    ));
    let err =
        ManifoldW::<SE3>::try_from_iterator(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 9.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 7,
            actual: 8
        }
    ));
}

#[test]
fn se2_try_from_iterator_rejects_extra_tokens() {
    let err = ManifoldW::<SE2>::try_from_iterator(&[0.0, 0.0, 0.0, 1.0]).unwrap_err();
    assert!(matches!(
        err,
        ParseError::WrongValueCount {
            expected: 3,
            actual: 4
        }
    ));
}

#[test]
fn malformed_vertex_io_line_returns_typed_parse_error() {
    let err = match <SE2Vertex as IO>::read("VERTEX_SE2 0 nope 0 0") {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::BadFloat { .. }));

    let err = match <SE2Vertex as IO>::read("VERTEX_SE2 0 0 0 0 1") {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::UnexpectedToken { .. }));
}

#[test]
fn malformed_edge_io_line_returns_typed_parse_error() {
    let err = match <BetweenSE2EdgeAnalytic as IO>::read("EDGE_SE2 0 0") {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(
        err,
        ParseError::MissingId | ParseError::MissingValue
    ));
}

#[test]
fn parse_to_solver_wraps_typed_parse_error_with_source() {
    let err = parse_err("VERTEX_SE2 0 nope 0 0\n");
    match err {
        IoParseError::Parse { path, line, source } => {
            assert!(path.contains("rlie_io_"));
            assert_eq!(line, 1);
            assert!(matches!(source, ParseError::BadFloat { .. }));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn io_parse_error_source_chains() {
    use std::error::Error;
    use std::io;

    let parse = IoParseError::Parse {
        path: "p".to_string(),
        line: 1,
        source: ParseError::MissingTag,
    };
    assert!(parse.source().is_some());
    assert_eq!(parse.source().unwrap().to_string(), "missing tag");

    let graph = IoParseError::Graph {
        path: "p".to_string(),
        line: 2,
        source: GraphError::DuplicateVertex { id: 0 },
    };
    assert!(graph.source().is_some());

    let io_err = IoParseError::Io {
        path: "p".to_string(),
        source: io::Error::other("boom"),
    };
    assert!(io_err.source().is_some());
}

#[test]
fn malformed_cam_vertex_io_line_returns_typed_parse_error() {
    let err = match <crate::vertices::vertex::CamVertex as IO>::read(
        "VERTEX_CAM 0 x 0 0 0 0 0 1 500 500 320 240 0.1",
    ) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::BadFloat { .. }));

    let err = match <crate::vertices::vertex::CamVertex as IO>::read(
        "VERTEX_CAM 0 0 0 0 0 0 0 1 500 500 320 240 0.1 9",
    ) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::UnexpectedToken { .. }));

    let err = match <crate::vertices::vertex::CamVertex as IO>::read("VERTEX_CAM 0 0 0 0") {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::MissingValue));
}

#[test]
fn cam_vertex_invalid_intrinsics_reports_vertex_context() {
    // fx = 0 triggers intrinsics validation (not a token parse error).
    let err = match <crate::vertices::vertex::CamVertex as IO>::read(
        "VERTEX_CAM 0 0 0 0 0 0 0 1 0 500 320 240 0.1",
    ) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    match err {
        ParseError::InvalidValue { message } => {
            assert!(message.contains("camera intrinsics"), "{message}");
            assert!(!message.contains("invalid edge"), "{message}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn pointcam_edge_rejects_malformed_tokens() {
    let err = match <crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic as IO>::read(
        "EDGE_PROJECT_P2MC nope 20 100 200 1 0 2",
    ) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::BadId { .. }));

    let err = match <crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic as IO>::read(
        "EDGE_PROJECT_P2MC 10 20 100 bad 1 0 2",
    ) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(matches!(err, ParseError::BadFloat { .. }));
}
