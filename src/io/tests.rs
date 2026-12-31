use super::*;

#[test]
fn se2_try_from_iterator_rejects_short_input() {
    let err = ManifoldW::<SE2>::try_from_iterator(&[1.0, 2.0]).unwrap_err();
    assert!(err.contains("SE2 expected 3 values"));
}

#[test]
fn parse_f64_rejects_non_finite() {
    let err = parse_f64("nan").unwrap_err();
    assert!(err.contains("non-finite"));
    let err = parse_f64("inf").unwrap_err();
    assert!(err.contains("non-finite"));
}

#[test]
fn try_parse_to_solver_reports_malformed_vertex() {
    let path = std::env::temp_dir().join("rsophus_bad_graph.g2o");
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
    let path = std::env::temp_dir().join(format!("rsophus_io_{}.g2o", rand::random::<u64>()));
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
        IoParseError::Parse { message, .. } => assert!(message.contains("extra token")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_bad_float() {
    let err = parse_err("VERTEX_SE2 0 nope 0 0\n");
    match err {
        IoParseError::Parse { message, .. } => assert!(message.contains("bad float")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_unknown_tag() {
    let err = parse_err("VERTEX_UNKNOWN 0 1 2 3\n");
    match err {
        IoParseError::Parse { message, .. } => assert!(message.contains("unknown tag")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_skips_unknown_tag_when_enabled() {
    use std::io::Write;
    let mut path = std::env::temp_dir();
    path.push(format!(
        "rsophus_io_skip_unknown_{}_{}.g2o",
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
        IoParseError::Parse { message, .. } => assert!(message.contains("missing")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_bad_info_size_extra_token() {
    // valid SE2 edge has 2 ids + 3 meas + 6 info = 11 values after tag; add one extra
    let err =
        parse_err("VERTEX_SE2 0 0 0 0\nVERTEX_SE2 1 1 0 0\nEDGE_SE2 0 1 0 0 0 1 0 0 1 0 1 999\n");
    match err {
        IoParseError::Parse { message, .. } => assert!(message.contains("extra token")),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn pointcam_edge_parses_legacy_layout() {
    use crate::edges::edge::EdgeTraitBase;
    // tag point_id cam_id u v info00 info01 info11
    let line = "EDGE_PROJECT_P2MC 10 20 100 200 1 0 2";
    let (_id, edge) = <crate::edges::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line).unwrap();
    assert_eq!(edge.get_vertices(), &[10, 20]);
    let meas = edge.data().into_inner();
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
    let (_id, edge) = <crate::edges::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line).unwrap();
    assert_eq!(edge.get_vertices(), &[10, 20]);
    let meas = edge.data().into_inner();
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
    let err = match <crate::edges::cam_edge::PointCam3dEdgeAnalytic as IO>::read(line) {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
    };
    assert!(err.contains("expected 5 or 9 values"), "{err}");
}

#[test]
fn vertex_cam_is_optimizable_by_default() {
    use crate::vertices::vertex::VertexMeta;
    let line = "VERTEX_CAM 7 0 0 0 0 0 0 1 500 500 320 240 0.1";
    let (id, v) = <crate::vertices::vertex::CamVertex as IO>::read(line).unwrap();
    assert_eq!(id, 7);
    assert!(v.is_optimizable());
}
