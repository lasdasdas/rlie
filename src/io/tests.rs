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
    let err = match res {
        Ok(_) => panic!("expected parse error"),
        Err(err) => err,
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
            assert!(matches!(source, GraphError::DuplicateVertex { id: 0 }))
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn parse_rejects_missing_vertex_ref() {
    let err = parse_err("VERTEX_SE2 0 0 0 0\nEDGE_SE2 0 1 0 0 0 1 0 0 1 0 1\n");
    match err {
        IoParseError::Graph { source, .. } => {
            assert!(matches!(source, GraphError::MissingVertex { .. }))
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
