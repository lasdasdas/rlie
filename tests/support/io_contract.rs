#![allow(dead_code)]

use rlie::io::{IO, ParseError};

pub fn vertex_se2_line(id: usize, vals: &[&str]) -> String {
    let mut s = format!("VERTEX_SE2 {id}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn vertex_se3_line(id: usize, vals: &[&str]) -> String {
    let mut s = format!("VERTEX_SE3:QUAT {id}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn vertex_xyz_line(id: usize, vals: &[&str]) -> String {
    let mut s = format!("VERTEX_XYZ {id}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn edge_se2_line(v0: usize, v1: usize, vals: &[&str]) -> String {
    let mut s = format!("EDGE_SE2 {v0} {v1}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn vertex_cam_line(id: usize, vals: &[&str]) -> String {
    let mut s = format!("VERTEX_CAM {id}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn pointcam_line(tag: &str, p: usize, c: usize, vals: &[&str]) -> String {
    let mut s = format!("{tag} {p} {c}");
    for v in vals {
        s.push(' ');
        s.push_str(v);
    }
    s
}

pub fn expect_parse_err<T>(res: Result<T, ParseError>) -> ParseError {
    match res {
        Ok(_) => panic!("expected ParseError, got Ok"),
        Err(e) => e,
    }
}

#[macro_export]
macro_rules! assert_parse_err {
    ($res:expr, $pat:pat $(,)?) => {{
        let err = $crate::io_contract::expect_parse_err($res);
        match &err {
            $pat => err,
            other => panic!("unexpected parse error variant: {other:?}"),
        }
    }};
}

pub fn is_bad_float(err: &ParseError) -> bool {
    matches!(err, ParseError::BadFloat { .. })
}
pub fn is_non_finite(err: &ParseError) -> bool {
    matches!(err, ParseError::NonFiniteFloat { .. })
}
pub fn is_missing(err: &ParseError) -> bool {
    matches!(
        err,
        ParseError::MissingId | ParseError::MissingValue | ParseError::MissingTag
    )
}
pub fn is_wrong_count(err: &ParseError) -> bool {
    matches!(err, ParseError::WrongValueCount { .. })
}
pub fn is_unexpected(err: &ParseError) -> bool {
    matches!(err, ParseError::UnexpectedToken { .. })
}
pub fn is_invalid_value(err: &ParseError) -> bool {
    matches!(err, ParseError::InvalidValue { .. })
}

#[derive(Clone, Copy, Debug)]
pub enum IoErrorKind {
    Missing,
    BadId,
    BadFloat,
    NonFinite,
    WrongCount,
    Unexpected,
    InvalidValue,
}

impl IoErrorKind {
    pub fn matches(self, err: &ParseError) -> bool {
        match self {
            Self::Missing => is_missing(err),
            Self::BadId => matches!(err, ParseError::BadId { .. }),
            Self::BadFloat => is_bad_float(err),
            Self::NonFinite => is_non_finite(err),
            Self::WrongCount => is_wrong_count(err),
            Self::Unexpected => is_unexpected(err),
            Self::InvalidValue => is_invalid_value(err),
        }
    }
}

pub fn assert_io_rejects<T: IO>(cases: &[(&str, IoErrorKind, &str)]) {
    for &(input, kind, ctx) in cases {
        let err = expect_parse_err(T::read(input));
        assert!(
            kind.matches(&err),
            "{ctx}: input {input:?}: unexpected error {err:?}"
        );
    }
}
