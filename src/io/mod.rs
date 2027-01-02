use std::fs::File;
use std::io::{self, BufRead};
use std::marker::PhantomData;
use std::path::Path;

use nalgebra as na;

use crate::edges::dual_measurement::DualMeasurement;
use crate::edges::edge::{
    BaseEdge, GraphEdge, JacobianArity, JacobianMode, JacobianTuple, VertexArity, VertexTuple,
};
use crate::edges::impls::binary_lie_between::{BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic};
use crate::edges::impls::cam_edge::PointCam3dEdgeAnalytic;
use crate::edges::vertex_tuple::VertexTupleIds;
use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::lie::{LieTrait, ManifoldW, PointW};
use crate::lie_types::matrix::{FromDMatrix, ScalarMatrix};
use crate::na::types::OMatrixf;
use crate::solvers::graph::{Graph, GraphError};
use crate::vertices::vertex::{
    BaseVertex, CamVertex, CameraIntrinsics, GraphVertex, NoneT, SE2Vertex, SE3PtVertex, SE3Vertex,
    VertexId,
};

/// Typed parse error for G2O-like IO and token parsing.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ParseError {
    /// A required tag/token was missing.
    MissingTag,
    /// A required id token was missing.
    MissingId,
    /// An id token could not be parsed.
    BadId { token: String },
    /// A required numeric/value token was missing.
    MissingValue,
    /// A float token could not be parsed.
    BadFloat { token: String },
    /// A float token parsed but is NaN/inf.
    NonFiniteFloat { token: String },
    /// The token/value count did not match the expected shape.
    WrongValueCount { expected: usize, actual: usize },
    /// An unexpected extra token remained after parsing.
    UnexpectedToken { token: String },
    /// A value was syntactically valid but semantically invalid.
    InvalidValue { message: String },
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingTag => write!(f, "missing tag"),
            Self::MissingId => write!(f, "missing id"),
            Self::BadId { token } => write!(f, "bad id '{token}'"),
            Self::MissingValue => write!(f, "missing value"),
            Self::BadFloat { token } => write!(f, "bad float '{token}'"),
            Self::NonFiniteFloat { token } => write!(f, "non-finite float '{token}'"),
            Self::WrongValueCount { expected, actual } => {
                write!(f, "wrong value count: expected {expected}, got {actual}")
            }
            Self::UnexpectedToken { token } => write!(f, "unexpected extra token '{token}'"),
            Self::InvalidValue { message } => write!(f, "invalid value: {message}"),
        }
    }
}

impl std::error::Error for ParseError {}

pub trait G2oParse: Sized {
    /// Parses this type from a float iterator/token slice.
    ///
    /// # Errors
    ///
    /// Returns a typed parse error when the input has wrong length or invalid values.
    fn try_from_iterator(i: &[f64]) -> Result<Self, ParseError>;
}

impl G2oParse for ManifoldW<SE2> {
    fn try_from_iterator(i: &[f64]) -> Result<Self, ParseError> {
        if i.len() != 3 {
            return Err(ParseError::WrongValueCount {
                expected: 3,
                actual: i.len(),
            });
        }
        let theta = i[2];
        let t = na::geometry::Translation2::new(i[0], i[1]);
        let r = na::geometry::UnitComplex::from_angle(theta);
        let g = na::geometry::Isometry2::from_parts(t, r);
        Ok(ManifoldW::<SE2>::new(g.into()))
    }
}

impl<T: LieTrait> G2oParse for PointW<T>
where
    Self: FromDMatrix,
{
    fn try_from_iterator(i: &[f64]) -> Result<Self, ParseError> {
        let expected = <<T as LieTrait>::PointT as ScalarMatrix>::LEN;
        if i.len() != expected {
            return Err(ParseError::WrongValueCount {
                expected,
                actual: i.len(),
            });
        }
        let d = na::DVector::<f64>::from_iterator(i.len(), i.iter().copied());
        Ok(Self::from_dv(d))
    }
}

fn read_lines<P>(filename: P) -> io::Result<io::Lines<io::BufReader<File>>>
where
    P: AsRef<Path>,
{
    let file = File::open(filename)?;
    Ok(io::BufReader::new(file).lines())
}

fn parse_f64(token: &str) -> Result<f64, ParseError> {
    let v = token.parse::<f64>().map_err(|_| ParseError::BadFloat {
        token: token.to_string(),
    })?;
    if !v.is_finite() {
        return Err(ParseError::NonFiniteFloat {
            token: token.to_string(),
        });
    }
    Ok(v)
}

struct Tokens<'a>(std::str::SplitWhitespace<'a>);

impl<'a> Tokens<'a> {
    fn new(s: &'a str) -> Self {
        Self(s.split_whitespace())
    }

    fn next(&mut self) -> Option<&'a str> {
        self.0.next()
    }

    fn tag(&mut self) -> Result<&'a str, ParseError> {
        self.next().ok_or(ParseError::MissingTag)
    }

    fn id(&mut self) -> Result<usize, ParseError> {
        let tok = self.next().ok_or(ParseError::MissingId)?;
        tok.parse::<usize>().map_err(|_| ParseError::BadId {
            token: tok.to_string(),
        })
    }

    fn f64(&mut self) -> Result<f64, ParseError> {
        let tok = self.next().ok_or(ParseError::MissingValue)?;
        parse_f64(tok)
    }

    fn f64_n(&mut self, n: usize) -> Result<Vec<f64>, ParseError> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f64()?);
        }
        Ok(out)
    }

    fn ids<const N: usize>(&mut self) -> Result<[usize; N], ParseError> {
        let mut out = [0usize; N];
        for slot in &mut out {
            *slot = self.id()?;
        }
        Ok(out)
    }

    fn rest_f64(&mut self) -> Result<Vec<f64>, ParseError> {
        let mut out = Vec::new();
        while let Some(tok) = self.next() {
            out.push(parse_f64(tok)?);
        }
        Ok(out)
    }

    fn ensure_end(&mut self) -> Result<(), ParseError> {
        if let Some(tok) = self.next() {
            return Err(ParseError::UnexpectedToken {
                token: tok.to_string(),
            });
        }
        Ok(())
    }
}

fn invalid_value(err: impl std::fmt::Display) -> ParseError {
    ParseError::InvalidValue {
        message: err.to_string(),
    }
}

fn invalid_edge(err: impl std::fmt::Display) -> ParseError {
    ParseError::InvalidValue {
        message: format!("invalid edge: {err}"),
    }
}

/// Error raised while parsing a graph from a G2O-like file.
#[derive(Debug)]
pub enum IoParseError {
    /// Failed to open or read the file.
    Io { path: String, source: io::Error },
    /// Failed to read a specific line.
    LineRead {
        path: String,
        line: usize,
        source: io::Error,
    },
    /// A line could not be parsed.
    Parse {
        path: String,
        line: usize,
        source: ParseError,
    },
    /// Graph insertion/validation failed for a parsed item.
    Graph {
        path: String,
        line: usize,
        source: GraphError,
    },
}

impl std::fmt::Display for IoParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "failed to read {path}: {source}"),
            Self::LineRead { path, line, source } => {
                write!(f, "failed reading {path}:{line}: {source}")
            }
            Self::Parse { path, line, source } => {
                write!(f, "failed parsing {path}:{line}: {source}")
            }
            Self::Graph { path, line, source } => {
                write!(f, "invalid graph data at {path}:{line}: {source}")
            }
        }
    }
}

impl std::error::Error for IoParseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::LineRead { source, .. } => Some(source),
            Self::Graph { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
        }
    }
}

pub trait IO {
    /// Parse one line into `(id, value)`.
    ///
    /// # Errors
    ///
    /// Returns a typed parse error when the line is malformed.
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError>
    where
        Self: Sized;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct G2oParseOptions {
    /// Skip unknown tags instead of returning a parse error.
    pub skip_unknown_tags: bool,
}

enum IoLineError {
    Parse(ParseError),
    Graph(GraphError),
}

type G2oLineHandler = fn(&str, &mut Graph) -> Result<(), IoLineError>;

fn parse_vertex_line<T>(line: &str, graph: &mut Graph) -> Result<(), IoLineError>
where
    T: IO + GraphVertex + 'static,
{
    let (id, v) = T::read(line).map_err(IoLineError::Parse)?;
    graph
        .insert_vertex(VertexId::<()>::from_raw(id), v)
        .map_err(IoLineError::Graph)?;
    Ok(())
}

fn parse_edge_line<T>(line: &str, graph: &mut Graph) -> Result<(), IoLineError>
where
    T: IO + GraphEdge + Clone + 'static,
{
    let (_id, e) = T::read(line).map_err(IoLineError::Parse)?;
    graph.add_edge(*e).map_err(IoLineError::Graph)?;
    Ok(())
}

fn g2o_tag_registry() -> Vec<(&'static str, G2oLineHandler)> {
    vec![
        ("VERTEX_SE3:QUAT", parse_vertex_line::<SE3Vertex>),
        ("VERTEX_SE2", parse_vertex_line::<SE2Vertex>),
        ("VERTEX_XYZ", parse_vertex_line::<SE3PtVertex>),
        ("VERTEX_POINTXYZ", parse_vertex_line::<SE3PtVertex>),
        ("VERTEX_TRACKXYZ", parse_vertex_line::<SE3PtVertex>),
        ("VERTEX_CAM", parse_vertex_line::<CamVertex>),
        ("EDGE_SE3:QUAT", parse_edge_line::<BetweenSE3EdgeAnalytic>),
        ("EDGE_SE2", parse_edge_line::<BetweenSE2EdgeAnalytic>),
        (
            "EDGE_PROJECT_P2MC",
            parse_edge_line::<PointCam3dEdgeAnalytic>,
        ),
        (
            "EDGE_PROJECT_XYZ2UVU:RECTIFIED",
            parse_edge_line::<PointCam3dEdgeAnalytic>,
        ),
        (
            "EDGE_PROJECT_XYZ2UVU",
            parse_edge_line::<PointCam3dEdgeAnalytic>,
        ),
    ]
}

/// Parses a graph from a G2O-like file, returning contextual errors instead of
/// panicking on IO or graph-structure failures.
///
/// # Errors
///
/// Returns [`IoParseError`] when the file cannot be read, a line cannot be
/// parsed by the existing `IO` readers, or the resulting graph insertion is
/// invalid (duplicate id, missing vertex, vertex type mismatch, etc.).
pub fn parse_to_solver(path: impl AsRef<Path>) -> Result<Graph, IoParseError> {
    parse_to_solver_with_options(path, G2oParseOptions::default())
}

/// Parses a graph from a G2O-like file with configurable behavior.
///
/// # Errors
///
/// Returns [`IoParseError`] when the file cannot be read, a line cannot be
/// parsed by a registered handler, or graph insertion is invalid.
pub fn parse_to_solver_with_options(
    path: impl AsRef<Path>,
    options: G2oParseOptions,
) -> Result<Graph, IoParseError> {
    let path_ref = path.as_ref();
    let path_str = path_ref.display().to_string();
    let lines = read_lines(path_ref).map_err(|source| IoParseError::Io {
        path: path_str.clone(),
        source,
    })?;

    let mut s = Graph::default();
    let registry = g2o_tag_registry();

    for (idx, line) in lines.enumerate() {
        let count = idx + 1;
        let line_str = line.map_err(|source| IoParseError::LineRead {
            path: path_str.clone(),
            line: count,
            source,
        })?;
        let trimmed = line_str.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let tag = trimmed.split_whitespace().next().unwrap_or("");
        let Some((_, handler)) = registry.iter().find(|(name, _)| *name == tag) else {
            if options.skip_unknown_tags {
                continue;
            }
            return Err(IoParseError::Parse {
                path: path_str,
                line: count,
                source: ParseError::InvalidValue {
                    message: format!("unknown tag '{tag}'"),
                },
            });
        };

        handler(trimmed, &mut s).map_err(|err| match err {
            IoLineError::Parse(source) => IoParseError::Parse {
                path: path_str.clone(),
                line: count,
                source,
            },
            IoLineError::Graph(source) => IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            },
        })?;
    }
    Ok(s)
}

impl<T, M, MarkerT> IO for BaseVertex<ManifoldW<T>, M, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    ManifoldW<T>: G2oParse,
    MarkerT: Copy,
{
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut t = Tokens::new(s);
        let _tag = t.tag()?;
        let id = t.id()?;
        let floats = t.f64_n(<T as LieTrait>::USIZE)?;
        t.ensure_end()?;
        Ok((
            id,
            Box::<Self>::new(Self::new(ManifoldW::<T>::try_from_iterator(&floats)?, true)),
        ))
    }
}

impl<T, Q, MarkerT> IO for BaseVertex<PointW<T>, Q, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    PointW<T>: G2oParse,
    MarkerT: Copy,
{
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut t = Tokens::new(s);
        let _tag = t.tag()?;
        let id = t.id()?;
        let floats = t.f64_n(<T as LieTrait>::PTSIZE)?;
        t.ensure_end()?;
        Ok((
            id,
            Box::<Self>::new(Self::new(PointW::<T>::try_from_iterator(&floats)?, true)),
        ))
    }
}

fn parse_edge_tokens<const V: usize>(
    s: &str,
    meas_len: usize,
    info_len: usize,
) -> Result<([usize; V], Vec<f64>, Vec<f64>), ParseError> {
    let mut t = Tokens::new(s);
    let _tag = t.tag()?;
    let vertices = t.ids::<V>()?;
    let meas_f = t.f64_n(meas_len)?;
    let info_f = t.f64_n(info_len)?;
    t.ensure_end()?;
    Ok((vertices, meas_f, info_f))
}

fn parse_symmetric_upper<const R: usize>(
    dim: usize,
    vals: &[f64],
) -> Result<OMatrixf<f64, R, R>, ParseError> {
    let expected = dim * (dim + 1) / 2;
    if vals.len() != expected {
        return Err(ParseError::WrongValueCount {
            expected,
            actual: vals.len(),
        });
    }
    let mut info = OMatrixf::<f64, R, R>::zeros();
    let mut it = vals.iter().copied();
    for i in 0..dim {
        for j in i..dim {
            let local = it.next().ok_or(ParseError::MissingValue)?;
            info[(i, j)] = local;
            if i != j {
                info[(j, i)] = local;
            }
        }
    }
    Ok(info)
}

fn parse_edge_info<T, const R: usize>(info_f: &[f64]) -> Result<T::JacobianT, ParseError>
where
    T: LieTrait<JacobianT = OMatrixf<f64, R, R>>,
{
    parse_symmetric_upper::<R>(T::OSIZE, info_f)
}

impl<T, J, VertexTypes, const V: usize, const R: usize, const S: usize, Mode, Kind> IO
    for BaseEdge<ManifoldW<T>, <T as LieTrait>::JacobianT, V, J, VertexTypes, (Mode, Kind)>
where
    VertexTypes: VertexTuple + VertexArity<V> + VertexTupleIds<V>,
    T: LieTrait<ManifoldT = OMatrixf<f64, S, S>, JacobianT = OMatrixf<f64, R, R>> + Copy,
    ManifoldW<T>: G2oParse,
    T::TangentT: std::fmt::Display,
    Mode: JacobianMode,
    J: Copy + JacobianTuple + JacobianArity<V>,
{
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let (vertices, meas_f, info_f) = parse_edge_tokens::<V>(s, T::USIZE, info_size)?;
        let liemeas = ManifoldW::<T>::try_from_iterator(&meas_f)?;
        let info = parse_edge_info::<T, R>(&info_f)?;
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(invalid_edge)?),
        ))
    }
}

impl<T, D, J, VertexTypes, const V: usize, const R: usize, const S: usize, Mode, Kind> IO
    for BaseEdge<
        DualMeasurement<ManifoldW<T>, D>,
        <T as LieTrait>::JacobianT,
        V,
        J,
        VertexTypes,
        (Mode, Kind),
    >
where
    VertexTypes: VertexTuple + VertexArity<V> + VertexTupleIds<V>,
    T: LieTrait<ManifoldT = OMatrixf<f64, S, S>, JacobianT = OMatrixf<f64, R, R>> + Copy,
    ManifoldW<T>: G2oParse,
    T::TangentT: std::fmt::Display,
    Mode: JacobianMode,
    J: Copy + JacobianTuple + JacobianArity<V>,
{
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let (vertices, meas_f, info_f) = parse_edge_tokens::<V>(s, T::USIZE, info_size)?;
        let liemeas =
            DualMeasurement::new_with_derived(ManifoldW::<T>::try_from_iterator(&meas_f)?);
        let info = parse_edge_info::<T, R>(&info_f)?;
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(invalid_edge)?),
        ))
    }
}

impl IO for PointCam3dEdgeAnalytic {
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut t = Tokens::new(s);
        let _tag = t.tag()?;
        let vertices = t.ids::<2>()?;
        let rest = t.rest_f64()?;

        // Supported layouts (after tag + 2 vertex ids):
        // - 5 values:  u v  info00 info01 info11
        // - 9 values:  fx fy cx cy  u v  info00 info01 info11  (inline intrinsics; ignored,
        //   intrinsics come from the CamVertex)
        let (meas_f, info_f) = match rest.len() {
            5 => (&rest[0..2], &rest[2..5]),
            9 => (&rest[4..6], &rest[6..9]),
            n => {
                return Err(ParseError::InvalidValue {
                    message: format!(
                        "EDGE_PROJECT_* expected 5 or 9 values after vertex ids (u v info3 | fx fy cx cy u v info3), got {n}"
                    ),
                });
            }
        };

        let liemeas = PointW::<SE2>::try_from_iterator(meas_f)?;
        let info = parse_symmetric_upper::<2>(2, info_f)?;
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(invalid_edge)?),
        ))
    }
}

impl IO for CamVertex {
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut t = Tokens::new(s);
        let _tag = t.tag()?;
        let id = t.id()?;
        let data_floats = t.f64_n(7)?;
        let fx = t.f64()?;
        let fy = t.f64()?;
        let cx = t.f64()?;
        let cy = t.f64()?;
        let baseline = t.f64()?;
        t.ensure_end()?;

        let intrinsics = CameraIntrinsics {
            fx,
            fy,
            cx,
            cy,
            baseline,
        };

        let manifold_data = ManifoldW::<SE3>::try_from_iterator(&data_floats)?;
        // Match other vertex readers: parsed vertices are optimizable by default.
        let vertex = CamVertex::try_new_with_storage(manifold_data, true, intrinsics)
            .map_err(invalid_value)?;
        Ok((id, Box::new(vertex)))
    }
}

#[cfg(test)]
mod tests;
