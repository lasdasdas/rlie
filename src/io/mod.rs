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
use crate::edges::impls::cam_edge::{CamInfo, PointCam3dEdgeAnalytic};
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

fn ensure_no_extra_tokens<'a>(mut it: impl Iterator<Item = &'a str>) -> Result<(), ParseError> {
    if let Some(tok) = it.next() {
        return Err(ParseError::UnexpectedToken {
            token: tok.to_string(),
        });
    }
    Ok(())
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
        let mut c = s.split(' ').filter(|s| !s.is_empty());
        let _tag = c.next().ok_or(ParseError::MissingTag)?;
        let id_tok = c.next().ok_or(ParseError::MissingId)?;
        let id = id_tok.parse::<usize>().map_err(|_| ParseError::BadId {
            token: id_tok.to_string(),
        })?;
        let mut floats = Vec::with_capacity(<T as LieTrait>::USIZE);
        for _i in 0..<T as LieTrait>::USIZE {
            let tok = c.next().ok_or(ParseError::MissingValue)?;
            let v = parse_f64(tok)?;
            floats.push(v);
        }
        ensure_no_extra_tokens(c)?;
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
        let mut c = s.split(' ').filter(|s| !s.is_empty());
        let _tag = c.next().ok_or(ParseError::MissingTag)?;
        let id_tok = c.next().ok_or(ParseError::MissingId)?;
        let id = id_tok.parse::<usize>().map_err(|_| ParseError::BadId {
            token: id_tok.to_string(),
        })?;
        let expected = <T as LieTrait>::PTSIZE;
        let mut floats = Vec::with_capacity(expected);
        for _i in 0..expected {
            let tok = c.next().ok_or(ParseError::MissingValue)?;
            let v = parse_f64(tok)?;
            floats.push(v);
        }
        ensure_no_extra_tokens(c)?;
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
    let mut c = s.split(' ').filter(|s| !s.is_empty());
    let _tag = c.next().ok_or(ParseError::MissingTag)?;

    let mut vertices_vec = Vec::with_capacity(V);
    for _ in 0..V {
        let tok = c.next().ok_or(ParseError::MissingId)?;
        let v = tok.parse::<usize>().map_err(|_| ParseError::BadId {
            token: tok.to_string(),
        })?;
        vertices_vec.push(v);
    }
    let vertices: [usize; V] = vertices_vec
        .try_into()
        .map_err(|_| ParseError::InvalidValue {
            message: format!("wrong vertex id count: expected {V}"),
        })?;

    let mut meas_f = Vec::with_capacity(meas_len);
    for _ in 0..meas_len {
        let tok = c.next().ok_or(ParseError::MissingValue)?;
        meas_f.push(parse_f64(tok)?);
    }

    let mut info_f = Vec::with_capacity(info_len);
    for _ in 0..info_len {
        let tok = c.next().ok_or(ParseError::MissingValue)?;
        info_f.push(parse_f64(tok)?);
    }

    ensure_no_extra_tokens(c)?;
    Ok((vertices, meas_f, info_f))
}

fn parse_edge_info<T, const R: usize>(info_f: Vec<f64>) -> Result<T::JacobianT, ParseError>
where
    T: LieTrait<JacobianT = OMatrixf<f64, R, R>>,
{
    let mut info = T::JacobianT::zeros();
    let mut it = info_f.into_iter();
    for i in 0..T::OSIZE {
        for j in i..T::OSIZE {
            let local = it.next().ok_or(ParseError::MissingValue)?;
            info[(i, j)] = local;
            if i != j {
                info[(j, i)] = local;
            }
        }
    }
    Ok(info)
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
        let info = parse_edge_info::<T, R>(info_f)?;
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(|e| {
                ParseError::InvalidValue {
                    message: format!("invalid edge: {e}"),
                }
            })?),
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
        let info = parse_edge_info::<T, R>(info_f)?;
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(|e| {
                ParseError::InvalidValue {
                    message: format!("invalid edge: {e}"),
                }
            })?),
        ))
    }
}

impl IO for PointCam3dEdgeAnalytic {
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = s.split(' ').filter(|s| !s.is_empty());
        let _tag = c.next().ok_or(ParseError::MissingTag)?;

        let mut vertices_vec = Vec::with_capacity(2);
        for _ in 0..2 {
            let tok = c.next().ok_or(ParseError::MissingId)?;
            let v = tok.parse::<usize>().map_err(|_| ParseError::BadId {
                token: tok.to_string(),
            })?;
            vertices_vec.push(v);
        }
        let vertices: [usize; 2] =
            vertices_vec
                .try_into()
                .map_err(|_| ParseError::InvalidValue {
                    message: "wrong vertex id count: expected 2".to_string(),
                })?;

        let mut rest: Vec<f64> = Vec::new();
        for tok in c {
            rest.push(parse_f64(tok)?);
        }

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

        let mut info = CamInfo::zeros();
        let mut it = info_f.iter().copied();
        for i in 0..2 {
            for j in i..2 {
                let local = it.next().ok_or(ParseError::MissingValue)?;
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        Ok((
            1,
            Box::<Self>::new(Self::try_new_raw(liemeas, vertices, info).map_err(|e| {
                ParseError::InvalidValue {
                    message: e.to_string(),
                }
            })?),
        ))
    }
}

impl IO for CamVertex {
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = s.split_whitespace();

        c.next().ok_or(ParseError::MissingTag)?;

        let id_tok = c.next().ok_or(ParseError::MissingId)?;
        let id = id_tok.parse::<usize>().map_err(|_| ParseError::BadId {
            token: id_tok.to_string(),
        })?;

        let mut data_floats = Vec::with_capacity(7);
        for _ in 0..7 {
            let val = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
            data_floats.push(val);
        }

        let fx = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
        let fy = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
        let cx = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
        let cy = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
        let baseline = parse_f64(c.next().ok_or(ParseError::MissingValue)?)?;
        ensure_no_extra_tokens(c)?;

        let intrinsics = CameraIntrinsics {
            fx,
            fy,
            cx,
            cy,
            baseline,
        };

        let manifold_data = ManifoldW::<SE3>::try_from_iterator(&data_floats)?;
        // Match other vertex readers: parsed vertices are optimizable by default.
        let vertex =
            CamVertex::try_new_with_storage(manifold_data, true, intrinsics).map_err(|e| {
                ParseError::InvalidValue {
                    message: e.to_string(),
                }
            })?;
        Ok((id, Box::new(vertex)))
    }
}

#[cfg(test)]
mod tests;
