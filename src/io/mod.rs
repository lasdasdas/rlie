#![allow(unexpected_cfgs)]

use std::fs::File;
use std::io::{self, BufRead};
use std::marker::PhantomData;
use std::path::Path;

use nalgebra as na;

use crate::assert_no_nan;
use crate::edges::binary_lie_between::{BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic};
use crate::edges::cam_edge::*;
use crate::edges::edge::{BaseEdge, JacobianArity, JacobianTuple, VertexArity, VertexTuple};
use crate::lie_types::lie::*;
use crate::lie_types::matrix::*;
use crate::lie_types::se2::SE2;
use crate::solvers::graph::{Graph, GraphError};

use crate::lie_types::se3::SE3;
use crate::na::types::*;
use crate::vertices::vertex::*;

pub trait Iter: Sized {
    fn from_iterator(i: &[f64]) -> Self {
        Self::try_from_iterator(i).unwrap_or_else(|e| panic!("{e}"))
    }
    fn try_from_iterator(i: &[f64]) -> Result<Self, String>;
}

impl Iter for ManifoldW<SE2> {
    fn try_from_iterator(i: &[f64]) -> Result<Self, String> {
        if i.len() < 3 {
            return Err(format!("SE2 expected 3 values, got {}", i.len()));
        }
        let theta = i[2];
        let t = na::geometry::Translation2::new(i[0], i[1]);
        let r = na::geometry::UnitComplex::from_angle(theta);
        let g = na::geometry::Isometry2::from_parts(t, r);
        Ok(ManifoldW::<SE2>::new(g.into()))
    }
}

impl<T: LieTrait> Iter for PointW<T>
where
    PointW<T>: FromDMatrix,
{
    fn try_from_iterator(i: &[f64]) -> Result<Self, String> {
        let d = na::DVector::<f64>::from_iterator(i.len(), i.iter().cloned());
        Ok(PointW::<T>::from_dv(d))
    }
}

fn read_lines<P>(filename: P) -> io::Result<io::Lines<io::BufReader<File>>>
where
    P: AsRef<Path>,
{
    let file = File::open(filename)?;
    Ok(io::BufReader::new(file).lines())
}

fn parse_f64(token: &str) -> Result<f64, String> {
    let v = token
        .parse::<f64>()
        .map_err(|e| format!("io: bad float '{token}': {e}"))?;
    if !v.is_finite() {
        return Err(format!("io: non-finite float '{token}'"));
    }
    Ok(v)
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
        message: String,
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
            Self::Parse {
                path,
                line,
                message,
            } => {
                write!(f, "failed parsing {path}:{line}: {message}")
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
            Self::Parse { .. } => None,
        }
    }
}

pub trait IO {
    fn write(&self, index: &usize) -> String;
    /// Parse one line into `(id, value)`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable parse error when the line is malformed.
    fn read(s: &str) -> Result<(usize, Box<Self>), String>
    where
        Self: Sized;
}

/// Parses a graph, panicking with a contextual message on failure.
///
/// Prefer [`try_parse_to_solver`] when the caller can handle malformed input.
pub fn parse_to_solver(path: String) -> Graph {
    try_parse_to_solver(&path).unwrap_or_else(|err| crate::utils::fatal(err.to_string()))
}

/// Parses a graph from a G2O-like file, returning contextual errors instead of
/// panicking on IO or graph-structure failures.
///
/// # Errors
///
/// Returns [`IoParseError`] when the file cannot be read, a line cannot be
/// parsed by the existing `IO` readers, or the resulting graph insertion is
/// invalid (duplicate id, missing vertex, vertex type mismatch, etc.).
pub fn try_parse_to_solver(path: impl AsRef<Path>) -> Result<Graph, IoParseError> {
    let path_ref = path.as_ref();
    let path_str = path_ref.display().to_string();
    let lines = read_lines(path_ref).map_err(|source| IoParseError::Io {
        path: path_str.clone(),
        source,
    })?;

    let mut s = Graph::default();
    let mut count = 0usize;

    for line in lines {
        count += 1;
        if count.is_multiple_of(1000) {
            println!("{count}");
        }
        let line_str = line.map_err(|source| IoParseError::LineRead {
            path: path_str.clone(),
            line: count,
            source,
        })?;

        let graph_result: Result<usize, IoParseError> = if line_str.starts_with("VERTEX_SE3:QUAT") {
            let (i, v) = SE3Vertex::read(&line_str).map_err(|message| IoParseError::Parse {
                path: path_str.clone(),
                line: count,
                message,
            })?;
            s.insert_vertex(i, v).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("VERTEX_SE2") {
            let (i, v) = SE2Vertex::read(&line_str).map_err(|message| IoParseError::Parse {
                path: path_str.clone(),
                line: count,
                message,
            })?;
            s.insert_vertex(i, v).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("VERTEX_XYZ") {
            let (i, v) = SE3PtVertex::read(&line_str).map_err(|message| IoParseError::Parse {
                path: path_str.clone(),
                line: count,
                message,
            })?;
            s.insert_vertex(i, v).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("VERTEX_CAM") {
            let (i, v) = CamVertex::read(&line_str).map_err(|message| IoParseError::Parse {
                path: path_str.clone(),
                line: count,
                message,
            })?;
            s.insert_vertex(i, v).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("EDGE_SE3:QUAT") {
            let (_i, e) =
                BetweenSE3EdgeAnalytic::read(&line_str).map_err(|message| IoParseError::Parse {
                    path: path_str.clone(),
                    line: count,
                    message,
                })?;
            s.add_edge(*e).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("EDGE_SE2") {
            let (_i, e) =
                BetweenSE2EdgeAnalytic::read(&line_str).map_err(|message| IoParseError::Parse {
                    path: path_str.clone(),
                    line: count,
                    message,
                })?;
            s.add_edge(*e).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else if line_str.starts_with("EDGE_PROJECT_P2MC")
            || line_str.starts_with("EDGE_PROJECT_XYZ2UVU:RECTIFIED")
        {
            let (_i, e) =
                PointCam3dEdgeAnalytic::read(&line_str).map_err(|message| IoParseError::Parse {
                    path: path_str.clone(),
                    line: count,
                    message,
                })?;
            s.add_edge(*e).map_err(|source| IoParseError::Graph {
                path: path_str.clone(),
                line: count,
                source,
            })
        } else {
            println!("In line:{} {}", count, line_str);
            continue;
        };

        graph_result?;
    }
    Ok(s)
}

impl<T, M, MarkerT> IO for BaseVertex<ManifoldW<T>, M, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    ManifoldW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), String> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().ok_or_else(|| "io: missing tag".to_string())?;
        let id = c
            .next()
            .ok_or_else(|| "io: missing id".to_string())?
            .parse::<usize>()
            .map_err(|e| format!("io: bad id: {e}"))?;
        let mut floats = Vec::with_capacity(<T as LieTrait>::USIZE);
        for _i in 0..<T as LieTrait>::USIZE {
            let tok = c.next().ok_or_else(|| "io: missing value".to_string())?;
            let v = parse_f64(tok)?;
            floats.push(v);
        }
        Ok((
            id,
            Box::<Self>::new(Self::new(
                ManifoldW::<T>::try_from_iterator(&floats).map_err(|e| format!("io: {e}"))?,
                true,
            )),
        ))
    }
}

impl<T, Q, MarkerT> IO for BaseVertex<PointW<T>, Q, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    PointW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), String> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().ok_or_else(|| "io: missing tag".to_string())?;
        let id = c
            .next()
            .ok_or_else(|| "io: missing id".to_string())?
            .parse::<usize>()
            .map_err(|e| format!("io: bad id: {e}"))?;
        let mut floats = Vec::with_capacity(<T as LieTrait>::PTOSIZE);
        for _i in 0..<T as LieTrait>::PTOSIZE {
            let tok = c.next().ok_or_else(|| "io: missing value".to_string())?;
            let v = parse_f64(tok)?;
            floats.push(v);
        }
        Ok((
            id,
            Box::<Self>::new(Self::new(
                PointW::<T>::try_from_iterator(&floats).map_err(|e| format!("io: {e}"))?,
                true,
            )),
        ))
    }
}

impl<T, J, VertexTypes, const V: usize, const R: usize, const S: usize, Mode, Kind> IO
    for BaseEdge<ManifoldW<T>, <T as LieTrait>::JacobianT, V, J, VertexTypes, Mode, Kind>
where
    VertexTypes: VertexTuple + VertexArity<V>,
    T: LieTrait<ManifoldT = OMatrixf<f64, S, S>, JacobianT = OMatrixf<f64, R, R>> + Copy,
    ManifoldW<T>: Iter,
    T::TangentT: std::fmt::Display,
    Mode: crate::edges::edge::JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    J: Copy + JacobianTuple + JacobianArity<V>,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), String> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().ok_or_else(|| "io: missing tag".to_string())?;
        let mut vertices_vec = Vec::with_capacity(V);
        for _ in 0..V {
            let v = c
                .next()
                .ok_or_else(|| "io: missing vertex id".to_string())?
                .parse::<usize>()
                .map_err(|e| format!("io: bad vertex id: {e}"))?;
            vertices_vec.push(v);
        }
        let vertices: [usize; V] = vertices_vec
            .try_into()
            .map_err(|_| "io: wrong vertex count".to_string())?;

        let mut meas_f = Vec::with_capacity(T::USIZE);
        for _ in 0..T::USIZE {
            let tok = c.next().ok_or_else(|| "io: missing value".to_string())?;
            let v = parse_f64(tok)?;
            meas_f.push(v);
        }
        let liemeas = ManifoldW::<T>::try_from_iterator(&meas_f).map_err(|e| format!("io: {e}"))?;

        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let mut info_f = Vec::with_capacity(info_size);
        for _ in 0..info_size {
            let tok = c
                .next()
                .ok_or_else(|| "io: missing info value".to_string())?;
            let v = parse_f64(tok)?;
            info_f.push(v);
        }

        let mut info = T::JacobianT::zeros();
        let mut it = info_f.into_iter();
        for i in 0..T::OSIZE {
            for j in i..T::OSIZE {
                let local = it
                    .next()
                    .ok_or_else(|| "io: missing info value".to_string())?;
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        Ok((1, Box::<Self>::new(Self::new(liemeas, vertices, info))))
    }
}

impl IO for PointCam3dEdgeAnalytic {
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
        // Format: TAG VERTEX_IDS... MEAS_PARAMS... INFO_PARAMS...
        // Vertices
        // let vertex_part = self
        //     .vertices()
        //     .iter()
        //     .map(|v| v.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Measurement parameters
        // let meas_part = self
        //     .measurement()
        //     .to_vector()
        //     .iter()
        //     .map(|p| p.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Information matrix (upper triangular part)
        // let info = self.information();
        // let info_size = 3; // For SE2, it's 2x2 matrix, upper triangular has 3 elements
        // let mut info_part = Vec::with_capacity(info_size);
        // for i in 0..2 {
        //     for j in i..2 {
        //         info_part.push(info[(i, j)].to_string());
        //     }
        // }
        //
        // format!(
        //     "{} {} {} {}",
        //     Self::tag(),
        //     vertex_part,
        //     meas_part,
        //     info_part.join(" ")
        // )
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), String> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().ok_or_else(|| "io: missing tag".to_string())?;

        let mut vertices_vec = Vec::with_capacity(2);
        for _ in 0..2 {
            let v = c
                .next()
                .ok_or_else(|| "io: missing vertex id".to_string())?
                .parse::<usize>()
                .map_err(|e| format!("io: bad vertex id: {e}"))?;
            vertices_vec.push(v);
        }
        let vertices: [usize; 2] = vertices_vec
            .try_into()
            .map_err(|_| "io: wrong vertex count".to_string())?;

        let mut meas_f = Vec::with_capacity(2);
        for _ in 0..2 {
            let tok = c.next().ok_or_else(|| "io: missing value".to_string())?;
            let v = parse_f64(tok)?;
            meas_f.push(v);
        }
        let liemeas = PointW::<SE2>::try_from_iterator(&meas_f).map_err(|e| format!("io: {e}"))?;

        let mut info_f = Vec::with_capacity(3);
        for _ in 0..3 {
            let tok = c
                .next()
                .ok_or_else(|| "io: missing info value".to_string())?;
            let v = parse_f64(tok)?;
            info_f.push(v);
        }

        let mut info = CamInfo::zeros();
        let mut it = info_f.into_iter();
        for i in 0..2 {
            for j in i..2 {
                let local = it
                    .next()
                    .ok_or_else(|| "io: missing info value".to_string())?;
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        Ok((1, Box::<Self>::new(Self::new(liemeas, vertices, info))))
    }
}

impl IO for CamVertex {
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(s: &str) -> Result<(usize, Box<Self>), String> {
        let mut c = s.split_whitespace();

        c.next().ok_or_else(|| "io: missing tag".to_string())?;

        let id = c
            .next()
            .ok_or_else(|| "io: missing id".to_string())?
            .parse::<usize>()
            .map_err(|e| format!("io: bad id: {e}"))?;

        let mut data_floats = Vec::with_capacity(7);
        for _ in 0..7 {
            let val = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;
            data_floats.push(val);
        }

        let fx = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;
        let fy = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;
        let cx = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;
        let cy = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;
        let baseline = parse_f64(c.next().ok_or_else(|| "io: missing field".to_string())?)?;

        let intrinsics = CameraIntrinsics {
            fx,
            fy,
            cx,
            cy,
            baseline,
        };

        let manifold_data =
            ManifoldW::<SE3>::try_from_iterator(&data_floats).map_err(|e| format!("io: {e}"))?;
        let vertex = CamVertex::new_with_storage(manifold_data, false, intrinsics);
        Ok((id, Box::new(vertex)))
    }
}

#[cfg(test)]
mod tests {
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
    fn try_parse_to_solver_reports_unknown_tag() {
        let path = std::env::temp_dir().join("rsophus_bad_graph.g2o");
        std::fs::write(&path, "BADTAG 1 2 3\n").unwrap();
        let res = try_parse_to_solver(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);
        let err = match res {
            Ok(_) => panic!("expected parse error"),
            Err(err) => err,
        };
        match err {
            IoParseError::Parse { message, .. } => {
                assert!(message.contains("unknown tag") || message.contains("BADTAG"))
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}
