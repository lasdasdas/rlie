use crate::edges::edge::EdgeError;
use crate::edges::vertex_tuple::VertexTupleError;
use crate::solvers::solver_traits::OptValidationError;

/// Error returned when a [`Graph`](super::Graph) insertion or structural validation fails.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphError {
    /// A vertex with this id already exists.
    DuplicateVertex { id: usize },
    /// An edge with this id already exists.
    DuplicateEdge { id: usize },
    /// The edge's declared vertex count disagrees with its vertex list.
    EdgeVertexCount {
        edge: usize,
        expected: usize,
        actual: usize,
    },
    /// The edge references a vertex id that is not in the graph.
    MissingVertex {
        edge: usize,
        slot: usize,
        vertex: usize,
    },
    /// The vertex stored at the edge slot has an unexpected concrete type.
    VertexTypeMismatch {
        edge: usize,
        slot: usize,
        vertex: usize,
        expected: &'static str,
        actual: &'static str,
    },
    /// A vertex id maps to an unexpected concrete payload type.
    VertexPayloadTypeMismatch {
        id: usize,
        expected: &'static str,
        actual: &'static str,
    },
    /// A vector/state length did not match the expected dimension.
    DimensionMismatch { expected: usize, actual: usize },
    /// A raw vertex/edge id would overflow `usize`.
    IdOverflow { id: usize },
    /// A requested vertex id does not exist.
    UnknownVertex { id: usize },
    /// A requested edge id does not exist.
    UnknownEdge { id: usize },
    /// An edge evaluated with vertices that do not match its typed tuple.
    EdgeVertexTuple {
        edge: usize,
        source: VertexTupleError,
    },
    /// An edge failed structural/state validation during evaluation.
    EdgeEvaluation { edge: usize, source: EdgeError },
    /// A non-finite numerical value was produced during evaluation.
    NonFinite { message: String },
    /// Numerical factorization failed (e.g. rank-deficient/indefinite/NaN-contaminated system).
    FactorizationFailed { message: String },
    /// An internal graph or solver invariant was violated.
    Invariant { message: String },
    /// Solver options were invalid.
    InvalidOptions { source: OptValidationError },
}

impl GraphError {
    /// Returns `true` when this is a numerical factorization failure.
    #[must_use]
    pub const fn is_factorization_failed(&self) -> bool {
        matches!(self, Self::FactorizationFailed { .. })
    }

    pub(crate) const fn from_edge_error(edge: usize, err: EdgeError) -> Self {
        match err {
            EdgeError::VertexTuple(source) => Self::EdgeVertexTuple { edge, source },
            other => Self::EdgeEvaluation {
                edge,
                source: other,
            },
        }
    }
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateVertex { id } => write!(f, "vertex id {id} is already present"),
            Self::DuplicateEdge { id } => write!(f, "edge id {id} is already present"),
            Self::EdgeVertexCount {
                edge,
                expected,
                actual,
            } => write!(
                f,
                "edge {edge} declares {expected} vertices but its vertex list has length {actual}"
            ),
            Self::MissingVertex { edge, slot, vertex } => write!(
                f,
                "edge {edge} vertex slot {slot} references missing vertex {vertex}"
            ),
            Self::VertexTypeMismatch {
                edge,
                slot,
                vertex,
                expected,
                actual,
            } => write!(
                f,
                "edge {edge} vertex slot {slot} (id {vertex}) has type {actual}, expected {expected}"
            ),
            Self::VertexPayloadTypeMismatch {
                id,
                expected,
                actual,
            } => write!(f, "vertex id {id} has type {actual}, expected {expected}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "dimension mismatch: expected {expected}, got {actual}")
            }
            Self::IdOverflow { id } => write!(f, "id {id} would overflow usize"),
            Self::UnknownVertex { id } => write!(f, "vertex id {id} does not exist"),
            Self::UnknownEdge { id } => write!(f, "edge id {id} does not exist"),
            Self::EdgeVertexTuple { edge, source } => {
                write!(f, "edge {edge} vertex tuple mismatch: {source}")
            }
            Self::EdgeEvaluation { edge, source } => {
                write!(f, "edge {edge} evaluation failed: {source}")
            }
            Self::NonFinite { message } => write!(f, "non-finite value: {message}"),
            Self::FactorizationFailed { message } => {
                write!(f, "factorization failed: {message}")
            }
            Self::Invariant { message } => write!(f, "internal invariant violated: {message}"),
            Self::InvalidOptions { source } => write!(f, "invalid solver options: {source}"),
        }
    }
}

impl std::error::Error for GraphError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::EdgeVertexTuple { source, .. } => Some(source),
            Self::EdgeEvaluation { source, .. } => Some(source),
            Self::InvalidOptions { source } => Some(source),
            Self::DuplicateVertex { .. }
            | Self::DuplicateEdge { .. }
            | Self::EdgeVertexCount { .. }
            | Self::MissingVertex { .. }
            | Self::VertexTypeMismatch { .. }
            | Self::VertexPayloadTypeMismatch { .. }
            | Self::DimensionMismatch { .. }
            | Self::IdOverflow { .. }
            | Self::UnknownVertex { .. }
            | Self::UnknownEdge { .. }
            | Self::NonFinite { .. }
            | Self::FactorizationFailed { .. }
            | Self::Invariant { .. } => None,
        }
    }
}

impl From<OptValidationError> for GraphError {
    fn from(value: OptValidationError) -> Self {
        Self::InvalidOptions { source: value }
    }
}
