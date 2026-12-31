use crate::solvers::graph::GraphError;
use crate::solvers::solver_traits::OptValidationError;

/// Error raised while validating or building a [`SparseSolver`](super::solver::SparseSolver).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseSolverError {
    /// Graph structure is invalid (missing/mistyped/duplicate/arity mismatch).
    Graph(GraphError),
    /// `SparseSolver` can only assemble ordinary nonlinear factors, not linear
    /// factors that carry already-linearized information.
    UnsupportedFactorKind { edge: usize },
    /// An edge references a vertex that has no entry in the graph vertex map.
    MissingVertexMap {
        edge: usize,
        slot: usize,
        vertex: usize,
    },
    /// A factor id referenced by graph layout was missing.
    MissingFactor { edge: usize },
    /// A Jacobian block does not fit in the graph's vertex layout.
    Topology {
        edge: usize,
        slot: usize,
        vertex: usize,
        offset: usize,
        dof: usize,
        vertex_acc: usize,
    },
    /// An edge failed structural/state validation during evaluation.
    EdgeEvaluation {
        edge: usize,
        source: crate::edges::edge::EdgeError,
    },
    /// Sparse linear system factorization failed (e.g. rank-deficient/indefinite/NaN-contaminated Hessian).
    FactorizationFailed { message: String },
    /// Internal solver/workspace invariant was violated.
    Invariant { message: String },
    /// Solver options were invalid.
    InvalidOptions { source: OptValidationError },
}

impl std::fmt::Display for SparseSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "invalid graph: {err}"),
            Self::UnsupportedFactorKind { edge } => write!(
                f,
                "edge {edge} is a linear factor: solve the graph with BayesSolver instead"
            ),
            Self::MissingVertexMap { edge, slot, vertex } => write!(
                f,
                "edge {edge} vertex slot {slot} references vertex {vertex}, which is missing from the vertex map"
            ),
            Self::MissingFactor { edge } => write!(f, "factor id {edge} is missing from graph"),
            Self::Topology {
                edge,
                slot,
                vertex,
                offset,
                dof,
                vertex_acc,
            } => write!(
                f,
                "edge {edge} vertex slot {slot} (id {vertex}) has offset {offset} and dof {dof}, which exceeds graph vertex layout size {vertex_acc}"
            ),
            Self::EdgeEvaluation { edge, source } => {
                write!(f, "edge {edge} evaluation failed: {source}")
            }
            Self::FactorizationFailed { message } => {
                write!(f, "sparse factorization failed: {message}")
            }
            Self::Invariant { message } => {
                write!(f, "sparse solver invariant violated: {message}")
            }
            Self::InvalidOptions { source } => {
                write!(f, "invalid solver options: {source}")
            }
        }
    }
}

impl std::error::Error for SparseSolverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(err) => Some(err),
            Self::EdgeEvaluation { source, .. } => Some(source),
            Self::InvalidOptions { source } => Some(source),
            Self::UnsupportedFactorKind { .. }
            | Self::MissingVertexMap { .. }
            | Self::MissingFactor { .. }
            | Self::Topology { .. }
            | Self::FactorizationFailed { .. }
            | Self::Invariant { .. } => None,
        }
    }
}

impl From<GraphError> for SparseSolverError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

impl From<OptValidationError> for SparseSolverError {
    fn from(value: OptValidationError) -> Self {
        Self::InvalidOptions { source: value }
    }
}
