use crate::edges::edge::EdgeError;
use crate::solvers::graph::GraphError;
use crate::solvers::solver_traits::OptValidationError;

/// Error raised while validating or building a [`SparseSolver`](super::solver::SparseSolver).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SparseSolverError {
    /// Canonical graph, evaluation, factorization, invariant, or options error.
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
}

impl SparseSolverError {
    /// Returns `true` when this is a numerical factorization failure.
    #[must_use]
    pub const fn is_factorization_failed(&self) -> bool {
        matches!(self, Self::Graph(err) if err.is_factorization_failed())
    }

    pub(crate) fn invariant(message: impl Into<String>) -> Self {
        Self::Graph(GraphError::Invariant {
            message: message.into(),
        })
    }

    pub(crate) fn factorization_failed(message: impl Into<String>) -> Self {
        Self::Graph(GraphError::FactorizationFailed {
            message: message.into(),
        })
    }

    pub(crate) const fn from_edge_error(edge: usize, source: EdgeError) -> Self {
        Self::Graph(GraphError::from_edge_error(edge, source))
    }
}

impl std::fmt::Display for SparseSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "{err}"),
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
        }
    }
}

impl std::error::Error for SparseSolverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(err) => Some(err),
            Self::UnsupportedFactorKind { .. }
            | Self::MissingVertexMap { .. }
            | Self::MissingFactor { .. }
            | Self::Topology { .. } => None,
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
        Self::Graph(value.into())
    }
}
