use crate::solvers::graph::GraphError;
use crate::solvers::solver_traits::OptValidationError;
use crate::solvers::sparse_solver::solver::SparseSolverError;

/// Error raised by [`BayesSolver`](super::solver::BayesSolver).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BayesSolverError {
    /// Canonical graph, evaluation, factorization, invariant, or options error.
    Graph(GraphError),
    /// Sparse solver error (from delegated dogleg solve).
    Sparse(SparseSolverError),
}

impl BayesSolverError {
    /// Returns `true` when this is a numerical factorization failure.
    #[must_use]
    pub const fn is_factorization_failed(&self) -> bool {
        match self {
            Self::Graph(err) => err.is_factorization_failed(),
            Self::Sparse(err) => err.is_factorization_failed(),
        }
    }
}

impl std::fmt::Display for BayesSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "bayes solver graph error: {err}"),
            Self::Sparse(err) => write!(f, "bayes solver delegated sparse error: {err}"),
        }
    }
}

impl std::error::Error for BayesSolverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Graph(err) => Some(err),
            Self::Sparse(err) => Some(err),
        }
    }
}

impl From<GraphError> for BayesSolverError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

impl From<SparseSolverError> for BayesSolverError {
    fn from(value: SparseSolverError) -> Self {
        Self::Sparse(value)
    }
}

impl From<OptValidationError> for BayesSolverError {
    fn from(value: OptValidationError) -> Self {
        Self::Graph(value.into())
    }
}
