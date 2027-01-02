use crate::solvers::graph::GraphError;
use crate::solvers::solver_traits::OptValidationError;
use crate::solvers::sparse_solver::SparseSolverError;
use crate::solvers::sparse_solver::driver::BatchSolverError;

/// Error raised by [`SparseGpuSolver`](super::solver::SparseGpuSolver).
#[derive(Debug)]
#[non_exhaustive]
pub enum SparseGpuSolverError {
    /// A sparse/graph/topology problem shared with the CPU sparse solver.
    Sparse(SparseSolverError),
    /// cuDSS reported an error.
    Cudss(singe_cudss::error::Error),
    /// CUDA reported an error.
    Cuda(singe_cuda::error::Error),
    /// The GPU runtime (CUDA/cuDSS) is unavailable on this system.
    RuntimeUnavailable { message: String },
}

impl SparseGpuSolverError {
    /// Returns `true` when this is a numerical factorization failure.
    #[must_use]
    pub const fn is_factorization_failed(&self) -> bool {
        matches!(self, Self::Sparse(err) if err.is_factorization_failed())
    }
}

impl std::fmt::Display for SparseGpuSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sparse(err) => write!(f, "{err}"),
            Self::Cudss(err) => write!(f, "cuDSS error: {err}"),
            Self::Cuda(err) => write!(f, "CUDA error: {err}"),
            Self::RuntimeUnavailable { message } => {
                write!(f, "GPU sparse solver runtime unavailable: {message}")
            }
        }
    }
}

impl std::error::Error for SparseGpuSolverError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sparse(err) => Some(err),
            Self::Cudss(err) => Some(err),
            Self::Cuda(err) => Some(err),
            Self::RuntimeUnavailable { .. } => None,
        }
    }
}

impl From<SparseSolverError> for SparseGpuSolverError {
    fn from(value: SparseSolverError) -> Self {
        Self::Sparse(value)
    }
}

impl From<GraphError> for SparseGpuSolverError {
    fn from(value: GraphError) -> Self {
        Self::Sparse(SparseSolverError::Graph(value))
    }
}

impl From<OptValidationError> for SparseGpuSolverError {
    fn from(value: OptValidationError) -> Self {
        Self::Sparse(value.into())
    }
}

impl From<singe_cudss::error::Error> for SparseGpuSolverError {
    fn from(value: singe_cudss::error::Error) -> Self {
        Self::Cudss(value)
    }
}

impl From<singe_cuda::error::Error> for SparseGpuSolverError {
    fn from(value: singe_cuda::error::Error) -> Self {
        Self::Cuda(value)
    }
}

impl BatchSolverError for SparseGpuSolverError {
    fn is_factorization_failed(&self) -> bool {
        matches!(self, Self::Sparse(err) if err.is_factorization_failed())
    }
}
