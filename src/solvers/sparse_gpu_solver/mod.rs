//! GPU sparse solver (cuDSS backend). Feature-gated.

#![allow(clippy::redundant_pub_crate)]

pub(crate) mod assembly;
pub(crate) mod error;
pub(crate) mod solver;
pub(crate) mod workspace;

pub use error::SparseGpuSolverError;
pub use solver::SparseGpuSolver;

/// Preloads the CUDA/cuDSS libraries and initializes the process-wide CUDA
/// context.
///
/// Does not inspect the graph or allocate solver workspaces.
///
/// # Errors
///
/// Returns [`SparseGpuSolverError::RuntimeUnavailable`] if the CUDA or cuDSS
/// shared libraries cannot be loaded or the CUDA context cannot be created.
pub fn preload() -> Result<(), SparseGpuSolverError> {
    workspace::preload()
}
