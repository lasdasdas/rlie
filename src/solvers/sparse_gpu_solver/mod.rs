//! GPU sparse solver (cuDSS backend). Feature-gated.

#![allow(clippy::redundant_pub_crate)]

pub(crate) mod assembly;
pub(crate) mod error;
pub(crate) mod solver;
pub(crate) mod workspace;

pub use error::SparseGpuSolverError;
pub use solver::SparseGpuSolver;

/// Preloads the CUDA driver/runtime and cuDSS dynamic libraries.
///
/// # Errors
///
/// Returns [`SparseGpuSolverError::RuntimeUnavailable`] if the CUDA or cuDSS
/// shared libraries cannot be loaded.
pub fn preload() -> Result<(), SparseGpuSolverError> {
    workspace::preload_runtime()
}
