//! Sparse solver internals: pure numeric workspace, graph-to-matrix assembly,
//! and the Gauss-Newton / Levenberg-Marquardt driver. Depends on `graph` and
//! `solver_traits` but never on `bayes`.

#![allow(clippy::redundant_pub_crate)]

pub(crate) mod assembly;
pub(crate) mod driver;
pub(crate) mod error;
pub(crate) mod solver;
pub(crate) mod workspace;

pub use solver::{SparseSolver, SparseSolverError};
pub use workspace::Ordering;
