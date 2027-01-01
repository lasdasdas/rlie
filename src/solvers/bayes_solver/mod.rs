//! Bayes-tree internals: clique elimination, separator factors, and the
//! incremental solver driver. Depends on `graph` but never on `sparse`.

// Targeted allow: crate-internal visibility is intentional.
#![allow(clippy::redundant_pub_crate)]

pub(crate) mod error;
pub(crate) mod separator;
pub(crate) mod solver;
pub(crate) mod tree;

pub use solver::{BayesSolver, BayesSolverConfig, BayesSolverError};
