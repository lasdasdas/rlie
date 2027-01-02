#![allow(dead_code)]

use std::path::PathBuf;

use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
use rlie::solvers::sparse_solver::SparseSolver;

#[path = "gauge.rs"]
mod gauge;

pub fn load_pinned_dataset(name: &str) -> Graph {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join("g2o")
        .join(name);
    gauge::load_pinned_g2o(&path).unwrap()
}

pub fn standard_lm_opts(max_iter: usize) -> LMOpts {
    LMOpts {
        max_iter,
        ..LMOpts::default()
    }
}

/// Builds a sparse solver for `graph` and runs LM to convergence or `max_iter`.
pub fn run_sparse_lm(graph: &mut Graph, max_iter: usize) -> SolveResult {
    let mut solver = SparseSolver::new(graph).unwrap();
    <SparseSolver<'_> as SolverTraits<LM>>::solve(&mut solver, standard_lm_opts(max_iter)).unwrap()
}
