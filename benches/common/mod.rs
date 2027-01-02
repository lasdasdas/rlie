use std::hint::black_box;

use criterion::{BatchSize, Bencher};
use rlie::solvers::graph::Graph;

#[path = "../../tests/support/solver_bench.rs"]
mod solver_bench;

#[allow(dead_code)]
pub fn load_pinned_dataset(name: &str) -> Graph {
    solver_bench::load_pinned_dataset(name)
}

/// Times a cloned-graph sparse LM solve. Graph cloning is untimed; solver setup
/// (symbolic ordering + workspace) and the solve are timed.
pub fn bench_sparse_lm_batched(b: &mut Bencher<'_>, base: &Graph, max_iter: usize) {
    b.iter_batched(
        || base.clone(),
        |mut graph| {
            black_box(solver_bench::run_sparse_lm(&mut graph, max_iter));
        },
        BatchSize::LargeInput,
    );
}
