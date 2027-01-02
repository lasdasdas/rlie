#[path = "../support/alloc_count.rs"]
mod alloc_count;

#[global_allocator]
static A: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

use alloc_count::{reset, snapshot};
use rlie::solvers::bayes_solver::{BayesSolver, BayesSolverConfig};
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::LMOpts;

mod se2_chain_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, solvers, vertices};
    }
}

#[path = "../support/se2_chain.rs"]
mod se2_chain_support;

fn build_graph(n: usize) -> Graph {
    let mut opts = se2_chain_support::Se2ChainOptions::new(n);
    opts.init_noise = Some([0.2, -0.1, 0.15]);
    se2_chain_support::build_se2_chain_graph(opts)
}

#[test]
fn solve_lm_allocation_measurement() {
    let mut graph = build_graph(80);
    reset();
    let mut solver = BayesSolver::with_config(&mut graph, BayesSolverConfig::default()).unwrap();
    solver
        .solve_lm(LMOpts {
            max_iter: 10,
            ..LMOpts::default()
        })
        .unwrap();
    let (calls, bytes, peak) = snapshot();
    eprintln!("BAYES_LM_ALLOC_EVIDENCE calls={calls} bytes={bytes} peak_bytes={peak}");
    assert!(calls > 0);
}
