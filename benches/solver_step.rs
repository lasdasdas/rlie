use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
use rlie::solvers::sparse_solver::SparseSolver;

mod se2_chain_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, solvers, vertices};
    }
}

#[path = "../tests/support/se2_chain.rs"]
mod se2_chain_support;

fn build_se2_chain(n: usize) -> Graph {
    let mut opts = se2_chain_support::Se2ChainOptions::new(n);
    opts.init_noise = Some([0.2, -0.1, 0.15]);
    opts.loop_closure = Some(se2_chain_support::Se2LoopClosure { info_scale: 10.0 });
    se2_chain_support::build_se2_chain_graph(opts)
}

fn bench_sparse_lm(c: &mut Criterion) {
    c.bench_function("sparse_lm_se2_chain_50", |b| {
        b.iter(|| {
            let mut graph = build_se2_chain(50);
            let mut solver = SparseSolver::new(&mut graph).unwrap();
            let res: SolveResult = <SparseSolver as SolverTraits<LM>>::solve(
                &mut solver,
                LMOpts {
                    max_iter: 10,
                    ..LMOpts::default()
                },
            )
            .unwrap();
            let _ = black_box(res.chi);
        });
    });
}

criterion_group!(benches, bench_sparse_lm);
criterion_main!(benches);
