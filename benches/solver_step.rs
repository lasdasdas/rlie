use criterion::{Criterion, criterion_group, criterion_main};

use rlie::solvers::graph::Graph;

#[path = "common/mod.rs"]
mod common;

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
    let base = build_se2_chain(50);
    c.bench_function("sparse_lm_se2_chain_50", |b| {
        common::bench_sparse_lm_batched(b, &base, 10);
    });
}

criterion_group!(benches, bench_sparse_lm);
criterion_main!(benches);
