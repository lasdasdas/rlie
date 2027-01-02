#[path = "../support/alloc_count.rs"]
mod alloc_count;

#[global_allocator]
static A: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

use std::sync::atomic::Ordering;

use alloc_count::ALLOC_CALLS;
use rlie::solvers::graph::Graph;

mod se2_chain_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, solvers, vertices};
    }
}

#[path = "../support/se2_chain.rs"]
mod se2_chain_support;

fn build_chain(n: usize) -> Graph {
    let mut opts = se2_chain_support::Se2ChainOptions::new(n);
    opts.pose_mode = se2_chain_support::Se2PoseMode::IndexFormula;
    opts.measurement = se2_chain_support::Se2MeasurementMode::Identity;
    se2_chain_support::build_se2_chain_graph(opts)
}

#[test]
fn graph_chi2_has_no_per_edge_heap_allocations() {
    let small = build_chain(8);
    let large = build_chain(256);

    // Warm up any one-time lazy state, then measure each chi2 call.
    let _ = small.chi2().unwrap();
    let _ = large.chi2().unwrap();

    ALLOC_CALLS.store(0, Ordering::Relaxed);
    let small_chi2 = small.chi2().unwrap();
    let small_calls = ALLOC_CALLS.load(Ordering::Relaxed);

    ALLOC_CALLS.store(0, Ordering::Relaxed);
    let large_chi2 = large.chi2().unwrap();
    let large_calls = ALLOC_CALLS.load(Ordering::Relaxed);

    assert!(small_chi2.is_finite());
    assert!(large_chi2.is_finite());
    // One reusable vertex-ref scratch vector, independent of edge count.
    assert!(
        large_calls <= small_calls.max(1) + 1,
        "chi2 allocations grew with edge count: small={small_calls}, large={large_calls}"
    );
    assert!(
        large_calls <= 2,
        "chi2 should not allocate per edge: large_calls={large_calls}"
    );
}
