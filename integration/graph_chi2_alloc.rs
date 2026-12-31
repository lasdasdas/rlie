use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static A: CountingAlloc = CountingAlloc;

use rsophus::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rsophus::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use rsophus::lie_types::matrix::SqMatrixTrait;
use rsophus::lie_types::se2::SE2;
use rsophus::solvers::graph::Graph;
use rsophus::vertices::vertex::{LieVertex, VertexId};

fn build_chain(n: usize) -> Graph {
    let mut graph = Graph::default();
    for i in 0..n {
        let pose = TangentW::<SE2>::na_new([i as f64, 0.1 * (i % 3) as f64, 0.02]).eexp();
        graph
            .insert_vertex(
                VertexId::<LieVertex<SE2>>::from_raw(i),
                Box::new(LieVertex::<SE2>::new(pose, i != 0)),
            )
            .unwrap();
    }
    let info = <SE2 as LieTrait>::JacobianT::identity();
    for i in 1..n {
        graph
            .add_edge(
                BetweenSE2EdgeAnalytic::try_new_raw(ManifoldW::<SE2>::identity(), [i - 1, i], info)
                    .unwrap(),
            )
            .unwrap();
    }
    graph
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
