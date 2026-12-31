use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct CountingAlloc;
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static CURRENT_BYTES: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            let bytes = layout.size();
            ALLOC_BYTES.fetch_add(bytes, Ordering::Relaxed);
            let cur = CURRENT_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
            let mut peak = PEAK_BYTES.load(Ordering::Relaxed);
            while cur > peak {
                match PEAK_BYTES.compare_exchange_weak(
                    peak,
                    cur,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(p) => peak = p,
                }
            }
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        CURRENT_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            if new_size >= layout.size() {
                let diff = new_size - layout.size();
                ALLOC_BYTES.fetch_add(diff, Ordering::Relaxed);
                let cur = CURRENT_BYTES.fetch_add(diff, Ordering::Relaxed) + diff;
                let mut peak = PEAK_BYTES.load(Ordering::Relaxed);
                while cur > peak {
                    match PEAK_BYTES.compare_exchange_weak(
                        peak,
                        cur,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(p) => peak = p,
                    }
                }
            } else {
                CURRENT_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}
#[global_allocator]
static A: CountingAlloc = CountingAlloc;

use rsophus::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rsophus::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use rsophus::lie_types::matrix::SqMatrixTrait;
use rsophus::lie_types::se2::SE2;
use rsophus::solvers::bayes_solver::{BayesSolver, BayesSolverConfig};
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::LMOpts;
use rsophus::vertices::vertex::{LieVertex, VertexId};

fn reset() {
    ALLOC_CALLS.store(0, Ordering::Relaxed);
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    PEAK_BYTES.store(0, Ordering::Relaxed);
    CURRENT_BYTES.store(0, Ordering::Relaxed);
}
fn snapshot() -> (usize, usize, usize) {
    (
        ALLOC_CALLS.load(Ordering::Relaxed),
        ALLOC_BYTES.load(Ordering::Relaxed),
        PEAK_BYTES.load(Ordering::Relaxed),
    )
}

fn build_graph(n: usize) -> Graph {
    let mut graph = Graph::default();
    let mut truth = Vec::new();
    let mut p = ManifoldW::<SE2>::identity();
    truth.push(p);
    for _ in 1..n {
        p *= TangentW::<SE2>::na_new([1.0, 0.1, 0.05]).eexp();
        truth.push(p);
    }
    graph
        .insert_vertex(
            VertexId::<LieVertex<SE2>>::from_raw(0),
            Box::new(LieVertex::<SE2>::new(truth[0], false)),
        )
        .unwrap();
    for i in 1..n {
        let noisy = truth[i] * TangentW::<SE2>::na_new([0.2, -0.1, 0.15]).eexp();
        graph
            .insert_vertex(
                VertexId::<LieVertex<SE2>>::from_raw(i),
                Box::new(LieVertex::<SE2>::new(noisy, true)),
            )
            .unwrap();
    }
    let info = <SE2 as LieTrait>::JacobianT::identity();
    for i in 1..n {
        let meas = truth[i - 1].inverse() * truth[i];
        graph
            .add_edge(BetweenSE2EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
            .unwrap();
    }
    graph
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
