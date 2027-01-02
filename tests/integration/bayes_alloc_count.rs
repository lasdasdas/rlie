#[path = "../support/alloc_count.rs"]
mod alloc_count;

#[global_allocator]
static A: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

use alloc_count::{reset, snapshot};
use rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::solvers::bayes_solver::{BayesSolver, BayesSolverConfig};
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::LMOpts;
use rlie::vertices::vertex::{LieVertex, VertexId};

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
