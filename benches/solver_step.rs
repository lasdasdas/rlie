use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};

use rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use rlie::lie_types::matrix::SqMatrixTrait;
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
use rlie::solvers::sparse_solver::SparseSolver;
use rlie::vertices::vertex::{LieVertex, VertexId};

fn build_se2_chain(n: usize) -> Graph {
    let mut g = Graph::default();
    let mut truth = Vec::with_capacity(n);
    let mut p = ManifoldW::<SE2>::identity();
    truth.push(p);
    for _ in 1..n {
        p *= TangentW::<SE2>::na_new([1.0, 0.1, 0.05]).eexp();
        truth.push(p);
    }

    g.insert_vertex(
        VertexId::<LieVertex<SE2>>::from_raw(0),
        Box::new(LieVertex::<SE2>::new(truth[0], false)),
    )
    .unwrap();
    for (i, t) in truth.iter().enumerate().take(n).skip(1) {
        let noisy = *t * TangentW::<SE2>::na_new([0.2, -0.1, 0.15]).eexp();
        g.insert_vertex(
            VertexId::<LieVertex<SE2>>::from_raw(i),
            Box::new(LieVertex::<SE2>::new(noisy, true)),
        )
        .unwrap();
    }

    let info = <SE2 as LieTrait>::JacobianT::identity();
    for i in 1..n {
        let meas = truth[i - 1].inverse() * truth[i];
        g.add_edge(BetweenSE2EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
            .unwrap();
    }
    // loop closure
    let loop_meas = truth[0].inverse() * truth[n - 1];
    g.add_edge(BetweenSE2EdgeAnalytic::try_new_raw(loop_meas, [0, n - 1], info * 10.0).unwrap())
        .unwrap();
    g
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
