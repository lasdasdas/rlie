use std::hint::black_box;
use std::path::PathBuf;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};

use rlie::io::parse_to_solver;
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
use rlie::solvers::sparse_solver::SparseSolver;

fn load_pinned_dataset(name: &str) -> Graph {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("testdata")
        .join("g2o")
        .join(name);
    let mut graph = parse_to_solver(&path).unwrap();
    let gauge_min = graph.vertices().map(|(id, _)| id).min().unwrap();
    graph.vertex_mut(gauge_min).unwrap().optimizable(false);
    graph
}

fn bench_mt_sparse_lm(c: &mut Criterion) {
    // Larger SE3 pose graphs. Graphs are cloned outside the timed region so the
    // measurement covers solver setup (symbolic ordering + workspace) and solve.
    let cases = [
        (
            "mt_sparse_lm_sphere_bignoise_se3",
            "sphere_bignoise_vertex3.g2o",
            3,
        ),
        ("mt_sparse_lm_torus3d_se3", "torus3D.g2o", 3),
        ("mt_sparse_lm_grid3d_se3", "grid3D.g2o", 1),
    ];
    let mut group = c.benchmark_group("mt_solver");
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(10);
    for (bench_name, dataset, max_iter) in cases {
        let base = load_pinned_dataset(dataset);
        group.bench_function(bench_name, |b| {
            b.iter_batched(
                || base.clone(),
                |mut graph| {
                    let mut solver = SparseSolver::new(&mut graph).unwrap();
                    let res: SolveResult = <SparseSolver as SolverTraits<LM>>::solve(
                        &mut solver,
                        LMOpts {
                            max_iter,
                            ..LMOpts::default()
                        },
                    )
                    .unwrap();
                    black_box(res.chi);
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_mt_sparse_lm);
criterion_main!(benches);
