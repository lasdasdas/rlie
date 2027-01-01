//! External-API tests for `SparseSolver::with_ordering`, the public `Ordering`
//! type, and ordering invariants across several g2o datasets.

use rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use rlie::io::parse_to_solver;
use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::lie::{LieTrait, TangentW};
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
use rlie::solvers::sparse_solver::{Ordering, SparseSolver};
use rlie::vertices::vertex::SE2Vertex;

const ORDERINGS: [Ordering; 6] = [
    Ordering::Auto,
    Ordering::Amd,
    Ordering::Metis,
    Ordering::BlockMetis,
    Ordering::BlockAmd,
    Ordering::BlockColamd,
];

fn chain_graph() -> Graph {
    let mut graph = Graph::default();
    let v0 = graph
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            false,
        ))
        .unwrap();
    let v1 = graph
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([0.9, 0.1, -0.05]).eexp(),
            true,
        ))
        .unwrap();
    let v2 = graph
        .add_vertex(SE2Vertex::new(
            TangentW::<SE2>::na_new([1.9, -0.1, 0.05]).eexp(),
            true,
        ))
        .unwrap();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    graph
        .add_edge(
            BetweenSE2EdgeAnalytic::try_new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                (v0, v1),
                info,
            )
            .unwrap(),
        )
        .unwrap();
    graph
        .add_edge(
            BetweenSE2EdgeAnalytic::try_new(
                TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                (v1, v2),
                info,
            )
            .unwrap(),
        )
        .unwrap();
    graph
}

fn pin_gauge(graph: &mut Graph) {
    let gauge_min = graph.vertices().map(|(id, _)| id).min().unwrap();
    graph.vertex_mut(gauge_min).unwrap().optimizable(false);
}

fn load_pinned_g2o(path: &str) -> Graph {
    let mut graph = parse_to_solver(path).unwrap();
    pin_gauge(&mut graph);
    graph
}

fn solve_with_ordering(base: &Graph, ordering: Ordering, opts: LMOpts) -> (SolveResult, Graph) {
    let mut graph = base.clone();
    let mut solver = SparseSolver::with_ordering(&mut graph, ordering).unwrap();
    let result = <SparseSolver<'_> as SolverTraits<LM>>::solve(&mut solver, opts).unwrap();
    (result, graph)
}

fn assert_results_agree(dataset: &str, results: &[(Ordering, SolveResult)]) {
    let (_, reference) = &results[0];
    for (ordering, result) in results.iter().skip(1) {
        let chi_scale = reference.chi.abs().max(1.0);
        let err_scale = reference.err.abs().max(1.0);
        assert!(
            (result.chi - reference.chi).abs() <= 1e-6 * chi_scale,
            "{dataset}: {ordering:?} chi {} differs from Amd chi {}",
            result.chi,
            reference.chi
        );
        assert!(
            (result.err - reference.err).abs() <= 1e-6 * err_scale,
            "{dataset}: {ordering:?} err {} differs from Amd err {}",
            result.err,
            reference.err
        );
        assert!(
            result.chi.is_finite() && result.err.is_finite(),
            "{dataset}: {ordering:?} produced non-finite result"
        );
    }
}

#[test]
fn with_ordering_accepts_public_ordering_variants() {
    assert_ne!(Ordering::Auto, Ordering::Amd);
    assert_ne!(Ordering::Auto, Ordering::Metis);
    assert_ne!(Ordering::Amd, Ordering::Metis);
    assert_ne!(Ordering::BlockMetis, Ordering::Metis);
    assert_ne!(Ordering::BlockAmd, Ordering::BlockMetis);
    assert_ne!(Ordering::BlockAmd, Ordering::Amd);
    assert_ne!(Ordering::BlockColamd, Ordering::BlockAmd);
    assert_ne!(Ordering::BlockColamd, Ordering::BlockMetis);
    assert_ne!(Ordering::BlockColamd, Ordering::Amd);
    assert_ne!(Ordering::BlockColamd, Ordering::Metis);

    for ordering in ORDERINGS {
        let mut graph = chain_graph();
        let initial_chi2 = graph.chi2().unwrap();
        assert!(initial_chi2 > 1e-6);

        let mut solver = SparseSolver::with_ordering(&mut graph, ordering).unwrap();
        let result = <SparseSolver<'_> as SolverTraits<LM>>::solve_default(&mut solver).unwrap();
        assert!(
            result.chi < 1e-6,
            "ordering {ordering:?}: chi = {}",
            result.chi
        );
        assert!(graph.chi2().unwrap() < initial_chi2);
    }
}

#[test]
fn orderings_agree_on_small_g2o_datasets() {
    let datasets = [
        "./testdata/g2o/tinyGrid3D.g2o",
        "./testdata/g2o/smallGrid3D.g2o",
        "./testdata/g2o/sphere_simple.g2o",
        "./testdata/g2o/MIT_simple3.g2o",
    ];
    let opts = LMOpts {
        max_iter: 10,
        ..LMOpts::default()
    };
    for dataset in datasets {
        let base = load_pinned_g2o(dataset);
        let initial = base.chi2().unwrap();
        let results: Vec<(Ordering, SolveResult)> = ORDERINGS
            .into_iter()
            .map(|ordering| {
                let (result, graph) = solve_with_ordering(&base, ordering, opts.clone());
                assert!(
                    result.chi.is_finite() && result.chi <= initial + 1e-9,
                    "{dataset}: {ordering:?} did not improve chi ({initial} -> {})",
                    result.chi
                );
                assert!(graph.chi2().unwrap().is_finite());
                (ordering, result)
            })
            .collect();
        assert_results_agree(dataset, &results);
    }
}

#[test]
fn block_metis_matches_scalar_orderings_on_larger_g2o_datasets() {
    // Representative SE3 and SE2 graphs from testdata. A fixed small iteration
    // budget keeps this integration test quick while still exercising symbolic
    // ordering, numeric factorization, and solve on real graph topologies.
    let datasets = [
        "./testdata/g2o/sphere2500.g2o",
        "./testdata/g2o/M3500_1.g2o",
        "./testdata/g2o/Grid1000_1.g2o",
        "./testdata/g2o/MIT.g2o",
    ];
    for dataset in datasets {
        let base = load_pinned_g2o(dataset);
        let initial = base.chi2().unwrap();
        let opts = LMOpts {
            max_iter: 1,
            grad_tol: 0.0,
            chi2_tol: 0.0,
            step_tol: 0.0,
            ..LMOpts::default()
        };
        let results: Vec<(Ordering, SolveResult)> = ORDERINGS
            .into_iter()
            .map(|ordering| {
                let (result, graph) = solve_with_ordering(&base, ordering, opts.clone());
                assert!(
                    result.chi.is_finite(),
                    "{dataset}: {ordering:?} produced non-finite chi"
                );
                assert!(
                    result.chi <= initial + 1e-6,
                    "{dataset}: {ordering:?} increased chi ({initial} -> {})",
                    result.chi
                );
                assert!(graph.chi2().unwrap().is_finite());
                (ordering, result)
            })
            .collect();
        assert_results_agree(dataset, &results);
    }
}
