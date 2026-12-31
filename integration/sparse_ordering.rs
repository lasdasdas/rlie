//! External-API test for `SparseSolver::with_ordering` and the public `Ordering` type.

use rsophus::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
use rsophus::lie_types::lie::{LieTrait, TangentW};
use rsophus::lie_types::se2::SE2;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{LM, SolverTraits};
use rsophus::solvers::sparse_solver::{Ordering, SparseSolver};
use rsophus::vertices::vertex::SE2Vertex;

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

#[test]
fn with_ordering_accepts_public_ordering_variants() {
    assert_ne!(Ordering::Amd, Ordering::Metis);
    assert_ne!(Ordering::AutoSelect, Ordering::Amd);

    for ordering in [Ordering::Amd, Ordering::Metis, Ordering::AutoSelect] {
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
