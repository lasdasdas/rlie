#![allow(dead_code)]

use core::f64;
use std::collections::HashSet;

use rand::Rng;
use rand_distr::{Distribution, Normal};

use crate::edges::binary_lie_between::BinaryLieEdgeBetween;
use crate::edges::pt_lie::*;
use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait, TangentW};
use crate::lie_types::se2::SE2;
use crate::solvers::bayes_solver::BayesSolver;
use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{GN, GNOpts, LM, SolverTraits, SolverTraitsInterface};
use crate::solvers::sparse_solver::SparseSolver;
use std::cell::RefCell;
use std::rc::Rc;

fn add_noise(rng: &mut rand::rngs::StdRng) -> ManifoldW<SE2> {
    TangentW::<SE2>::na_new([
        rng.random_range(-0.01..0.01),
        rng.random_range(-0.01..0.01),
        rng.random_range(-0.01..0.01),
    ])
    .eexp()
}

#[test]
fn test_incremental_steps() {
    let mut sim: RobotSimInc<SE2> = RobotSimInc::new();

    for _ in 0..10 {
        let result = sim.step();
        let vertices: Vec<_> = result.new_vertices;
        let edges: Vec<_> = result.new_edges.into_iter().map(|(_, e)| e).collect();
        let mut bayes_solver = BayesSolver::new(sim.graph());
        bayes_solver.update(vertices, edges);
    }

    <BayesSolver as SolverTraits<GN>>::solve(
        &mut sim.graph(),
        GNOpts {
            max_iter: 50,
            chi2_tol: 1e-10,
            ..GNOpts::default()
        },
    );

    let final_chi2 = sim.graph().borrow().get_chi2();
    println!("Final chi2 after incremental: {}", final_chi2);

    // Save incremental result BEFORE restoring edges
    let graph_incremental = sim.graph().borrow().clone();

    // Create a fresh graph with ONLY original edges and CURRENT vertices for SparseSolver
    let mut graph_for_sparse = Graph::default();
    for (id, v) in sim.graph().borrow().vertices.iter() {
        graph_for_sparse.add_vertex_i(*id, v.clone());
    }
    for (id, e) in sim.graph().borrow().edges.iter() {
        graph_for_sparse.add_edge_i(*id, e.clone_as_box_edge());
    }
    graph_for_sparse
        .vertices
        .get_mut(&gauge_min)
        .unwrap()
        .optimizable(false);

    let sparse_res = <SparseSolver as SolverTraits<LM>>::solve_default(&mut graph_for_sparse);
    println!("Sparse solver chi2: {}", sparse_res.chi);
}
