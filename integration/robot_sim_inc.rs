// Test fixture/driver; some fields/helpers are exercised indirectly.
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;

use rand::Rng;

use rsophus::edges::binary_lie_between::BetweenEdgeAnalytic;
use rsophus::edges::edge::EdgeTrait;
use rsophus::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use rsophus::lie_types::matrix::{FromDMatrix, SqMatrixTrait, ToDMatrix};
use rsophus::lie_types::se2::SE2;
#[cfg(test)]
use rsophus::solvers::bayes_solver::BayesSolver;
use rsophus::solvers::graph::Graph;
#[path = "robot_sim.rs"]
mod robot_sim;
use robot_sim::RandTangentProvider;
#[cfg(test)]
use rsophus::solvers::solver_traits::{GN, GNOpts, LM, SolverTraits};
#[cfg(test)]
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::{EdgeId, VertexId};
use rsophus::vertices::vertex::{LieVertex, VertexTrait};

fn add_noise(rng: &mut rand::rngs::StdRng) -> ManifoldW<SE2> {
    TangentW::<SE2>::na_new([
        rng.random_range(-0.01..0.01),
        rng.random_range(-0.01..0.01),
        rng.random_range(-0.01..0.01),
    ])
    .eexp()
}

pub struct RobotSimInc<LieType: LieTrait> {
    graph: Rc<RefCell<Graph>>,
    state: ManifoldW<LieType>,
    prev_id: usize,
    next_vertex_id: usize,
}

pub struct StepResult {
    pub new_vertices: Vec<(usize, rsophus::vertices::vertex::BoxedVertex)>,
    pub new_edges: Vec<(usize, rsophus::edges::edge::BoxedEdge)>,
}

impl<LieType> Default for RobotSimInc<LieType>
where
    LieType: LieTrait + RandTangentProvider<LieType> + Send + Sync + 'static,
    ManifoldW<LieType>: FromDMatrix + Send + Sync,
    TangentW<LieType>: FromDMatrix + Send + Sync,
    <LieType as LieTrait>::ManifoldT: SqMatrixTrait + Send + Sync + 'static,
    <LieType as LieTrait>::TangentT: Send + Sync + 'static,
    <LieType as LieTrait>::AlgebraT: Send + Sync + 'static,
    <LieType as LieTrait>::JacobianT: ToDMatrix + Send + Sync + 'static,
    rsophus::vertices::vertex::LieVertex<LieType>:
        rsophus::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    BetweenEdgeAnalytic<LieType>: EdgeTrait + Clone + Send + Sync + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<LieType> RobotSimInc<LieType>
where
    LieType: LieTrait + RandTangentProvider<LieType> + Send + Sync + 'static,
    ManifoldW<LieType>: FromDMatrix + Send + Sync,
    TangentW<LieType>: FromDMatrix + Send + Sync,
    <LieType as LieTrait>::ManifoldT: SqMatrixTrait + Send + Sync + 'static,
    <LieType as LieTrait>::TangentT: Send + Sync + 'static,
    <LieType as LieTrait>::AlgebraT: Send + Sync + 'static,
    <LieType as LieTrait>::JacobianT: ToDMatrix + Send + Sync + 'static,
    rsophus::vertices::vertex::LieVertex<LieType>:
        rsophus::edges::edge::VertexSpec + Clone + Send + Sync + 'static,
    BetweenEdgeAnalytic<LieType>: EdgeTrait + Clone + Send + Sync + 'static,
{
    /// Creates a new simulator with an anchored initial pose.
    ///
    /// # Panics
    ///
    /// Panics if inserting the initial vertex into the graph fails.
    #[must_use]
    pub fn new() -> Self {
        let graph = Rc::new(RefCell::new(Graph::default()));
        let x0 = ManifoldW::<LieType>::identity();
        graph
            .borrow_mut()
            .insert_vertex(
                VertexId::<LieVertex<LieType>>::from_raw(0),
                Box::new(LieVertex::new(x0, false)),
            )
            .unwrap();
        Self {
            graph,
            state: x0,
            prev_id: 0,
            next_vertex_id: 1,
        }
    }

    pub fn graph(&self) -> Rc<RefCell<Graph>> {
        self.graph.clone()
    }

    /// Advances the simulation by one noisy step and inserts the corresponding vertex/edge.
    ///
    /// # Panics
    ///
    /// Panics if graph insertion fails.
    pub fn step(&mut self) -> StepResult {
        let x_true = LieType::rand_tangent_0(1.4, 1e-1).eexp();
        self.state *= x_true;
        let new_id = self.next_vertex_id;
        self.next_vertex_id += 1;
        let vertex = LieVertex::new(self.state, true);
        self.graph
            .borrow_mut()
            .insert_vertex(
                VertexId::<LieVertex<LieType>>::from_raw(new_id),
                Box::new(vertex.clone()),
            )
            .unwrap();
        let x_meas = x_true * LieType::rand_tangent_0(1e-10, 1e-10).eexp();
        let info = <LieType as LieTrait>::JacobianT::identity();
        let edge = BetweenEdgeAnalytic::<LieType>::try_new(
            x_meas,
            (VertexId::from_raw(self.prev_id), VertexId::from_raw(new_id)),
            info,
        )
        .unwrap();
        let edge_id = self.graph.borrow_mut().add_edge(edge.clone()).unwrap();
        self.prev_id = new_id;
        StepResult {
            new_vertices: vec![(new_id, Box::new(vertex))],
            new_edges: vec![(edge_id.as_usize(), Box::new(edge))],
        }
    }
}

#[test]
fn test_incremental_steps() {
    let mut sim = RobotSimInc::<SE2>::new();
    let mut original_edges: Vec<rsophus::edges::edge::BoxedEdge> = Vec::new();

    for _ in 0..10 {
        let result = sim.step();
        let vertices: Vec<_> = result.new_vertices;
        let edges: Vec<_> = result.new_edges.into_iter().map(|(_, e)| e).collect();
        original_edges.extend(edges.iter().map(|e| e.clone_as_box_edge()));
        let graph = sim.graph();
        let mut guard = graph.borrow_mut();
        let mut bayes_solver = BayesSolver::new(&mut guard).unwrap();
        let _ = bayes_solver.update(vertices, edges);
    }

    {
        let graph = sim.graph();
        let mut guard = graph.borrow_mut();
        let mut bayes = BayesSolver::new(&mut guard).unwrap();
        let _ = <BayesSolver as SolverTraits<GN>>::solve(
            &mut bayes,
            GNOpts {
                max_iter: 50,
                chi2_tol: 1e-10,
                ..GNOpts::default()
            },
        );
    }

    let final_chi2 = sim.graph().borrow().chi2().unwrap();
    println!("Final chi2 after incremental: {final_chi2}");

    // The sparse solver needs the original factors: the graph above now holds
    // marginalized separator factors, which only BayesSolver can assemble.
    let mut graph_for_sparse = Graph::default();
    let graph = sim.graph();
    let guard = graph.borrow();
    for (id, v) in guard.vertices() {
        graph_for_sparse
            .insert_vertex(id, v.clone_as_box())
            .unwrap();
    }
    for (i, e) in original_edges.iter().enumerate() {
        graph_for_sparse
            .insert_edge(EdgeId::<()>::from_raw(i), e.clone_as_box_edge())
            .unwrap();
    }
    let gauge_min = guard.vertices().map(|(id, _)| id).min().unwrap();
    graph_for_sparse
        .vertex_mut(gauge_min)
        .unwrap()
        .optimizable(false);
    drop(guard);

    let mut sparse = SparseSolver::new(&mut graph_for_sparse).unwrap();
    let sparse_res = <SparseSolver as SolverTraits<LM>>::solve_default(&mut sparse).unwrap();
    println!("Sparse solver chi2: {}", sparse_res.chi);
}
