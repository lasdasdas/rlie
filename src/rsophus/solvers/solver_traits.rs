#![allow(dead_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::collections::HashMap;

use nalgebra as na;

use crate::rsophus::edges::edge::EdgeTrait;
use crate::rsophus::vertices::vertex::VertexTrait;

/// Describes the reason for stopping on the Graph optimizers
#[derive(Debug, PartialEq, Eq)]
pub enum StopReason {
    IterReached,
    GradientThresh,
    MaxLambda,
    ChiThresh,
}

/// Describes return summary of the optimization
#[derive(Debug, PartialEq)]
pub struct SolveResult {
    pub chi: f64,
    pub err: f64,
    pub stop_reason: StopReason,
}

/// `SolverAlgTrait` is a getter-like type for the options of the
/// graph solver
pub trait SolverAlgTrait {
    type Opts: Default;
}

/// `SolverTraitsInterface` encompasses all funtionality with factor graph
/// maniulation. Both `GraphSolver` and `BayesSolver` will use it.
pub trait SolverTraitsInterface {
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize>;
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait>;
    fn update_delta(&mut self, delta: &na::DVector<f64>);
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_residual_i(&self) -> na::DVector<f64>;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
    fn compute_all_jacobians(&mut self);
}

pub trait SolverTraits<SolverType: SolverAlgTrait> {
    fn solve(&mut self, param: SolverType::Opts) -> SolveResult;
    fn solve_default(&mut self) -> SolveResult {
        self.solve(SolverType::Opts::default())
    }
}
