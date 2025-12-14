#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

use std::collections::BTreeMap;
use std::collections::HashMap;

use nalgebra as na;

use crate::rsophus::edges::edge::EdgeTrait;
use crate::rsophus::solvers::sparse_workspace::*;
use crate::rsophus::vertices::vertex::VertexTrait;

#[derive(Debug, PartialEq, Eq)]
pub enum StopReason {
    IterReached,
    GradientThresh,
    MaxLambda,
    ChiThresh,
}

#[derive(Debug, PartialEq)]
pub struct SolveResult {
    pub chi: f64,
    pub err: f64,
    pub stop_reason: StopReason,
}

pub trait SolverAlgTrait {
    type Opts: Default;
}

pub trait SolverTraitsInterface {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    // fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait>;
    // fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn update_delta(&mut self, delta: &na::DVector<f64>);
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_residual_i(&self) -> na::DVector<f64>;
    fn get_mahalobis(&self) -> f64;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
    fn get_ws(&mut self) -> &mut SparseWorkspace;
    fn build_ws(&mut self);
    fn linearize(&mut self);
    fn linearize_lut(&mut self);
    fn compute_all_jacobians(&mut self);
}

pub trait SolverTraits<SolverType: SolverAlgTrait> {
    fn solve(&mut self, param: SolverType::Opts) -> SolveResult;
    fn solve_default(&mut self) -> SolveResult {
        self.solve(SolverType::Opts::default())
    }
}
