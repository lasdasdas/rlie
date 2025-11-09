#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

use std::collections::BTreeMap;

use nalgebra as na;

use crate::rsophus::edges::rsophus_edge::EdgeTrait;
use crate::rsophus::vertices::rsophus_vertex::VertexTrait;

pub trait SolverTraitsInterface {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn update_delta(&mut self, delta: &na::DVector<f64>);
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_residual_i(&self) -> na::DVector<f64>;
    fn get_mahalobis(&self) -> f64;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
}

pub trait SolverTraits: SolverTraitsInterface {
    fn solve(&mut self) -> f64;
    fn linearize(&mut self);
}
