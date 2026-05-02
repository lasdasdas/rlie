#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;
use crate::assert_non_zero;
use crate::edges::edge::EdgeTrait;
use crate::solvers::solver_traits::SolverTraitsInterface;
use crate::vertices::vertex::VertexTrait;

#[derive(Default, Clone)]
pub struct Graph {
    pub edges: HashMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: HashMap<usize, Box<dyn VertexTrait>>,
    pub edge_map: (HashMap<usize, usize>, usize),
    pub vertex_map: (HashMap<usize, usize>, usize),
    pub vertex_id: usize,
    pub edge_id: usize,
}

impl Graph {
    pub fn save_state(&self) -> Graph {
        Graph {
            edges: self.edges.clone(),
            vertices: self.vertices.clone(),
            edge_map: self.edge_map.clone(),
            vertex_map: self.vertex_map.clone(),
            vertex_id: self.vertex_id,
            edge_id: self.edge_id,
        }
    }

    pub fn restore_from_state(&mut self, state: &Graph) {
        self.edges.clone_from(&state.edges);
        self.vertices.clone_from(&state.vertices);
        self.edge_map.clone_from(&state.edge_map);
        self.vertex_map.clone_from(&state.vertex_map);
        self.vertex_id = state.vertex_id;
        self.edge_id = state.edge_id;
    }

    #[must_use]
    #[allow(clippy::option_if_let_else)]
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        if let Some(v) = self.vertices.get_mut(&id) {
            Some(v.as_mut())
        } else {
            None
        }
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn compute_vertex_map(&mut self) {
        let mut vertex_map = HashMap::<usize, usize>::new();
        let mut vertex_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.vertices.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let vertex = self.vertices.get(key).expect("Key not found in vertex map");
            vertex_map.insert(*key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        self.vertex_map = (vertex_map, vertex_acc);
    }

    pub fn graph_vertex_cmp(&self, g: &Self) -> Option<f64> {
        if self.vertices.len() != g.vertices.len() {
            return None;
        }

        let mut total_diff = 0.0;
        for (&id, vertex) in &self.vertices {
            let other_vertex = g.vertices.get(&id)?;

            if !vertex.is_same_type(other_vertex.as_ref()) {
                return None;
            }

            total_diff += vertex.cmp(other_vertex.as_ref());
        }

        Some(total_diff)
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn compute_edge_map(&mut self) {
        let mut edge_map = HashMap::<usize, usize>::new();
        let mut edge_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.edges.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let edge = self.edges.get(key).unwrap();
            edge_map.insert(*key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        self.edge_map = (edge_map, edge_acc);
    }
}

impl Graph {
    #[allow(clippy::missing_panics_doc)]
    pub fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        assert!(!self.vertices.contains_key(&i));
        self.vertices.insert(i, in_);
        self.vertex_id = self.vertex_id.max(i);
        i
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        assert!(!self.edges.contains_key(&i));
        self.edges.insert(i, in_);
        self.edge_id = self.edge_id.max(i);
        i
    }

    pub fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.add_vertex_i(newid, Box::new(in_));
        newid
    }

    pub fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.add_edge_i(newid, Box::new(in_));
        newid
    }

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        indices
            .iter()
            .map(|x| vertices.get(x).unwrap().as_ref())
            .collect()
    }

    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect()
    }

    #[must_use]
    pub fn get_vertex_id(&self) -> usize {
        self.vertices.keys().max().unwrap_or(&0) + 1
    }

    #[must_use]
    pub fn get_edge_id(&self) -> usize {
        self.edges.keys().max().unwrap_or(&0) + 1
    }

    #[must_use]
    pub fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|(_, edge)| edge.get_vertices().contains(&vertex_id))
            .map(|(&id, _)| id)
            .collect()
    }

    pub fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[1] < max_vertex
        });

        self.edges.retain(|&key, _value| key < max_vertex);
    }

    #[must_use]
    pub fn find_edges_connected_to(&self, v_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|(_, edge)| edge.get_vertices().contains(&v_id))
            .map(|(id, _)| *id)
            .collect()
    }

    #[must_use]
    pub fn get_neighbors(&self, v_id: usize) -> Vec<usize> {
        let mut neighbors = std::collections::HashSet::new();
        for e_id in self.find_edges_connected_to(v_id) {
            if let Some(edge) = self.edges.get(&e_id) {
                for vid in edge.get_vertices() {
                    if vid != v_id {
                        neighbors.insert(vid);
                    }
                }
            }
        }
        neighbors.into_iter().collect()
    }

    #[must_use]
    pub fn get_edge_copy(&self, e_id: usize) -> Option<Box<dyn EdgeTrait>> {
        self.edges.get(&e_id).map(|e| e.clone_as_box_edge())
    }

    pub fn remove_vertex(&mut self, v_id: usize) {
        self.vertices.remove(&v_id);
        self.compute_vertex_map();
    }

    pub fn remove_edge(&mut self, e_id: usize) {
        self.edges.remove(&e_id);
        self.compute_edge_map();
    }

    pub fn set_edges(&mut self, keep_ids: Vec<usize>) {
        let keep_set: HashSet<usize> = keep_ids.into_iter().collect();

        self.edges.retain(|id, edge| {
            let in_keep_list = keep_set.contains(id);
            let all_vertices_alive = edge
                .get_vertices()
                .iter()
                .all(|v_id| self.vertices.contains_key(v_id));

            if in_keep_list && !all_vertices_alive {
                println!("WARNING: Edge {id} tried to stay alive but refers to deleted vertex!");
            }

            in_keep_list && all_vertices_alive
        });
    }

    #[must_use]
    pub fn partition_edges_by_vertex(&self, id: usize) -> (Vec<usize>, Vec<usize>) {
        let connected_edge_ids = self.get_edges_by_vertex(id);

        let other_edge_ids = self
            .edges
            .keys()
            .copied()
            .filter(|k| !connected_edge_ids.contains(k))
            .collect();

        (connected_edge_ids, other_edge_ids)
    }

    pub fn find_adjacent(&mut self, id: usize) -> (Vec<usize>, HashSet<usize>) {
        let mut v_v = HashSet::<usize>::default();
        let mut e_v = Vec::<usize>::default();
        for e in &self.edges {
            let v = e.1.get_vertices();
            if v.contains(&id) {
                for tmp_v in v {
                    v_v.insert(tmp_v);
                }
                e_v.push(*e.0);
            }
        }
        v_v.remove(&id);
        (e_v, v_v)
    }

    #[must_use]
    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for vertex in self.vertices.values() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }

    #[allow(clippy::missing_panics_doc)]
    pub fn compute_order(&mut self) -> Vec<usize> {
        let mut order: Vec<usize> = Vec::new();
        let mut remaining: HashSet<usize> = self
            .vertices
            .iter()
            .filter(|(_, v)| v.is_optimizable())
            .map(|(id, _)| *id)
            .collect();

        let mut degrees: HashMap<usize, usize> = remaining
            .iter()
            .map(|&id| (id, self.count_neighbors(id)))
            .collect();

        while !remaining.is_empty() {
            let mut best_var = *remaining.iter().next().unwrap();
            let mut min_degree = usize::MAX;

            for &v_id in &remaining {
                let degree = *degrees.get(&v_id).unwrap_or(&0);
                if degree < min_degree {
                    min_degree = degree;
                    best_var = v_id;
                }
            }

            order.push(best_var);
            remaining.remove(&best_var);

            let eliminated_neighbors: HashSet<usize> = {
                let mut neighbors = HashSet::new();
                for edge in self.edges.values() {
                    let verts = edge.get_vertices();
                    if verts.contains(&best_var) {
                        for &v in &verts {
                            if v != best_var && remaining.contains(&v) {
                                neighbors.insert(v);
                            }
                        }
                    }
                }
                neighbors
            };

            for v_id in eliminated_neighbors {
                if let Some(d) = degrees.get_mut(&v_id) {
                    *d -= 1;
                }
            }
        }

        order
    }

    fn count_neighbors(&self, v_id: usize) -> usize {
        let mut neighbors = HashSet::new();
        for edge in self.edges.values() {
            let verts = edge.get_vertices();
            if verts.contains(&v_id) {
                for &v in &verts {
                    if v != v_id {
                        neighbors.insert(v);
                    }
                }
            }
        }
        neighbors.len()
    }

    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {n}");
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
    }
}

impl SolverTraitsInterface for Graph {
    fn get_chi2(&self) -> f64 {
        let mut acc = 0.0;
        for edge in self.edges.values() {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();
            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        Self::add_vertex_i(self, i, in_)
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        Self::add_edge_i(self, i, in_)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        Self::add_vertex(self, in_)
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        Self::add_edge(self, in_)
    }

    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        Self::query_vertices_static(vertices, indices)
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        Self::query_vertices(self, indices)
    }

    fn get_vertex_id(&self) -> usize {
        Self::get_vertex_id(self)
    }

    fn get_edge_id(&self) -> usize {
        Self::get_edge_id(self)
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (key, vertex) in &mut self.vertices {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = &self.edge_map;
        let mut ret = na::DVector::<f64>::zeros(*edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual_i(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn get_residual(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = &self.edge_map;
        let mut ret = na::DVector::<f64>::zeros(*edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        Self::prune_graph_less_than(self, max_vertex);
    }

    fn compute_all_jacobians(&mut self) {
        let vertices = &self.vertices;

        self.edges.iter_mut().for_each(|(_key, edge)| {
            let ii = edge.get_vertices();
            let vvec = Self::query_vertices_static(vertices, &ii);
            edge.compute_jacobians(&vvec);
            for i in 0..edge.get_vertices_size() {
                assert_non_zero!(edge.get_jacobian(i));
            }
        });
    }

    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        Self::get_edges_by_vertex(self, vertex_id)
    }
}
