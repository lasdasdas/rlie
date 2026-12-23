#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;
use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::MarginalEdge;
use crate::solvers::solver_traits::{FactorGraph, SolveResult, StopReason};
use crate::vertices::vertex::VertexTrait;

#[derive(Default, Clone)]
pub struct Graph {
    pub edges: HashMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: HashMap<usize, Box<dyn VertexTrait>>,
    /// Edge id -> flat offset, lazily recomputed: keeping it eagerly fresh is
    /// O(F) per mutation, which eliminated factors punish quadratic.
    pub edge_map: std::cell::RefCell<(HashMap<usize, usize>, usize)>,
    edge_map_dirty: std::cell::Cell<bool>,
    pub vertex_map: (HashMap<usize, usize>, usize),
    pub vertex_id: usize,
    pub edge_id: usize,
    /// Vertex -> edge ids touching it, kept in sync with `edges`.
    /// `get_edges_by_vertex` runs once per vertex during elimination; scanning
    /// every edge in the map to answer it turned it into O(V * E).
    edges_by_vertex: HashMap<usize, Vec<usize>>,
}

impl Graph {
    pub fn save_state(&self) -> Self {
        Self {
            edges: self.edges.clone(),
            vertices: self.vertices.clone(),
            edge_map: std::cell::RefCell::new(self.edge_map.clone().into_inner()),
            edge_map_dirty: std::cell::Cell::new(self.edge_map_dirty.get()),
            vertex_map: self.vertex_map.clone(),
            vertex_id: self.vertex_id,
            edge_id: self.edge_id,
            edges_by_vertex: self.edges_by_vertex.clone(),
        }
    }

    pub fn restore_from_state(&mut self, state: &Self) {
        self.edges.clone_from(&state.edges);
        self.vertices.clone_from(&state.vertices);
        self.edge_map.replace(state.edge_map.clone().into_inner());
        self.edge_map_dirty.set(state.edge_map_dirty.get());
        self.vertex_map.clone_from(&state.vertex_map);
        self.edges_by_vertex.clone_from(&state.edges_by_vertex);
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
        self.recompute_edge_map();
    }

    /// Force-rebuilds the flat-offset map: for callers that mutated `edges`
    /// behind `add_edge`/`remove_edge`'s back (retains, bulk copies) so a
    /// clean-but-stale cache cannot short-circuit the rebuild.
    #[allow(clippy::missing_panics_doc)]
    pub fn refresh_edge_map(&mut self) {
        self.edge_map_dirty.set(true);
        self.recompute_edge_map();
    }

    /// Rebuilds the flat-offset map; callable through `&self` so residual
    /// readers can refresh a dirty map without a mutable borrow.
    #[allow(clippy::missing_panics_doc)]
    fn recompute_edge_map(&self) {
        if !self.edge_map_dirty.get() {
            return;
        }
        let mut edge_map = HashMap::<usize, usize>::new();
        let mut edge_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.edges.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let edge = self.edges.get(key).unwrap();
            edge_map.insert(*key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        *self.edge_map.borrow_mut() = (edge_map, edge_acc);
        self.edge_map_dirty.set(false);
    }

    /// Current flat offsets, recomputing first if edges changed.
    #[allow(clippy::missing_panics_doc)]
    fn edge_map_ready(&self) -> std::cell::Ref<'_, (HashMap<usize, usize>, usize)> {
        self.recompute_edge_map();
        self.edge_map.borrow()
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
        for (idx, v_id) in in_.get_vertices().iter().enumerate() {
            if let Some(expected) = in_.vertex_type_id(idx) {
                match self.vertices.get(v_id) {
                    Some(vertex) => assert_eq!(
                        vertex.as_any().type_id(),
                        expected,
                        "edge {i} vertex {idx} (id {v_id}) is not the expected type"
                    ),
                    None => panic!("edge {i} references missing vertex {v_id}"),
                }
            }
        }
        for v_id in in_.get_vertices() {
            self.edges_by_vertex.entry(v_id).or_default().push(i);
        }
        self.edges.insert(i, in_);
        self.edge_id = self.edge_id.max(i);
        self.edge_map_dirty.set(true);
        i
    }

    /// Rebuilds the vertex -> edge cache from scratch. Only needed when edges
    /// are mutated behind the incremental helpers' backs (retains, clones).
    pub fn compute_adjacency(&mut self) {
        let mut map = HashMap::<usize, Vec<usize>>::new();
        for (&id, edge) in &self.edges {
            for v_id in edge.get_vertices() {
                map.entry(v_id).or_default().push(id);
            }
        }
        self.edges_by_vertex = map;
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
        self.vertex_id + 1
    }

    #[must_use]
    pub fn get_edge_id(&self) -> usize {
        self.edge_id + 1
    }

    #[must_use]
    pub fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.edges_by_vertex
            .get(&vertex_id)
            .map(|ids| {
                ids.iter()
                    .copied()
                    .filter(|id| self.edges.contains_key(id))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[1] < max_vertex
        });

        self.edges.retain(|&key, _value| key < max_vertex);
        self.recompute_ids();
        self.compute_adjacency();
        self.edge_map_dirty.set(true);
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
        if v_id == self.vertex_id {
            self.vertex_id = self.vertices.keys().max().copied().unwrap_or(0);
        }
        self.compute_vertex_map();
    }

    pub fn remove_edge(&mut self, e_id: usize) {
        let var_ids = self
            .edges
            .get(&e_id)
            .map(|edge| edge.get_vertices())
            .unwrap_or_default();
        for v_id in var_ids {
            if let Some(list) = self.edges_by_vertex.get_mut(&v_id) {
                list.retain(|&id| id != e_id);
            }
        }
        self.edges.remove(&e_id);
        if e_id == self.edge_id {
            self.edge_id = self.edges.keys().max().copied().unwrap_or(0);
        }
        self.edge_map_dirty.set(true);
    }

    fn recompute_ids(&mut self) {
        self.vertex_id = self.vertices.keys().max().copied().unwrap_or(0);
        self.edge_id = self.edges.keys().max().copied().unwrap_or(0);
    }

    pub fn set_edges(&mut self, keep_ids: Vec<usize>) {
        let keep_set: HashSet<usize> = keep_ids.into_iter().collect();

        self.edges.retain(|id, edge| {
            let in_keep_list = keep_set.contains(id);
            let all_vertices_alive = edge
                .get_vertices()
                .iter()
                .all(|v_id| self.vertices.contains_key(v_id));

            in_keep_list && all_vertices_alive
        });
        self.recompute_ids();
        self.compute_adjacency();
        self.edge_map_dirty.set(true);
    }

    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for vertex in self.vertices.values() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }

    pub fn find_adjacent(&self, id: usize) -> (Vec<usize>, HashSet<usize>) {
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

    pub fn compute_order(&self) -> Vec<usize> {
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
                if degree < min_degree || (degree == min_degree && v_id < best_var) {
                    min_degree = degree;
                    best_var = v_id;
                }
            }

            order.push(best_var);
            remaining.remove(&best_var);

            // Neighbors live in the adjacency cache; the eliminations inside
            // this loop never mutate the graph, so no rebuild is needed.
            let eliminated_neighbors: HashSet<usize> = {
                let mut neighbors = HashSet::new();
                for edge_id in self.edges_by_vertex.get(&best_var).into_iter().flatten() {
                    let Some(edge) = self.edges.get(edge_id) else {
                        continue;
                    };
                    for v in edge.get_vertices() {
                        if v != best_var && remaining.contains(&v) {
                            neighbors.insert(v);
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
        for edge_id in self.edges_by_vertex.get(&v_id).into_iter().flatten() {
            let Some(edge) = self.edges.get(edge_id) else {
                continue;
            };
            for v in edge.get_vertices() {
                if v != v_id {
                    neighbors.insert(v);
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

impl FactorGraph for Graph {
    fn get_chi2(&self) -> f64 {
        let mut absorbed_ids: HashSet<usize> = HashSet::new();
        for edge in self.edges.values() {
            if let Some(marg) = edge.as_any().downcast_ref::<MarginalEdge>() {
                for &af in &marg.absorbed {
                    absorbed_ids.insert(af);
                }
            }
        }

        let mut acc = 0.0;
        for (fid, edge) in self.edges.iter() {
            if let Some(marg) = edge.as_any().downcast_ref::<MarginalEdge>() {
                let mut marg_acc = 0.0;
                for &af in &marg.absorbed {
                    if let Some(f) = self.edges.get(&af) {
                        let f_ids = f.get_vertices();
                        let fv = self.query_vertices(&f_ids);
                        let r = f.get_residual(fv.as_slice());
                        let i = f.get_info();
                        marg_acc += (r.transpose() * i * r)[(0, 0)];
                    }
                }
                acc += marg_acc;
                continue;
            }
            if absorbed_ids.contains(fid) {
                continue;
            }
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
        let edge_map = self.edge_map_ready();
        let edge_acc = edge_map.1;
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual_i(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.0.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn get_residual(&self) -> na::DVector<f64> {
        let edge_map = self.edge_map_ready();
        let edge_acc = edge_map.1;
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (key, edge) in &self.edges {
            let ii = edge.get_vertices();
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.0.get(key).unwrap();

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
            assert!(
                edge.has_jacobians() || edge.is_inert(),
                "edge {_key} has an all-zero jacobian after compute_jacobians"
            );
        });
    }

    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        Self::get_edges_by_vertex(self, vertex_id)
    }

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> SolveResult {
        for (id, v) in new_vertices {
            if !self.vertices.contains_key(&id) {
                self.add_vertex_i(id, v);
            }
        }
        for f in new_factors {
            let id = self.get_edge_id();
            if !self.edges.contains_key(&id) {
                self.add_edge_i(id, f);
            }
        }
        self.refresh_edge_map();
        SolveResult {
            chi: self.get_chi2(),
            err: self.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}
