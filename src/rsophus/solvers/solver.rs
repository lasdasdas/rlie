#![allow(dead_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, non_snake_case, clippy::pedantic)]
#![allow(clippy::unnecessary_box_returns)]

use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use faer::sparse::SymbolicSparseColMat;

use crate::assert_no_nan;
use crate::assert_non_zero;
use crate::rsophus::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::rsophus::solvers::solver_traits::{
    SolveResult, SolverAlgTrait, SolverTraits, SolverTraitsInterface, StopReason,
};
use crate::rsophus::solvers::sparse_workspace::SparseWorkspace;
use crate::rsophus::utils::SillyTimer;
use crate::rsophus::vertices::vertex::VertexTrait;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Block {
    col_start: usize,
    row_start: usize,
    width: usize,
    height: usize,
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

#[derive(Default, Clone)]
pub struct SolverBase {
    pub edges: HashMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: HashMap<usize, Box<dyn VertexTrait>>,
    pub edge_map: (HashMap<usize, usize>, usize),
    pub vertex_map: (HashMap<usize, usize>, usize),
    pub vertex_id: usize,
    pub edge_id: usize,
}

impl SolverBase {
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

impl SolverBase {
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
        let num_vertices = 400;
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < max_vertex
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
    pub fn create_separator(&self, _variables: HashSet<usize>) -> Separator {
        Separator {}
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

            let eliminated_neighbors: Vec<usize> = {
                let mut neighbors = Vec::new();
                for edge in self.edges.values() {
                    let verts = edge.get_vertices();
                    if verts.contains(&best_var) {
                        for &v in &verts {
                            if v != best_var && remaining.contains(&v) {
                                neighbors.push(v);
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

impl SolverBase {
    #[allow(clippy::missing_panics_doc)]
    pub fn use_as_bayes_net_inference(&mut self) -> f64 {
        self.compute_all_jacobians();

        let original_vertices: HashMap<usize, Box<dyn VertexTrait>> =
            self.vertices.iter().map(|(k, v)| (*k, v.clone())).collect();
        let original_edges: HashMap<usize, Box<dyn EdgeTrait>> =
            self.edges.iter().map(|(k, v)| (*k, v.clone())).collect();

        let net = self.eliminate_all_3_1();

        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let Some(cond) = cond else {
                continue;
            };

            let mut separator_delta = na::DVector::zeros(cond.h_js.ncols());
            let mut cursor = 0;

            for n_id in &cond.neighbor_ids {
                if let Some(d_neighbor) = deltas.get(n_id) {
                    let dim = d_neighbor.len();
                    separator_delta.rows_mut(cursor, dim).copy_from(d_neighbor);
                    cursor += dim;
                }
            }

            let rhs = &cond.b_j - (&cond.h_js * &separator_delta);
            let delta_j = cond.h_jj_inv * rhs;
            deltas.insert(cond.target_id, delta_j);
        }

        let mut vertices_updated: HashMap<usize, Box<dyn VertexTrait>> = original_vertices;
        for (key, vertex) in &mut vertices_updated {
            if let Some(d) = deltas.get(key) {
                vertex.delta_update(d);
            }
        }

        // Update the solver's actual vertices with the computed updates
        self.vertices = vertices_updated.clone();

        let curr_chi2 = {
            let mut acc = 0.0;
            for edge in original_edges.values() {
                let ii = edge.get_vertices();
                let vvec: Vec<&dyn VertexTrait> = ii
                    .iter()
                    .map(|id| vertices_updated.get(id).map(AsRef::as_ref).unwrap())
                    .collect();
                let r = edge.get_residual(&vvec);
                let i = edge.get_info();
                acc += (r.transpose() * i * r)[(0, 0)];
            }
            acc / 2.0
        };

        curr_chi2
    }

    pub fn eliminate_all_3_1(&mut self) -> Vec<Option<GaussianConditional>> {
        dbg!("eliminate_all_3_1: compute_order");
        let v_ids = self.compute_order();
        dbg!("eliminate_all_3_1: order computed, size:", v_ids.len());

        let mut net = Vec::<Option<GaussianConditional>>::default();

        for (idx, j) in v_ids.iter().enumerate() {
            if idx % 100 == 0 {
                dbg!("eliminate_all_3_1: processing", idx, "/", j);
            }
            let sep = self.eliminate_one_3_2(*j);
            net.push(sep);
        }
        dbg!("eliminate_all_3_1: done");
        net
    }

    fn perform_math_magic(
        &self,
        factors: &Vec<Box<dyn EdgeTrait>>,
        curr_id: usize,
    ) -> (MarginalEdge, GaussianConditional) {
        let mut variables = HashSet::new();
        variables.insert(curr_id);
        for f in factors {
            for v_id in f.get_vertices() {
                variables.insert(v_id);
            }
        }

        let mut sorted_vars: Vec<usize> = variables.into_iter().collect();
        sorted_vars.sort_unstable();

        if let Some(pos) = sorted_vars.iter().position(|&x| x == curr_id) {
            sorted_vars.swap(0, pos);
        }

        let mut offsets = HashMap::new();
        let mut total_dim = 0;
        for &v_id in &sorted_vars {
            let dim = self.vertices[&v_id].get_optim_size();
            offsets.insert(v_id, (total_dim, dim));
            total_dim += dim;
        }

        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in factors {
            let f_vars = f.get_vertices();
            let f_h = f.get_hessian();

            let expected_dim: usize = f_vars
                .iter()
                .map(|v_id| self.vertices[v_id].get_optim_size())
                .sum();

            assert!(
                f_h.is_square(),
                "Factor Hessian must be square! Got {}x{}",
                f_h.nrows(),
                f_h.ncols()
            );

            assert_eq!(
                f_h.nrows(),
                expected_dim,
                "Dimension mismatch in factor assembly"
            );

            let vvec = self.query_vertices(&f_vars);
            let f_b = f.get_b_vec(&vvec);

            let mut local_row_offset = 0;
            for &v_row in &f_vars {
                let (global_row, row_dim) = offsets[&v_row];
                let mut local_col_offset = 0;
                for &v_col in &f_vars {
                    let (global_col, col_dim) = offsets[&v_col];

                    let block = f_h.view((local_row_offset, local_col_offset), (row_dim, col_dim));
                    let mut v = big_h.view_mut((global_row, global_col), (row_dim, col_dim));
                    v += &block;

                    local_col_offset += col_dim;
                }
                let b_block = f_b.rows(local_row_offset, row_dim);
                let mut v = big_b.rows_mut(global_row, row_dim);
                v += &b_block;
                local_row_offset += row_dim;
            }
        }

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));

        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let mut h_tt_reg = h_tt.clone_owned();
        let eps = 1e-4 * h_tt_reg.diagonal().amax().max(1.0);
        for i in 0..h_tt_reg.nrows() {
            h_tt_reg[(i, i)] += eps;
        }

        let chol = h_tt_reg.cholesky().expect("Htt must be PSD");

        let g = chol.solve(&b_t);
        let G = chol.solve(&h_ts);

        let h_marginal = h_ss.into_owned() - (h_st * &G);
        let b_marginal = b_s.into_owned() - (h_st * &g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();

        (
            MarginalEdge {
                neighbor_ids: neighbor_ids.clone(),
                h_marginal,
                b_marginal,
                jac: na::DMatrix::identity(separator_dim, separator_dim),
            },
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids,
                h_jj_inv: chol.inverse(),
                h_js: h_ts.into_owned(),
                b_j: b_t.into_owned(),
            },
        )
    }

    fn eliminate_one_3_2(&mut self, curr_id: usize) -> Option<GaussianConditional> {
        let (adj_edges_ids, adj_vertices_ids) = self.find_adjacent(curr_id);

        let mut adj_vertices_ids = adj_vertices_ids;
        adj_vertices_ids.remove(&curr_id);

        let mut factors_to_combine = Vec::new();
        for key in &adj_edges_ids {
            if let Some(f) = self.edges.remove(key) {
                factors_to_combine.push(f);
            }
        }

        assert!(adj_edges_ids.len() == factors_to_combine.len());

        if !factors_to_combine.is_empty() {
            let (new_factor, conditional) = self.perform_math_magic(&factors_to_combine, curr_id);
            self.add_edge(new_factor);
            self.vertices.remove(&curr_id);
            return Some(conditional);
        }
        None
    }
}

impl SolverTraitsInterface for SolverBase {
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

pub struct Separator;

#[derive(Clone)]
pub struct GaussianConditional {
    pub target_id: usize,
    pub neighbor_ids: Vec<usize>,
    pub h_jj_inv: na::DMatrix<f64>,
    pub h_js: na::DMatrix<f64>,
    pub b_j: na::DVector<f64>,
}

#[derive(Clone)]
pub struct MarginalEdge {
    pub neighbor_ids: Vec<usize>,
    pub h_marginal: na::DMatrix<f64>,
    pub b_marginal: na::DVector<f64>,
    pub jac: na::DMatrix<f64>,
}

impl EdgeTrait for MarginalEdge {
    fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let mut current_delta = na::DVector::zeros(self.b_marginal.len());
        let mut offset = 0;
        for vertex in v {
            let d = vertex.get_local_delta();
            current_delta.rows_mut(offset, d.len()).copy_from(&d);
            offset += d.len();
        }

        let mut h_marginal = self.h_marginal.clone();
        let eps = 1e-4 * h_marginal.diagonal().amax().max(1.0);
        for i in 0..h_marginal.nrows() {
            h_marginal[(i, i)] += eps;
        }
        let h_inv_b = h_marginal
            .clone()
            .cholesky()
            .expect("cholesky failed")
            .solve(&self.b_marginal);
        h_inv_b + current_delta
    }

    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> nalgebra::DVector<f64> {
        self.get_info() * self.get_residual(v)
    }

    fn get_b_vec(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.b_marginal.clone()
    }
}

impl EdgeTraitBase for MarginalEdge {
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.h_marginal.clone()
    }

    fn get_vertices(&self) -> Vec<usize> {
        self.neighbor_ids.clone()
    }

    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        self.h_marginal.as_view()
    }

    fn get_jacobian(&self, _idx: usize) -> na::DMatrixView<'_, f64> {
        self.jac.as_view()
    }

    fn get_vertices_size(&self) -> usize {
        self.neighbor_ids.len()
    }

    fn get_residual_size(&self) -> usize {
        self.h_marginal.nrows()
    }

    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        let n = self.get_residual_size();
        na::DMatrix::identity(n, n)
    }
}

#[derive(Default)]
pub struct GraphSolver {
    pub base: SolverBase,
    pub sparse_ws: Option<SparseWorkspace>,
    pub jacobian_ws: JacobianWorkspace,
}

impl From<SolverBase> for GraphSolver {
    fn from(base: SolverBase) -> Self {
        Self {
            base,
            sparse_ws: None,
            jacobian_ws: JacobianWorkspace::default(),
        }
    }
}

impl From<GraphSolver> for SolverBase {
    fn from(solver: GraphSolver) -> Self {
        solver.base
    }
}

impl GraphSolver {
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        self.base.get_vertex_mut(id)
    }

    fn count_nnz_blocks(&self) -> usize {
        let mut nnz = 0;
        for edge in self.base.edges.values() {
            let n = edge.get_vertices_size();
            nnz += n * n;
        }
        nnz
    }

    fn create_symbolic(&self) -> SymbolicSparseColMat<usize> {
        let mut t = SillyTimer::new("asdf");
        let (vertex_map, vertex_acc) = &self.base.vertex_map;
        let cols = *vertex_acc;
        let rows = *vertex_acc;
        for (edge_key, edge) in &self.base.edges {
            let ii = edge.get_vertices();
            for (local_idx, v_id) in ii.iter().enumerate() {
                let offset = *vertex_map.get(v_id).unwrap_or_else(|| {
                    panic!("Edge {:?} refers to unknown vertex {:?}", edge_key, v_id)
                });

                let dof = edge.get_jacobian(local_idx).ncols();

                if offset + dof > cols {
                    dbg!(local_idx);
                    panic!(
                        "TOPOLOGY ERROR: Edge {:?} connects to vertex {:?}.\n\
                         Vertex starts at offset {}, Jacobian width is {}.\n\
                         Implied max index is {}, but matrix total cols is {}.\n\
                         This implies the vertex DoF in the map < DoF in the edge.",
                        edge_key,
                        v_id,
                        offset,
                        dof,
                        offset + dof,
                        cols
                    );
                }
            }
        }

        let mut intervals = Vec::with_capacity(self.base.edges.len() * 6 * 4);

        for edge in self.base.edges.values() {
            let ii = edge.get_vertices();
            for i in 0..ii.len() {
                let offset_i = *vertex_map.get(&ii[i]).unwrap();
                let width = edge.get_jacobian(i).ncols();

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    let offset_j = *vertex_map.get(&ii[j]).unwrap();
                    let height = edge.get_jacobian(j).ncols();

                    let normal_start = offset_j;
                    let normal_end = offset_j + height;

                    for c in 0..width {
                        let col_idx = offset_i + c;

                        if col_idx >= cols {
                            continue;
                        }

                        let clamped_start = normal_start.max(col_idx);

                        if clamped_start <= normal_end {
                            intervals.push(Interval {
                                col: col_idx,
                                start: clamped_start,
                                end: normal_end,
                            });
                        }
                    }
                }
            }
        }
        t.now_and_reset("pt1: intervals generated");

        intervals.sort_unstable_by_key(|k| k.col);
        t.now_and_reset("pt2: global sort");

        let mut row_i = Vec::with_capacity(intervals.len() * 4);

        let add_row_i = |curr_start: usize, curr_end: usize, vec: &mut Vec<usize>| {
            vec.extend(curr_start..curr_end);
        };

        let mut col_i = Vec::with_capacity(cols + 1);
        col_i.push(0);

        let mut end_idx = 0;
        while end_idx < intervals.len() {
            let current_col = intervals[end_idx].col;

            while col_i.len() < current_col + 1 {
                col_i.push(row_i.len());
            }

            let start_idx = end_idx;
            while end_idx < intervals.len() && intervals[end_idx].col == current_col {
                end_idx += 1;
            }

            let col_intervals = &mut intervals[start_idx..end_idx];
            col_intervals.sort_unstable_by_key(|a| a.start);

            if let Some(first_interval) = col_intervals.first() {
                let mut curr_start = first_interval.start;
                let mut curr_end = first_interval.end;

                for next in col_intervals.iter().skip(1) {
                    let next_int = next;
                    if next_int.start < curr_end {
                        curr_end = curr_end.max(next_int.end);
                    } else {
                        add_row_i(curr_start, curr_end, &mut row_i);
                        curr_start = next_int.start;
                        curr_end = next_int.end;
                    }
                }

                add_row_i(curr_start, curr_end, &mut row_i);
            }
        }

        while col_i.len() < cols + 1 {
            col_i.push(row_i.len());
        }
        t.now_and_reset("pt3: merge and emit");

        SymbolicSparseColMat::<usize>::new_checked(cols, rows, col_i, None, row_i)
    }

    pub fn build_ws(&mut self) {
        let sym = self.create_symbolic();
        self.sparse_ws = Some(SparseWorkspace::new(sym));
    }

    fn fill_jacobian_ws(&mut self) {
        self.jacobian_ws = self.new_jacobian_ws();
    }

    fn new_jacobian_ws(&self) -> JacobianWorkspace {
        let mut jws = JacobianWorkspace::default();

        let (vertex_map, _vertex_acc) = &self.base.vertex_map;

        for (key, edge) in &self.base.edges {
            let ii = edge.get_vertices();

            let vvec = self.base.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();

            let sparse_ws = self.sparse_ws.as_ref().unwrap();

            let mut j_v_v = Vec::<(bool, Vec<usize>)>::default();
            for i in 0..ii.len() {
                if !is_optimizable[i] {
                    continue;
                }

                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    if !is_optimizable[j] {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j);

                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    let hessian_cols = j_at_j.ncols();

                    if offset_i == offset_j {
                        let indices = (0..hessian_cols)
                            .map(|j_idx| {
                                sparse_ws.get_value_index_k(*offset_i + j_idx, *offset_j + j_idx)
                            })
                            .collect();
                        j_v_v.push((true, indices));
                    } else if offset_j < offset_i {
                        let indices = (0..hessian_cols)
                            .map(|j_idx| sparse_ws.get_value_index_k(*offset_i, *offset_j + j_idx))
                            .collect();
                        j_v_v.push((false, indices));
                    }
                }
            }
            let jcv = JacobianElement { data_j_v: j_v_v };
            jws.data.insert(*key, jcv);
        }
        jws
    }

    pub fn compute_all_jacobians(&mut self) {
        let vertices = &self.base.vertices;

        self.base.edges.iter_mut().for_each(|(_key, edge)| {
            let ii = edge.get_vertices();
            let vvec = SolverBase::query_vertices_static(vertices, &ii);
            edge.compute_jacobians(&vvec);
            for i in 0..edge.get_vertices_size() {
                assert_non_zero!(edge.get_jacobian(i));
            }
        });
    }

    pub fn linearize(&mut self) {
        self.compute_all_jacobians();
        let (vertex_map, _vertex_acc) = &self.base.vertex_map;

        for (key, edge) in &self.base.edges {
            let ii = edge.get_vertices();
            let vvec = self.base.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            let residual = edge.get_residual(vvec.as_slice());

            let info = edge.get_info();

            let sparse_ws = self.sparse_ws.as_mut().unwrap();

            let jac_lut = self.jacobian_ws.data.get(key).unwrap();
            let mut count = 0;
            for i in 0..ii.len() {
                if !is_optimizable[i] {
                    continue;
                }
                let j_at_i = edge.get_jacobian(i);

                let j_at_i_t_info = j_at_i.transpose() * info;

                let r = &j_at_i_t_info * &residual;

                let offset_i = vertex_map.get(&ii[i]).unwrap();
                let mut grad_view = sparse_ws.neg_grad.view_mut((*offset_i, 0), (r.nrows(), 1));
                grad_view -= r;

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    if !is_optimizable[j] {
                        continue;
                    }
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    if offset_j > offset_i {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j);
                    let h = &j_at_i_t_info * j_at_j;

                    sparse_ws.insert_matrix_lut(&h, &jac_lut.data_j_v[count]);
                    count += 1;
                }
            }
        }
    }

    pub const fn get_ws(&mut self) -> &mut SparseWorkspace {
        self.sparse_ws.as_mut().unwrap()
    }

    pub fn faux_update_delta(
        &self,
        vertices: &mut HashMap<usize, Box<dyn VertexTrait>>,
        delta: &na::DVector<f64>,
    ) {
        let (vertex_map, _vertex_acc) = &self.base.vertex_map;

        for (key, vertex) in vertices {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(key).expect("No key found on vertex map");
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    pub fn faux_get_chi2(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for edge in self.base.edges.values() {
            let ii = edge.get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).expect("No key found in vertices").as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

    pub fn faux_get_residual(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for edge in self.base.edges.values() {
            let ii = edge.get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).unwrap().as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());

            acc += (r.transpose() * r)[(0, 0)];
        }
        acc / 2.0
    }

    pub fn print_info_extra(&self) {
        let n = self.base.compute_size();
        println!("------------");
        println!("Optimizable size is: {n}");
        println!("Edges size is: {}", self.base.edges.len());
        println!("Vertices size is: {}", self.base.vertices.len());
        println!("Residual is: {}", self.base.get_residual().norm());
        println!("------------");
        for (key, edge) in &self.base.edges {
            let ii = edge.get_vertices();
            let vvec = self.base.query_vertices(&ii);
            println!(
                "-------edge: {key} from: {} to {} {} ",
                edge.get_vertices()[0],
                edge.get_vertices()[1],
                edge.get_residual(&vvec).norm()
            );
        }
    }

    pub fn build_local_system(
        &self,
        x_j_idx: usize,
        s_j_indices: &[usize],
        adjacent_edge_ids: &[usize],
    ) -> (na::DMatrix<f64>, na::DVector<f64>) {
        let dim_x = self.base.vertices[&x_j_idx].get_optim_size();

        let mut offset = dim_x;
        let mut v_map = HashMap::new();
        v_map.insert(x_j_idx, 0);

        for &v_id in s_j_indices {
            v_map.insert(v_id, offset);
            offset += self.base.vertices[&v_id].get_optim_size();
        }

        let total_dim = offset;
        let mut h_local = na::DMatrix::<f64>::zeros(total_dim, total_dim);
        let mut b_local = na::DVector::<f64>::zeros(total_dim);

        for &e_id in adjacent_edge_ids {
            let edge = &self.base.edges[&e_id];
            let info = edge.get_info();

            let residual = self.base.get_residual_i();

            let edge_vertices = edge.get_vertices();

            for (i, &v_i) in edge_vertices.iter().enumerate() {
                let ji = edge.get_jacobian(i);
                let local_idx_i = v_map[&v_i];

                let grad_contrib = ji.transpose() * info * &residual;
                b_local
                    .fixed_rows_mut::<1>(local_idx_i)
                    .copy_from(&grad_contrib);

                for (j, &v_j) in edge_vertices.iter().enumerate() {
                    let jj = edge.get_jacobian(j);
                    let local_idx_j = v_map[&v_j];

                    let h_contrib = ji.transpose() * info * &jj;

                    let mut block =
                        h_local.view_mut((local_idx_i, local_idx_j), (ji.ncols(), jj.ncols()));
                    block += h_contrib;
                }
            }
        }

        (h_local, b_local)
    }
}

#[must_use]
#[allow(clippy::missing_panics_doc)]
pub fn compute_schur_complement(
    h_local: na::DMatrix<f64>,
    b_local: na::DVector<f64>,
    dim_x: usize,
) -> (na::DMatrix<f64>, na::DVector<f64>) {
    let total_dim = h_local.nrows();
    let dim_s = total_dim - dim_x;

    let h_aa = h_local.view((0, 0), (dim_x, dim_x));
    let h_ab = h_local.view((0, dim_x), (dim_x, dim_s));
    let h_ba = h_local.view((dim_x, 0), (dim_s, dim_x));
    let h_bb = h_local.view((dim_x, dim_x), (dim_s, dim_s));

    let b_a = b_local.rows(0, dim_x);
    let b_b = b_local.rows(dim_x, dim_s);

    let h_aa_inv = h_aa
        .clone_owned()
        .cholesky()
        .expect("H_aa must be positive definite for elimination")
        .inverse();

    let h_ba_inv_aa = h_ba * h_aa_inv;

    let h_new = h_bb - (&h_ba_inv_aa * h_ab);
    let b_new = b_b - (h_ba_inv_aa * b_a);

    (h_new, b_new)
}

pub enum EliminationMethod {
    SchurComplement,
    SumProduct,
}

impl GraphSolver {
    pub fn eliminate_all(&mut self) {
        self.eliminate_all_with_method(EliminationMethod::SchurComplement, 100);
    }

    pub fn eliminate_all_with_method(&mut self, method: EliminationMethod, max_iterations: usize) {
        match method {
            EliminationMethod::SchurComplement => {
                self.eliminate_all_schur();
            }
            EliminationMethod::SumProduct => {
                self.eliminate_all_sum_product(max_iterations);
            }
        }
    }

    fn eliminate_all_schur(&mut self) {
        let all_vertices: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let initial_size = all_vertices.len();

        for (i, v_id) in all_vertices.into_iter().enumerate() {
            if self.base.vertices.contains_key(&v_id) {
                self.eliminate_one(v_id);

                if self.base.vertices.contains_key(&v_id) {
                    panic!(
                        "Logic Error: Vertex {} still exists after elimination!",
                        v_id
                    );
                }
            }

            if i % 100 == 0 {
                println!(
                    "Progress: {}/{} vertices eliminated. Current edges: {}",
                    i,
                    initial_size,
                    self.base.edges.len()
                );
            }
        }
    }

    pub fn eliminate_one(&mut self, x_j_idx: usize) {
        let (adjacent_edges, _remaining_edges) = self.base.partition_edges_by_vertex(x_j_idx);

        let mut s_j_indices: Vec<usize> = adjacent_edges
            .iter()
            .flat_map(|e| self.base.edges[e].get_vertices())
            .filter(|&v_id| v_id != x_j_idx)
            .collect();
        s_j_indices.sort();
        s_j_indices.dedup();

        let (h_local, b_local) = self.build_local_system(x_j_idx, &s_j_indices, &adjacent_edges);

        let dim_x = self.base.vertices[&x_j_idx].get_optim_size();
        let (h_new, b_new) = compute_schur_complement(h_local, b_local, dim_x);
        let dim_s = h_new.nrows();
        let marginal_factor = MarginalEdge {
            neighbor_ids: s_j_indices,
            h_marginal: h_new,
            b_marginal: b_new,
            jac: na::DMatrix::identity(dim_s, dim_s),
        };

        self.base.vertices.remove(&x_j_idx);

        let _new_edge_id = self.base.add_edge(marginal_factor);

        for edge_id in adjacent_edges {
            self.base.edges.remove(&edge_id);
        }

        self.base.compute_edge_map();
        self.base.compute_vertex_map();
    }

    pub fn eliminate_one_sum_product(&mut self, x_j_idx: usize) {
        let (adjacent_edges, _remaining_edges) = self.base.partition_edges_by_vertex(x_j_idx);

        let mut s_j_indices: Vec<usize> = adjacent_edges
            .iter()
            .flat_map(|e| self.base.edges[e].get_vertices())
            .filter(|&v_id| v_id != x_j_idx)
            .collect();
        s_j_indices.sort();
        s_j_indices.dedup();

        let dim_x = self.base.vertices[&x_j_idx].get_optim_size();

        let (h_local, b_local) = self.build_local_system(x_j_idx, &s_j_indices, &adjacent_edges);

        let (h_marginal, b_marginal) = compute_schur_complement(h_local, b_local, dim_x);

        let dim_s = h_marginal.nrows();

        let marginal_factor = MarginalEdge {
            neighbor_ids: s_j_indices,
            h_marginal,
            b_marginal,
            jac: na::DMatrix::identity(dim_s, dim_s),
        };

        self.base.vertices.remove(&x_j_idx);

        let _new_edge_id = self.base.add_edge(marginal_factor);

        for edge_id in adjacent_edges {
            self.base.edges.remove(&edge_id);
        }

        self.base.compute_edge_map();
        self.base.compute_vertex_map();
    }

    pub fn eliminate_all_sum_product(&mut self, max_iterations: usize) {
        let all_vertices: Vec<usize> = self.base.vertices.keys().cloned().collect();

        for i in 0..max_iterations {
            let mut converged = true;

            for v_id in &all_vertices {
                if !self.base.vertices.contains_key(v_id) {
                    continue;
                }

                let (adjacent_edges, _) = self.base.partition_edges_by_vertex(*v_id);

                if adjacent_edges.is_empty() {
                    continue;
                }

                let mut separator: Vec<usize> = adjacent_edges
                    .iter()
                    .flat_map(|e| self.base.edges[e].get_vertices())
                    .filter(|&vid| vid != *v_id)
                    .collect();
                separator.sort();
                separator.dedup();

                let dim_x = self.base.vertices[v_id].get_optim_size();

                let (h_local, b_local) =
                    self.build_local_system(*v_id, &separator, &adjacent_edges);

                let (h_belief, _b_belief) =
                    compute_schur_complement(h_local.clone(), b_local.clone(), dim_x);

                if h_belief.norm() > 1e-6 {
                    converged = false;
                }
            }

            if i % 100 == 0 {
                println!(
                    "Sum-Product iteration {}/{}, vertices: {}, edges: {}",
                    i,
                    max_iterations,
                    self.base.vertices.len(),
                    self.base.edges.len()
                );
            }

            if converged {
                println!("Sum-Product converged at iteration {}", i);
                break;
            }
        }

        let remaining_vertices: Vec<usize> = self.base.vertices.keys().cloned().collect();
        for v_id in remaining_vertices {
            if self.base.vertices.contains_key(&v_id) {
                self.eliminate_one_sum_product(v_id);
            }
        }

        println!(
            "Sum-Product complete. Final: {} vertices, {} edges",
            self.base.vertices.len(),
            self.base.edges.len()
        );
    }
}

#[derive(Debug, Copy, Clone)]
pub struct LM;
#[derive(Debug, Copy, Clone)]
pub struct LMparams {
    max_iter: usize,
    grad_tol: f64,
    step_tol: f64,
    chi2_tol: f64,
    max_lambda: f64,
    init_lambda: f64,
}

impl Default for LMparams {
    fn default() -> Self {
        Self {
            max_iter: 20,
            grad_tol: 1e-8,
            step_tol: 1e-5,
            chi2_tol: 1e-3,
            max_lambda: 1e9,
            init_lambda: 1e-4,
        }
    }
}

/// Gauss-Newton solver marker
#[derive(Default, Debug, Copy, Clone)]
pub struct GN;

/// Solver options for GN
#[derive(Debug, Copy, Clone)]
pub struct GNparams {
    max_iter: usize,
    grad_tol: f64,
    step_tol: f64,
    chi2_tol: f64,
    max_lambda: f64,
    init_lambda: f64,
}

impl Default for GNparams {
    fn default() -> Self {
        Self {
            max_iter: 20,
            grad_tol: 1e-8,
            step_tol: 1e-8,
            chi2_tol: 1e-8,
            max_lambda: 1e9,
            init_lambda: 1e-6,
        }
    }
}

impl SolverAlgTrait for LM {
    type Opts = LMparams;
}

impl SolverAlgTrait for GN {
    type Opts = GNparams;
}

impl SolverTraits<GN> for GraphSolver {
    fn solve(&mut self, opts: GNparams) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();

        let gn = opts;
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.base.get_chi2();
        s.now_and_reset("build_finished");

        for iter in 0..gn.max_iter {
            self.sparse_ws.as_mut().unwrap().reset_val();
            self.linearize();

            let max_abs_gradient = self
                .sparse_ws
                .as_ref()
                .unwrap()
                .neg_grad
                .iter()
                .map(|t| t.abs())
                .fold(0.0, f64::max);

            if max_abs_gradient < gn.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            {
                let sparse_ws = self.sparse_ws.as_mut().unwrap();
                sparse_ws.solve();
            }

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            let mut nm = self.base.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);

            if new_chi2 < curr_chi2 {
                if curr_chi2 - new_chi2 < gn.chi2_tol {
                    curr_chi2 = new_chi2;
                    println!("GN exit, condition 2");
                    break;
                }

                self.base.vertices = nm;
                self.print_info_extra();
                curr_chi2 = new_chi2;

                // println!("{iter}, {curr_chi2}");
            } else {
                // println!("GN exit, condition 3 (no improvement)");
                break;
            }
        }

        SolveResult {
            chi: curr_chi2,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraits<LM> for GraphSolver {
    fn solve(&mut self, opts: LMparams) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        let lm = opts;
        let mut lambda = lm.init_lambda;

        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.base.get_chi2();
        s.now_and_reset(">>>build stage");

        let mut sf = SillyTimer::new("full loop----------------");
        for n in 0..lm.max_iter {
            let mut s = SillyTimer::new("iter");

            self.sparse_ws.as_mut().unwrap().reset_val();
            s.now_and_reset("reset");

            self.linearize();
            s.now_and_reset("linearize");

            let max_abs_gradient = self
                .sparse_ws
                .as_mut()
                .unwrap()
                .neg_grad
                .iter()
                .map(|t| t.abs())
                .fold(0.0, f64::max);

            if max_abs_gradient < lm.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            {
                let hessian = &mut self.sparse_ws.as_mut().unwrap().mat;
                for i in 0..hessian.nrows() {
                    if let Some(element) = hessian.get_mut(i, i) {
                        *element += lambda;
                    }
                }
            }

            let sparse_ws = self.sparse_ws.as_mut().unwrap();
            sparse_ws.solve();

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            s.now_and_reset("solve");
            let mut nm = self.base.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);
            s.now_and_reset("system clone");

            if new_chi2 < curr_chi2 {
                self.base.vertices = nm;
                lambda /= 10.0;
                sf.now_and_reset("update done------------");

                if curr_chi2 - new_chi2 < lm.chi2_tol {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }

                curr_chi2 = new_chi2;

                // println!("{n} , {curr_chi2} , {lambda}");
            } else {
                lambda *= 10.0;
                if lambda > lm.max_lambda {
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::MaxLambda,
                    };
                }
            }
        }
        SolveResult {
            chi: curr_chi2,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraitsInterface for GraphSolver {
    fn get_chi2(&self) -> f64 {
        self.base.get_chi2()
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.add_vertex_i(i, in_)
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.add_edge_i(i, in_)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.add_vertex(in_)
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.add_edge(in_)
    }

    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        SolverBase::query_vertices_static(vertices, indices)
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        self.base.query_vertices(indices)
    }

    fn get_vertex_id(&self) -> usize {
        self.base.get_vertex_id()
    }

    fn get_edge_id(&self) -> usize {
        self.base.get_edge_id()
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.update_delta(delta)
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        self.base.get_residual_i()
    }

    fn get_residual(&self) -> na::DVector<f64> {
        self.base.get_residual()
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.base.prune_graph_less_than(max_vertex);
    }

    fn compute_all_jacobians(&mut self) {
        Self::compute_all_jacobians(self)
    }

    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.get_edges_by_vertex(vertex_id)
    }
}

pub struct BayesSolver<'a> {
    pub base: &'a mut SolverBase,
}

impl BayesSolver<'_> {
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        self.base.get_vertex_mut(id)
    }

    pub fn perform_math_magic(
        &self,
        factors: Vec<Box<dyn EdgeTrait>>,
        curr_id: usize,
    ) -> (MarginalEdge, GaussianConditional) {
        let mut variables = HashSet::new();
        variables.insert(curr_id);
        for f in &factors {
            for v_id in f.get_vertices() {
                variables.insert(v_id);
            }
        }

        let mut sorted_vars: Vec<usize> = variables.into_iter().collect();
        sorted_vars.sort_unstable();

        if let Some(pos) = sorted_vars.iter().position(|&x| x == curr_id) {
            sorted_vars.swap(0, pos);
        }

        let mut offsets = HashMap::new();
        let mut total_dim = 0;
        for &v_id in &sorted_vars {
            let dim = self.base.vertices[&v_id].get_optim_size();
            offsets.insert(v_id, (total_dim, dim));
            total_dim += dim;
        }

        let target_dim = offsets[&curr_id].1;
        let separator_dim = total_dim - target_dim;

        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in &factors {
            let f_vars = f.get_vertices();
            let f_h = f.get_hessian();

            let expected_dim: usize = f_vars
                .iter()
                .map(|v_id| self.base.vertices[v_id].get_optim_size())
                .sum();

            assert!(
                f_h.is_square(),
                "Factor Hessian must be square! Got {}x{}",
                f_h.nrows(),
                f_h.ncols()
            );

            assert_eq!(
                f_h.nrows(),
                expected_dim,
                "Dimension mismatch in factor assembly"
            );

            let vvec = self.base.query_vertices(&f_vars);
            let f_b = f.get_b_vec(&vvec);

            let mut local_row_offset = 0;
            for &v_row in &f_vars {
                let (global_row, row_dim) = offsets[&v_row];
                let mut local_col_offset = 0;
                for &v_col in &f_vars {
                    let (global_col, col_dim) = offsets[&v_col];

                    let block = f_h.view((local_row_offset, local_col_offset), (row_dim, col_dim));
                    let mut v = big_h.view_mut((global_row, global_col), (row_dim, col_dim));
                    v += &block;

                    local_col_offset += col_dim;
                }
                let b_block = f_b.rows(local_row_offset, row_dim);
                let mut v = big_b.rows_mut(global_row, row_dim);
                v += &b_block;
                local_row_offset += row_dim;
            }
        }

        let h_tt = big_h.view((0, 0), (target_dim, target_dim));
        let h_ts = big_h.view((0, target_dim), (target_dim, separator_dim));
        let h_st = big_h.view((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.view((target_dim, target_dim), (separator_dim, separator_dim));

        let b_t = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        let mut h_tt_reg = h_tt.clone_owned();
        let eps = 1e-4 * h_tt_reg.diagonal().amax().max(1.0);
        for i in 0..h_tt_reg.nrows() {
            h_tt_reg[(i, i)] += eps;
        }

        let chol = h_tt_reg.cholesky().expect("Htt must be PSD");

        let g = chol.solve(&b_t);
        let G = chol.solve(&h_ts);

        let h_marginal = h_ss.into_owned() - (h_st * G);
        let b_marginal = b_s.into_owned() - (h_st * g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();

        (
            MarginalEdge {
                neighbor_ids: neighbor_ids.clone(),
                h_marginal,
                b_marginal,
                jac: na::DMatrix::identity(separator_dim, separator_dim),
            },
            GaussianConditional {
                target_id: curr_id,
                neighbor_ids,
                h_jj_inv: chol.inverse(),
                h_js: h_ts.into_owned(),
                b_j: b_t.into_owned(),
            },
        )
    }

    pub fn eliminate_one_3_2(&mut self, curr_id: usize) -> Option<GaussianConditional> {
        let (adj_edges_ids, adj_vertices_ids) = self.base.find_adjacent(curr_id);

        let mut adj_vertices_ids = adj_vertices_ids;
        adj_vertices_ids.remove(&curr_id);

        let mut factors_to_combine = Vec::new();
        for key in &adj_edges_ids {
            if let Some(f) = self.base.edges.remove(key) {
                factors_to_combine.push(f);
            }
        }

        assert!(adj_edges_ids.len() == factors_to_combine.len());

        if !factors_to_combine.is_empty() {
            let (new_factor, conditional) = self.perform_math_magic(factors_to_combine, curr_id);

            self.base.add_edge(new_factor);

            self.base.vertices.remove(&curr_id);

            return Some(conditional);
        }
        None
    }

    pub fn eliminate_all_3_1(&mut self) -> Vec<Option<GaussianConditional>> {
        let v_ids = self.base.compute_order();

        let mut net = Vec::<Option<GaussianConditional>>::default();

        for j in &v_ids {
            let sep = self.eliminate_one_3_2(*j);
            net.push(sep);
        }
        net
    }

    pub fn use_as_bayes_net_inference(&mut self) -> f64 {
        self.base.compute_all_jacobians();

        let vertex_ids: Vec<usize> = self.base.vertices.keys().cloned().collect();
        let mut vertices_updated: HashMap<usize, Box<dyn VertexTrait>> = self
            .base
            .vertices
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let edges_clone: HashMap<usize, Box<dyn EdgeTrait>> = self
            .base
            .edges
            .iter()
            .map(|(k, v)| (*k, v.clone()))
            .collect();

        let net = self.eliminate_all_3_1();

        let mut deltas: HashMap<usize, na::DVector<f64>> = HashMap::new();
        for cond in net.into_iter().rev() {
            let cond = match cond {
                Some(c) => c,
                None => continue,
            };

            let mut separator_delta = na::DVector::zeros(cond.h_js.ncols());
            let mut cursor = 0;

            for n_id in &cond.neighbor_ids {
                if let Some(d_neighbor) = deltas.get(n_id) {
                    let dim = d_neighbor.len();
                    separator_delta.rows_mut(cursor, dim).copy_from(d_neighbor);
                    cursor += dim;
                }
            }

            let rhs = &cond.b_j - (&cond.h_js * &separator_delta);
            let delta_j = cond.h_jj_inv * rhs;
            deltas.insert(cond.target_id, delta_j);
        }

        for key in &vertex_ids {
            if let Some(d) = deltas.get(key) {
                if let Some(vertex) = vertices_updated.get_mut(key) {
                    vertex.delta_update(d);
                }
            }
        }

        let curr_chi2 = {
            let mut acc = 0.0;
            for edge in edges_clone.values() {
                let ii = edge.get_vertices();
                let vvec: Vec<&dyn VertexTrait> = ii
                    .iter()
                    .map(|id| vertices_updated.get(id).map(|v| v.as_ref()).unwrap())
                    .collect();
                let r = edge.get_residual(&vvec);
                let i = edge.get_info();
                acc += (r.transpose() * i * r)[(0, 0)];
            }
            acc / 2.0
        };

        println!("Bayes net GN step: chi2 = {curr_chi2}");
        curr_chi2
    }
}

impl SolverTraitsInterface for BayesSolver<'_> {
    fn get_chi2(&self) -> f64 {
        self.base.get_chi2()
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.add_vertex_i(i, in_)
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.add_edge_i(i, in_)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.add_vertex(in_)
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.add_edge(in_)
    }

    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        SolverBase::query_vertices_static(vertices, indices)
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        self.base.query_vertices(indices)
    }

    fn get_vertex_id(&self) -> usize {
        self.base.get_vertex_id()
    }

    fn get_edge_id(&self) -> usize {
        self.base.get_edge_id()
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.update_delta(delta)
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        self.base.get_residual_i()
    }

    fn get_residual(&self) -> na::DVector<f64> {
        self.base.get_residual()
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.base.prune_graph_less_than(max_vertex)
    }

    fn compute_all_jacobians(&mut self) {
        self.base.compute_all_jacobians()
    }

    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.get_edges_by_vertex(vertex_id)
    }
}

#[derive(Default, Debug, Clone)]
pub struct JacobianWorkspace {
    data: HashMap<usize, JacobianElement>,
}

// LUT for jacobians in the global scheme
#[derive(Default, Debug, Clone)]
struct JacobianElement {
    data_j_v: Vec<(bool, Vec<usize>)>,
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::io::parse_to_solver,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn mit_bayes_1() {
        let mut s = parse_to_solver("./src/rsophus/io/data/MIT.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {}", initial_chi2);

        for i in 0..20 {
            let chi2 = s.use_as_bayes_net_inference();
            println!("{} , {}", i, chi2);
        }

        let final_chi2 = s.get_chi2();
        println!("Bayes after 20 iterations: chi2 = {}", final_chi2);
        // panic!();

        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={}, final={}",
            initial_chi2,
            final_chi2
        );
    }

    #[test]
    fn sphere_bayes() {
        let mut s = parse_to_solver("./src/rsophus/io/data/sphere.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        println!("initial chi2 = {}", initial_chi2);

        for i in 0..20 {
            let chi2 = s.use_as_bayes_net_inference();
            println!("{} , {}", i, chi2);
        }

        let final_chi2 = s.get_chi2();
        println!("Bayes after 20 iterations: chi2 = {}", final_chi2);

        assert!(
            final_chi2 < initial_chi2,
            "Bayes should improve chi2: initial={}, final={}",
            initial_chi2,
            final_chi2
        );
    }

    #[test]
    fn mit_vs_mit_bayes() {
        let mut s_lm: GraphSolver = parse_to_solver("./src/rsophus/io/data/MIT.g2o".to_string())
            .unwrap()
            .into();
        let gauge = *s_lm.base.vertices.keys().max().unwrap();
        let gauge_min = *s_lm.base.vertices.keys().min().unwrap();

        let v = s_lm.base.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s_lm.base.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s_lm.base.get_chi2();
        println!("initial chi2 = {:?}", initial_chi2);

        let s_lm2 = <GraphSolver as SolverTraits<LM>>::solve_default(&mut s_lm);
        let lm_chi2 = s_lm2.chi;
        println!("LM after 20 iterations: chi2 = {}", lm_chi2);

        let mut s_bayes = parse_to_solver("./src/rsophus/io/data/MIT.g2o".to_string()).unwrap();
        let v = s_bayes.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s_bayes.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let bayes_initial_chi2 = s_bayes.get_chi2();
        println!("Bayes initial chi2 = {}", bayes_initial_chi2);

        let bayes_chi2 = s_bayes.use_as_bayes_net_inference();
        println!("Bayes after 1 GN step: chi2 = {}", bayes_chi2);

        assert!(
            bayes_chi2 < bayes_initial_chi2,
            "Bayes step should improve chi2: initial={}, final={}",
            bayes_initial_chi2,
            bayes_chi2
        );

        println!(
            "Test passed: Bayes improves chi2 from {} to {}",
            bayes_initial_chi2, bayes_chi2
        );
    }
}
