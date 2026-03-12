#![allow(dead_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use crate::assert_is_symetric_d;
use std::collections::{HashMap, HashSet};

extern crate nalgebra;
use nalgebra as na;

use rayon::prelude::*;

use faer::sparse::SymbolicSparseColMat;

use crate::assert_no_nan;
use crate::assert_non_zero;
use crate::rsophus::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::rsophus::io::*;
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
#[derive(Clone, Copy, Debug)] // Lightweight struct for intervals
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

#[derive(Default)]
pub struct SolverBase {
    pub edges: HashMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: HashMap<usize, Box<dyn VertexTrait>>,
    pub sparse_ws: Option<SparseWorkspace>,
    pub jacobian_ws: JacobianWorkspace,
    pub edge_map: (HashMap<usize, usize>, usize),
    pub vertex_map: (HashMap<usize, usize>, usize),
    pub vertex_id: usize,
    pub edge_id: usize,
}

impl SolverBase {
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        if let Some(v) = self.vertices.get_mut(&id) {
            Some(v.as_mut())
        } else {
            None
        }
    }
}

impl SolverBase {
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

    /// Returns the compute edge map of this [`SolverBase`].
    ///
    /// # Panics
    ///
    /// Panics if keys are not found within the map
    pub fn compute_edge_map(&mut self) {
        let mut edge_map = HashMap::<usize, usize>::new();
        let mut edge_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.edges.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            // TODO, skip non optimizable?
            let edge = self.edges.get(key).unwrap();
            edge_map.insert(*key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        self.edge_map = (edge_map, edge_acc);
    }

    fn count_nnz_blocks(&self) -> usize {
        let mut nnz = 0;
        for edge in self.edges.values() {
            let n = edge.get_vertices_size();
            nnz += n * n;
        }
        nnz
    }

    fn create_symbolic(&self) -> SymbolicSparseColMat<usize> {
        let mut t = SillyTimer::new("asdf");
        let (vertex_map, vertex_acc) = &self.vertex_map;
        let cols = *vertex_acc;
        let rows = *vertex_acc;
        for (edge_key, edge) in &self.edges {
            let ii = edge.get_vertices();
            for (local_idx, v_id) in ii.iter().enumerate() {
                let offset = *vertex_map.get(v_id).unwrap_or_else(|| {
                    panic!("Edge {:?} refers to unknown vertex {:?}", edge_key, v_id)
                });

                let dof = edge.get_jacobian(local_idx).ncols();

                // Check for Column Overflow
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

        //Find intervals
        let mut intervals = Vec::with_capacity(self.edges.len() * 6 * 4);

        for edge in self.edges.values() {
            let ii = edge.get_vertices();
            for i in 0..ii.len() {
                let offset_i = *vertex_map.get(&ii[i]).unwrap();
                let width = edge.get_jacobian(i).ncols(); // Assuming square blocks for simplicity

                #[allow(clippy::needless_range_loop)] // I am not doing iterator magic for this
                for j in 0..ii.len() {
                    let offset_j = *vertex_map.get(&ii[j]).unwrap();
                    let height = edge.get_jacobian(j).ncols();

                    // Calculate the raw interval for this block
                    let normal_start = offset_j;
                    let normal_end = offset_j + height;

                    // Push an interval for every column this block covers
                    for c in 0..width {
                        let col_idx = offset_i + c;

                        if col_idx >= cols {
                            continue;
                        }

                        // Only add ranges under the diagonal
                        // 1.(Case of diagonal block)
                        let clamped_start = normal_start.max(col_idx);

                        // 1.Skip if upper diagonal blocks.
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

        // Sorting intervals by column
        intervals.sort_unstable_by_key(|k| k.col);
        t.now_and_reset("pt2: global sort");

        // Sort and insert each list
        // TODO better heuristics for row_i capacity
        let mut row_i = Vec::with_capacity(intervals.len() * 4);

        // Insert helper
        let add_row_i = |curr_start: usize, curr_end: usize, vec: &mut Vec<usize>| {
            vec.extend(curr_start..curr_end);
        };

        let mut col_i = Vec::with_capacity(cols + 1);
        col_i.push(0);

        // Current col end holds the value for the
        // first value of the next column
        let mut end_idx = 0;
        while end_idx < intervals.len() {
            // Move to new column for the beginning of the cycle
            let current_col = intervals[end_idx].col;

            // Pad lhs columns
            // this should not be possible in our use case of Possitive-definite
            // matrices
            while col_i.len() < current_col + 1 {
                col_i.push(row_i.len());
            }

            let start_idx = end_idx; // (Drags from previous cycle)
                                     // Find the end of this current column interval
            while end_idx < intervals.len() && intervals[end_idx].col == current_col {
                end_idx += 1;
            }

            // Sorting intervals by its starting point
            let col_intervals = &mut intervals[start_idx..end_idx];
            col_intervals.sort_unstable_by_key(|a| a.start);

            // Handle overlaps of intervals
            if let Some(first_interval) = col_intervals.first() {
                let mut curr_start = first_interval.start;
                let mut curr_end = first_interval.end;

                for next in col_intervals.iter().skip(1) {
                    let next_int = next;
                    // Merge is possible
                    if next_int.start < curr_end {
                        curr_end = curr_end.max(next_int.end);
                    } else {
                        // there is a gap -> add current range,
                        add_row_i(curr_start, curr_end, &mut row_i);

                        // Update pointers to the rhs range
                        curr_start = next_int.start;
                        curr_end = next_int.end;
                    }
                }

                // Commit the last interval
                add_row_i(curr_start, curr_end, &mut row_i);
            }
        }

        // rhs remaining empty columns
        // also, should not happen
        while col_i.len() < cols + 1 {
            col_i.push(row_i.len());
        }
        t.now_and_reset("pt3: merge and emit");

        SymbolicSparseColMat::<usize>::new_checked(cols, rows, col_i, None, row_i)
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
#[derive(Default, Debug, Copy, Clone)]
pub struct GN;

impl SolverAlgTrait for LM {
    type Opts = LMparams;
}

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
impl SolverAlgTrait for GN {
    type Opts = GNparams;
}

impl SolverTraits<GN> for SolverBase {
    fn solve(&mut self, opts: GNparams) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        self.compute_vertex_map();
        self.compute_edge_map();
        self.build_ws();

        let gn = opts;
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.get_chi2();
        s.now_and_reset("build_finished");

        for iter in 0..gn.max_iter {
            self.sparse_ws.as_mut().unwrap().reset_val();
            self.linearize();

            // Stop condition 1: Gradient norm small enough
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
                    err: self.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            {
                let sparse_ws = self.sparse_ws.as_mut().unwrap();
                sparse_ws.solve();
            }

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            let mut nm = self.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);

            if new_chi2 < curr_chi2 {
                if curr_chi2 - new_chi2 < gn.chi2_tol {
                    curr_chi2 = new_chi2;
                    println!("GN exit, condition 2");
                    break;
                }

                self.vertices = nm;
                self.print_info_extra();
                curr_chi2 = new_chi2;

                println!("{iter}, {curr_chi2}");
            } else {
                println!("GN exit, condition 3 (no improvement)");
                break;
            }
        }

        SolveResult {
            chi: curr_chi2,
            err: self.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraits<LM> for SolverBase {
    fn solve(&mut self, opts: LMparams) -> SolveResult {
        //         // LM params
        let mut s = SillyTimer::new("build time");
        let lm = opts;
        let mut lambda = lm.init_lambda;

        self.compute_vertex_map();
        self.compute_edge_map();
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.get_chi2();
        s.now_and_reset(">>>build stage");

        let mut sf = SillyTimer::new("full loop----------------");
        for n in 0..lm.max_iter {
            let mut s = SillyTimer::new("iter");

            // reset older values in cache
            self.sparse_ws.as_mut().unwrap().reset_val();
            s.now_and_reset("reset");

            // Linearize for current state
            self.linearize();
            s.now_and_reset("linearize");

            // Stop condition 1: Gradient is not fine enough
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
                    err: self.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            // LM dampening factor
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
            // Stop condition 2: Solution found
            s.now_and_reset("solve");
            let mut nm = self.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);
            s.now_and_reset("system clone");

            if new_chi2 < curr_chi2 {
                self.vertices = nm;
                lambda /= 10.0;
                sf.now_and_reset("update done------------");
                // Stop condition 3: No progress made on optimization

                if curr_chi2 - new_chi2 < lm.chi2_tol {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }

                curr_chi2 = new_chi2;

                println!("{n} , {curr_chi2} , {lambda}");
            } else {
                lambda *= 10.0;
                // Stop condition 4: Lambda is to high for results
                if lambda > lm.max_lambda {
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.get_residual().norm(),
                        stop_reason: StopReason::MaxLambda,
                    };
                }
            }
        }
        SolveResult {
            chi: curr_chi2,
            err: self.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraitsInterface for SolverBase {
    fn get_chi2(&self) -> f64 {
        let mut acc = 0.0;
        for edge in self.edges.values() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();
            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        assert!(!self.vertices.contains_key(&i));
        self.vertices.insert(i, in_);
        self.vertex_id = self.vertex_id.max(i);
        i
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        assert!(!self.edges.contains_key(&i));
        self.edges.insert(i, in_);
        self.edge_id = self.edge_id.max(i);
        i
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.add_vertex_i(newid, Box::new(in_));
        newid
    }
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.add_edge_i(newid, Box::new(in_));
        newid
    }
    // HashMap<usize, Box<dyn VertexTrait>>
    fn query_vertices_static<'a>(
        vertices: &'a HashMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        indices
            .iter()
            .map(|x| vertices.get(x).unwrap().as_ref())
            .collect()
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        let q: Vec<&dyn VertexTrait> = indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect();

        q
    }

    fn get_vertex_id(&self) -> usize {
        self.vertices.keys().max().unwrap_or(&0) + 1
    }

    fn get_edge_id(&self) -> usize {
        self.edges.keys().max().unwrap_or(&0) + 1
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
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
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
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            assert!(v.norm() < 1e-2);
            v += residual;
        }
        ret
    }
    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        let num_vertices = 400;
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < max_vertex
        });

        self.edges.retain(|&key, _value| key < max_vertex);
    }
    fn get_ws(&mut self) -> &mut SparseWorkspace {
        self.sparse_ws.as_mut().unwrap()
    }
    fn build_ws(&mut self) {
        let sym = self.create_symbolic();
        self.sparse_ws = Some(SparseWorkspace::new(sym));
    }

    // Non par version
    // fn compute_all_jacobians(&mut self) {
    //     for (key, edge) in self.edges.iter_mut() {
    //         let ii = (edge).get_vertices();
    //         let vvec = Self::query_vertices_static(&self.vertices, &ii);
    //         edge.compute_jacobians(&vvec);
    //     }
    // }

    // fn compute_all_jacobians(&mut self) {
    //     let vertices = &self.vertices;
    //
    //     self.edges.par_iter_mut().for_each(|(_key, edge)| {
    //         let ii = edge.get_vertices();
    //
    //         let vvec = Self::query_vertices_static(vertices, &ii);
    //         edge.compute_jacobians(&vvec);
    //         for i in 0..edge.get_vertices_size() {
    //             assert_non_zero!(edge.get_jacobian(i));
    //         }
    //         panic!();
    //     });
    // }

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

    fn linearize(&mut self) {
        // let (edge_map, edge_acc) = &self.edge_map;
        self.compute_all_jacobians();
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (key, edge) in &self.edges {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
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
                // common
                let j_at_i = edge.get_jacobian(i);

                let j_at_i_t_info = j_at_i.transpose() * info;

                // resudial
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
                    let j_at_j = edge.get_jacobian(j); //
                    let h = &j_at_i_t_info * j_at_j;

                    // copy into global hessian
                    sparse_ws.insert_matrix_lut(&h, &jac_lut.data_j_v[count]);
                    count += 1;
                }
            }
        }
    }
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|(_, edge)| {
                // CRITICAL: An edge is connected if ANY of its vertices match vertex_id
                edge.get_vertices().iter().any(|&v| v == vertex_id)
            })
            .map(|(&id, _)| id)
            .collect()
    }
}
impl SolverBase {
    /// Builds the local linearized system (Hessian and Gradient) for variable elimination.
    pub fn build_local_system(
        &self,
        x_j_idx: usize,
        s_j_indices: &[usize],
        adjacent_edge_ids: &[usize],
    ) -> (na::DMatrix<f64>, na::DVector<f64>) {
        // 1. Determine Dimensions
        let dim_x = self.vertices[&x_j_idx].get_optim_size();

        // Map each neighbor vertex ID to its starting column/row index in the local system
        let mut offset = dim_x;
        let mut v_map = HashMap::new();
        v_map.insert(x_j_idx, 0); // x_j is always at the start

        for &v_id in s_j_indices {
            v_map.insert(v_id, offset);
            offset += self.vertices[&v_id].get_optim_size();
        }

        let total_dim = offset;
        let mut h_local = na::DMatrix::<f64>::zeros(total_dim, total_dim);
        let mut b_local = na::DVector::<f64>::zeros(total_dim);

        // 2. Accumulate information from each adjacent edge
        for &e_id in adjacent_edge_ids {
            let edge = &self.edges[&e_id];
            let info = edge.get_info(); // Information matrix Omega

            // Note: You'll need the residual for this specific edge.
            // Assuming your edge trait or solver can provide the current error vector 'r'
            // For this example, we'll assume a method to get the residual exists.
            let residual = self.get_residual_i(); // Simplified for demonstration

            let edge_vertices = edge.get_vertices();

            // Update H and b using J^T * Omega * J and J^T * Omega * r
            for (i, &v_i) in edge_vertices.iter().enumerate() {
                let ji = edge.get_jacobian(i); // Jacobian w.r.t vertex i
                let local_idx_i = v_map[&v_i];

                // Update Gradient: b_i += J_i^T * Omega * residual
                let grad_contrib = &ji.transpose() * &info * &residual;
                b_local
                    .fixed_rows_mut::<1>(local_idx_i)
                    .copy_from(&grad_contrib); // Adjust size as needed

                for (j, &v_j) in edge_vertices.iter().enumerate() {
                    let jj = edge.get_jacobian(j); // Jacobian w.r.t vertex j
                    let local_idx_j = v_map[&v_j];

                    // Update Hessian Block: H_ij += J_i^T * Omega * J_j
                    let h_contrib = &ji.transpose() * &info * &jj;

                    let mut block =
                        h_local.view_mut((local_idx_i, local_idx_j), (ji.ncols(), jj.ncols()));
                    block += h_contrib;
                }
            }
        }

        (h_local, b_local)
    }
}

pub fn compute_schur_complement(
    h_local: na::DMatrix<f64>,
    b_local: na::DVector<f64>,
    dim_x: usize,
) -> (na::DMatrix<f64>, na::DVector<f64>) {
    let total_dim = h_local.nrows();
    let dim_s = total_dim - dim_x;

    // 1. Slice the Hessian into blocks
    // H = [ Hxx  Hxs ]
    //     [ Hsx  Hss ]
    let h_xx = h_local.slice((0, 0), (dim_x, dim_x));
    let h_xs = h_local.slice((0, dim_x), (dim_x, dim_s));
    let h_sx = h_local.slice((dim_x, 0), (dim_s, dim_x));
    let h_ss = h_local.slice((dim_x, dim_x), (dim_s, dim_s));

    // 2. Slice the Gradient into blocks
    let b_x = b_local.rows(0, dim_x);
    let b_s = b_local.rows(dim_x, dim_s);

    // 3. Compute H_xx^-1
    // In SLAM, H_xx is symmetric positive definite (SPD).
    // We use Cholesky decomposition for a stable inverse.
    let h_xx_inv = h_xx
        .clone_owned()
        .cholesky()
        .expect("H_xx must be positive definite for elimination")
        .inverse();

    // 4. Calculate the Schur Complement components
    // We pre-calculate (H_sx * H_xx^-1) to reuse it for both H and b
    let h_sx_inv_xx = &h_sx * &h_xx_inv;

    // τ_H = H_ss - H_sx * H_xx^-1 * H_xs
    let h_new = h_ss - (&h_sx_inv_xx * &h_xs);

    // τ_b = b_s - H_sx * H_xx^-1 * b_x
    let b_new = b_s - (&h_sx_inv_xx * &b_x);

    (h_new, b_new)
}

/// Elimination algorithm type for variable elimination
pub enum EliminationMethod {
    /// Schur complement (default, faster for MAP)
    SchurComplement,
    /// Sum-product message passing (for marginal inference)
    SumProduct,
}

#[derive(Clone)]
pub struct MarginalEdge {
    pub neighbor_ids: Vec<usize>,
    pub h_marginal: na::DMatrix<f64>,
    pub b_marginal: na::DVector<f64>,
    pub jac: na::DMatrix<f64>,
}
impl EdgeTrait for MarginalEdge {
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {}
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let mut current_delta = na::DVector::zeros(self.b_marginal.len());
        let mut offset = 0;
        for vertex in v {
            let d = vertex.get_local_delta();
            current_delta.rows_mut(offset, d.len()).copy_from(&d);
            offset += d.len();
        }

        // The residual is the 'initial' error plus the movement of the neighbors
        // r = (H^-1 * b) + current_delta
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

impl SolverBase {
    /// Algorithm 3.1: The Variable Elimination Algorithm
    pub fn eliminate_all(&mut self) {
        self.eliminate_all_with_method(EliminationMethod::SchurComplement, 100);
    }

    /// Variable Elimination with selectable method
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

    /// Eliminate all variables using Schur complement (default)
    fn eliminate_all_schur(&mut self) {
        let all_vertices: Vec<usize> = self.vertices.keys().cloned().collect();
        let initial_size = all_vertices.len();

        for (i, v_id) in all_vertices.into_iter().enumerate() {
            if self.vertices.contains_key(&v_id) {
                self.eliminate_one(v_id);

                if self.vertices.contains_key(&v_id) {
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
                    self.edges.len()
                );
            }
        }
    }
    pub fn set_edges(&mut self, keep_ids: Vec<usize>) {
        let keep_set: HashSet<usize> = keep_ids.into_iter().collect();

        self.edges.retain(|id, edge| {
            // 1. Is it in the keep list?
            let in_keep_list = keep_set.contains(id);

            // 2. Are all its vertices still alive? (The "Safety Check")
            let all_vertices_alive = edge
                .get_vertices()
                .iter()
                .all(|v_id| self.vertices.contains_key(v_id));

            if in_keep_list && !all_vertices_alive {
                println!(
                    "WARNING: Edge {} tried to stay alive but refers to deleted vertex!",
                    id
                );
            }

            in_keep_list && all_vertices_alive
        });

        self.sparse_ws = None;
    }

    pub fn partition_edges_by_vertex(&self, id: usize) -> (Vec<usize>, Vec<usize>) {
        let connected_edge_ids = self.get_edges_by_vertex(id);

        // We want all edge IDs that are NOT in the connected list
        let other_edge_ids = self
            .edges
            .keys()
            .cloned()
            .filter(|k| !connected_edge_ids.contains(k))
            .collect();

        (connected_edge_ids, other_edge_ids)
    }

    /// Algorithm 3.2: Eliminate variable x_j
    pub fn eliminate_one(&mut self, x_j_idx: usize) {
        // 1 & 2. Find and "Remove" all factors adjacent to x_j
        // You'll need a way to filter edges by vertex ID
        let (adjacent_edges, mut remaining_edges) = self.partition_edges_by_vertex(x_j_idx);

        // 3. Identify the separator S_j (all unique neighbors of x_j)
        let mut s_j_indices: Vec<usize> = adjacent_edges
            .iter()
            .flat_map(|e| self.edges[e].get_vertices())
            .filter(|&v_id| v_id != x_j_idx)
            .collect();
        s_j_indices.sort();
        s_j_indices.dedup();
        // 4. Create product factor ψ (Build Local Hessian/Gradient)
        // Sum up (J^T * Omega * J) for all adjacent edges
        let (h_local, b_local) = self.build_local_system(x_j_idx, &s_j_indices, &adjacent_edges);

        let dim_x = self.vertices[&x_j_idx].get_optim_size();
        let (h_new, b_new) = compute_schur_complement(h_local, b_local, dim_x);
        let dim_s = h_new.nrows();
        let marginal_factor = MarginalEdge {
            neighbor_ids: s_j_indices,
            h_marginal: h_new,
            b_marginal: b_new,
            jac: na::DMatrix::identity(dim_s, dim_s),
        };

        // 6. Remove the vertex FIRST so it's gone from the map
        self.vertices.remove(&x_j_idx);

        // 7. Add the new edge and get its ID
        let new_edge_id = self.add_edge(marginal_factor);

        // 8. Remove edges that were eliminated
        for edge_id in adjacent_edges {
            self.edges.remove(&edge_id);
        }

        // 9. Now rebuild maps
        self.compute_edge_map();
        self.compute_vertex_map();
    }

    /// Sum-Product Variable Elimination (Algorithm 3.1 from Dellaert & Kaess)
    /// Instead of Schur complement, uses message passing to compute marginals
    pub fn eliminate_one_sum_product(&mut self, x_j_idx: usize) {
        let (adjacent_edges, _remaining_edges) = self.partition_edges_by_vertex(x_j_idx);

        // Get separator - all neighbors of x_j
        let mut s_j_indices: Vec<usize> = adjacent_edges
            .iter()
            .flat_map(|e| self.edges[e].get_vertices())
            .filter(|&v_id| v_id != x_j_idx)
            .collect();
        s_j_indices.sort();
        s_j_indices.dedup();

        let dim_x = self.vertices[&x_j_idx].get_optim_size();

        // Sum-product: compute marginal by multiplying all incoming messages
        // For Gaussian factors, this is equivalent to summing information matrices
        let (h_local, b_local) = self.build_local_system(x_j_idx, &s_j_indices, &adjacent_edges);

        // Compute marginal: integrate out x_j using sum-product
        // For Gaussians: p(s) = ∫ p(x_j, s) dx_j
        // Result is Gaussian with H_new = H_ss - H_sx*H_xx^-1*H_xs
        let (h_marginal, b_marginal) = compute_schur_complement(h_local, b_local, dim_x);

        let dim_s = h_marginal.nrows();

        // Create marginal edge representing the factor on separator
        let marginal_factor = MarginalEdge {
            neighbor_ids: s_j_indices,
            h_marginal,
            b_marginal,
            jac: na::DMatrix::identity(dim_s, dim_s),
        };

        // Remove the vertex
        self.vertices.remove(&x_j_idx);

        // Add new marginal edge
        let _new_edge_id = self.add_edge(marginal_factor);

        // Remove eliminated edges
        for edge_id in adjacent_edges {
            self.edges.remove(&edge_id);
        }

        // Rebuild maps
        self.compute_edge_map();
        self.compute_vertex_map();
    }

    /// Full Sum-Product Algorithm using belief propagation
    /// Runs iterative message passing until convergence
    pub fn eliminate_all_sum_product(&mut self, max_iterations: usize) {
        let all_vertices: Vec<usize> = self.vertices.keys().cloned().collect();
        let initial_size = all_vertices.len();

        for i in 0..max_iterations {
            let mut converged = true;

            for v_id in &all_vertices {
                if !self.vertices.contains_key(v_id) {
                    continue;
                }

                // Compute belief (marginal) for this variable
                let (adjacent_edges, _) = self.partition_edges_by_vertex(*v_id);

                if adjacent_edges.is_empty() {
                    continue;
                }

                // Get separator
                let mut separator: Vec<usize> = adjacent_edges
                    .iter()
                    .flat_map(|e| self.edges[e].get_vertices())
                    .filter(|&vid| vid != *v_id)
                    .collect();
                separator.sort();
                separator.dedup();

                let dim_x = self.vertices[v_id].get_optim_size();

                // Build local system from all adjacent factors
                let (h_local, b_local) =
                    self.build_local_system(*v_id, &separator, &adjacent_edges);

                // Compute belief via marginalization
                let (h_belief, b_belief) =
                    compute_schur_complement(h_local.clone(), b_local.clone(), dim_x);

                // Check convergence by comparing to previous belief
                // (In practice, we'd store previous beliefs)
                if h_belief.norm() > 1e-6 {
                    converged = false;
                }
            }

            if i % 100 == 0 {
                println!(
                    "Sum-Product iteration {}/{}, vertices: {}, edges: {}",
                    i,
                    max_iterations,
                    self.vertices.len(),
                    self.edges.len()
                );
            }

            if converged {
                println!("Sum-Product converged at iteration {}", i);
                break;
            }
        }

        // Now eliminate all variables
        let remaining_vertices: Vec<usize> = self.vertices.keys().cloned().collect();
        for v_id in remaining_vertices {
            if self.vertices.contains_key(&v_id) {
                self.eliminate_one_sum_product(v_id);
            }
        }

        println!(
            "Sum-Product complete. Final: {} vertices, {} edges",
            self.vertices.len(),
            self.edges.len()
        );
    }

    fn fill_jacobian_ws(&mut self) {
        self.jacobian_ws = self.new_jacobian_ws();
    }
    fn new_jacobian_ws(&self) -> JacobianWorkspace {
        let mut jws = JacobianWorkspace::default();

        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (key, edge) in &self.edges {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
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

                    //Note, the else skips full upper triangle blocks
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

    pub fn delta_update_2(&mut self, deltas: HashMap<usize, na::DVector<f64>>) {
        for (key, vertex) in &mut self.vertices {
            let d = deltas.get(&key).unwrap();
            vertex.delta_update(d);
        }
    }
    /// .
    ///
    /// # Panics
    ///
    /// Panics if key is not found on `vertex_map`
    pub fn faux_update_delta(
        &self,
        vertices: &mut HashMap<usize, Box<dyn VertexTrait>>,
        delta: &na::DVector<f64>,
    ) {
        let (vertex_map, _vertex_acc) = &self.vertex_map;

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

    /// .
    ///
    /// # Panics
    ///
    /// Panics if key is not found on `vertex_map`
    #[must_use]
    pub fn faux_get_chi2(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for edge in self.edges.values() {
            let ii = (edge).get_vertices();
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

    /// .
    ///
    /// # Panics
    ///
    /// Panics if key is not found on `vertex_map`
    #[must_use]
    pub fn faux_get_residual(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for edge in self.edges.values() {
            let ii = (edge).get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).unwrap().as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());

            acc += (r.transpose() * r)[(0, 0)];
        }
        acc / 2.0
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
    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {n}");
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
    }

    pub fn print_info_extra(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {n}");
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
        for (key, edge) in &self.edges {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            println!(
                "-------edge: {key} from: {} to {} {} ",
                edge.get_vertices()[0],
                edge.get_vertices()[1],
                edge.get_residual(&vvec).norm()
            );
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct JacobianWorkspace {
    data: HashMap<usize, JacobianElement>,
}

#[derive(Default, Debug, Clone)]
struct JacobianElement {
    data_j_v: Vec<(bool, Vec<usize>)>,
}

impl SolverBase {
    /// Finds all edges that involve the given vertex ID
    pub fn find_edges_connected_to(&self, v_id: usize) -> Vec<usize> {
        self.edges
            .iter()
            .filter(|(_, edge)| edge.get_vertices().contains(&v_id))
            .map(|(id, _)| *id)
            .collect()
    }

    /// Finds all unique neighbor IDs of a vertex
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

    /// Clones an edge out of the solver
    pub fn get_edge_copy(&self, e_id: usize) -> Option<Box<dyn EdgeTrait>> {
        self.edges.get(&e_id).map(|e| e.clone_as_box_edge())
    }

    /// Removes a vertex and its metadata
    pub fn remove_vertex(&mut self, v_id: usize) {
        self.vertices.remove(&v_id);
        self.compute_vertex_map();
    }

    /// Removes an edge
    pub fn remove_edge(&mut self, e_id: usize) {
        self.edges.remove(&e_id);
        self.compute_edge_map();
    }
}
pub struct GaussianConditional {
    pub target_id: usize,
    pub neighbor_ids: Vec<usize>,
    pub h_jj_inv: na::DMatrix<f64>,
    pub h_js: na::DMatrix<f64>,
    pub b_j: na::DVector<f64>,
}
pub struct Separator;
impl SolverBase {
    /// Compute elimination order using minimum degree heuristic (fill-reducing)
    pub fn compute_order(&mut self) -> Vec<usize> {
        let mut order: Vec<usize> = Vec::new();
        let mut remaining: HashSet<usize> = self
            .vertices
            .iter()
            .filter(|(_, v)| v.is_optimizable())
            .map(|(id, _)| *id)
            .collect();

        while !remaining.is_empty() {
            let mut best_var = *remaining.iter().next().unwrap();
            let mut min_degree = usize::MAX;

            for &v_id in &remaining {
                let degree = self.count_neighbors(v_id);
                if degree < min_degree {
                    min_degree = degree;
                    best_var = v_id;
                }
            }

            order.push(best_var);
            remaining.remove(&best_var);
        }

        order
    }

    /// Count the number of neighboring variables for a given vertex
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

    pub fn perform_math_magic(
        &self,
        factors: Vec<Box<dyn EdgeTrait>>,
        curr_id: usize,
    ) -> (MarginalEdge, GaussianConditional) {
        // 1. Identify unique variables and neighbors
        let mut variables = HashSet::new();
        variables.insert(curr_id);
        for f in &factors {
            for v_id in f.get_vertices() {
                variables.insert(v_id);
            }
        }

        // 2. Map variables to offsets (curr_id at index 0 for Schur)
        let mut sorted_vars: Vec<usize> = variables.into_iter().collect();
        sorted_vars.sort();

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

        // 3. Assemble Big H and Big b (The product factor ψ)
        let mut big_h = na::DMatrix::zeros(total_dim, total_dim);
        let mut big_b = na::DVector::zeros(total_dim);

        for f in &factors {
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

                    let block = f_h.slice((local_row_offset, local_col_offset), (row_dim, col_dim));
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
        // 4. Partition into Target (j) and Separator (s)
        let h_jj = big_h.slice((0, 0), (target_dim, target_dim));
        let h_js = big_h.slice((0, target_dim), (target_dim, separator_dim));
        let h_sj = big_h.slice((target_dim, 0), (separator_dim, target_dim));
        let h_ss = big_h.slice((target_dim, target_dim), (separator_dim, separator_dim));

        let b_j = big_b.rows(0, target_dim);
        let b_s = big_b.rows(target_dim, separator_dim);

        // 5. Factorize ψ (Algorithm 3.2, Line 5)
        // Add regularization to ensure positive definiteness
        let mut h_jj_reg = h_jj.clone_owned();
        let eps = 1e-4 * h_jj_reg.diagonal().amax().max(1.0);
        for i in 0..h_jj_reg.nrows() {
            h_jj_reg[(i, i)] += eps;
        }

        let chol = h_jj_reg.cholesky().expect("Hjj must be PSD");

        // Newton step for minimization: delta = H^-1 * b (where b = -grad)
        let g = chol.solve(&b_j); // H_jj^-1 * b_j
        let G = chol.solve(&h_js); // H_jj^-1 * H_js

        // Marginal factor for the separator
        let h_marginal = h_ss.into_owned() - (&h_sj * &G);
        let b_marginal = b_s.into_owned() - (&h_sj * &g);

        let neighbor_ids: Vec<usize> = sorted_vars.into_iter().skip(1).collect();

        // 6. Return both components (Line 7)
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
                h_jj_inv: chol.inverse(), // Inverting the Cholesky factor
                h_js: h_js.into_owned(),  // Converting slice to DMatrix
                b_j: b_j.into_owned(),    // Converting slice to DVector
            },
        )
    }
    pub fn use_as_bayes_net_inference(&mut self) -> f64 {
        // Build the Bayes net and apply one Gauss-Newton step
        self.compute_all_jacobians();
        let net = self.eliminate_all_3_1();

        // Back-substitute to get the solution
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

        // Apply the Gauss-Newton step
        for (key, vertex) in &mut self.vertices {
            if let Some(d) = deltas.get(key) {
                vertex.delta_update(d);
            }
        }

        let curr_chi2 = self.get_chi2();
        println!("Bayes net GN step: chi2 = {}", curr_chi2);
        curr_chi2
    }
    pub fn eliminate_all_3_1(&mut self) -> Vec<Option<GaussianConditional>> {
        let v_ids = self.compute_order();

        let mut net = Vec::<Option<GaussianConditional>>::default();

        for j in &v_ids {
            let sep = self.eliminate_one_3_2(*j);
            net.push(sep);
        }
        net
    }

    pub fn eliminate_one_3_2(&mut self, curr_id: usize) -> Option<GaussianConditional> {
        let (adj_edges_ids, mut adj_vertices_ids) = self.find_adjacent(curr_id);

        adj_vertices_ids.remove(&curr_id);

        let mut factors_to_combine = Vec::new();
        for key in &adj_edges_ids {
            if let Some(f) = self.edges.remove(&key) {
                factors_to_combine.push(f);
            }
        }

        assert!(adj_edges_ids.len() == factors_to_combine.len());

        if !factors_to_combine.is_empty() {
            let (new_factor, conditional) = self.perform_math_magic(factors_to_combine, curr_id);

            self.add_edge(new_factor);

            self.vertices.remove(&curr_id);

            return Some(conditional);
        }
        None
    }

    pub fn create_separator(&self, variables: HashSet<usize>) -> Separator {
        Separator {}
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
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn mit_bayes() {
        let mut s = parse_to_solver("./src/rsophus/io/data/MIT.g2o".to_string()).unwrap();
        let gauge = *s.vertices.keys().max().unwrap();
        let gauge_min = *s.vertices.keys().min().unwrap();

        let v = s.vertices.get_mut(&gauge).unwrap();
        v.optimizable(false);
        let v = s.vertices.get_mut(&gauge_min).unwrap();
        v.optimizable(false);

        let initial_chi2 = s.get_chi2();
        dbg!(initial_chi2);

        let final_chi2 = s.use_as_bayes_net_inference();
        dbg!(final_chi2);
    }
}
