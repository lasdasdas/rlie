#![allow(dead_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::collections::HashMap;

extern crate nalgebra;
use nalgebra as na;

use rayon::prelude::*;

use faer::sparse::SymbolicSparseColMat;

use crate::assert_no_nan;
use crate::rsophus::edges::edge::EdgeTrait;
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
    /// Returns the compute vertex map of this [`SolverBase`].
    ///
    /// # Panics
    ///
    /// Panics if keys are not found within the map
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

                        // Only add ranges under the diagonal
                        // 1.(Case of diagonal block)
                        let clamped_start = normal_start.max(col_idx);

                        // 1.Skip if upper diagonal blocks.
                        if clamped_start < normal_end {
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
            while col_i.len() <= current_col {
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
        while col_i.len() <= cols {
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
        self.vertex_id = self.vertex_id.max(newid);
        self.add_vertex_i(newid, Box::new(in_));
        newid
    }
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edge_id = self.edge_id.max(newid);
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
        // TODO CHECK IF EXISTS
        self.vertex_id + 1
    }

    fn get_edge_id(&self) -> usize {
        // TODO CHECK IF EXISTS
        self.edge_id + 1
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

    fn compute_all_jacobians(&mut self) {
        let vertices = &self.vertices;

        self.edges.par_iter_mut().for_each(|(_key, edge)| {
            let ii = edge.get_vertices();

            let vvec = Self::query_vertices_static(vertices, &ii);
            edge.compute_jacobians(&vvec);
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
}

impl SolverBase {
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
