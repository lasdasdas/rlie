#![allow(dead_code)]
use std::collections::HashMap;

extern crate nalgebra;
use nalgebra as na;

use rayon::prelude::*;

use faer::sparse::SymbolicSparseColMat;
use std::collections::BTreeSet;

use crate::assert_no_nan;
use crate::rsophus::edges::edge::EdgeTrait;
use crate::rsophus::solvers::solver_traits::*;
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
    pub fn compute_vertex_map(&mut self) {
        let mut vertex_map = HashMap::<usize, usize>::new();
        let mut vertex_acc = 0;

        let mut sorted_keys: Vec<&usize> = self.vertices.keys().collect();
        sorted_keys.sort();

        for key in sorted_keys {
            let vertex = self.vertices.get(key).unwrap();
            vertex_map.insert(*key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        self.vertex_map = (vertex_map, vertex_acc);
    }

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
        for (_key, edge) in self.edges.iter() {
            let n = edge.get_vertices_size();
            nnz += n * n;
        }
        nnz
    }

    fn approx_nnz_alloc(&self) -> usize {
        let mut nnz = 0;
        for (_key, edge) in self.edges.iter() {
            let n = edge.get_vertices_size();
            for i in 0..n {
                for j in i..n {
                    let sh = edge.get_hessian_shape(i, j);
                    nnz += sh.0 * sh.1;
                }
            }
        }
        nnz
    }
    fn create_symbolic(&self) -> SymbolicSparseColMat<usize> {
        // Part 1: find the sparsity pattern in tree format
        let mut bt = BTreeSet::<(usize, usize)>::new();
        // let (_edge_map, _edge_acc) = &self.edge_map;
        // let (vertex_map, _vertex_acc) = self.get_vertex_map();
        let (vertex_map, _vertex_acc) = &self.vertex_map;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

            let info = edge.get_info();
            for i in 0..ii.len() {
                let j_at_i = &j_vec[i];
                let j_at_i_t_info = j_at_i.transpose() * info;
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    let j_at_j = &j_vec[j]; // 
                    let h = &j_at_i_t_info * j_at_j;

                    let offset_j = vertex_map.get(&ii[j]).unwrap();
                    for hi in 0..h.nrows() {
                        for hj in 0..h.ncols() {
                            if offset_i + hi < offset_j + hj {
                                continue;
                            }
                            // bt.insert((*offset_i + hi, *offset_j + hj));
                            bt.insert((*offset_j + hj, *offset_i + hi));
                        }
                    }

                    // if i != j {
                    //     let h = h.transpose();
                    //     for hi in 0..h.nrows() {
                    //         for hj in 0..h.ncols() {
                    //             bt.insert((*offset_i + hj, *offset_j + hi));
                    //         }
                    //     }
                    // }
                }
            }
        }

        // // Part 2: Construct col and row vectors
        let cols = _vertex_acc;
        let rows = _vertex_acc;
        //
        let mut row_i = Vec::<usize>::with_capacity(bt.len());
        let mut col_i = Vec::<usize>::with_capacity(cols + 1);
        col_i.push(0);
        let mut current_col = 0;

        for &(col, row) in bt.iter() {
            while current_col < col {
                col_i.push(row_i.len());
                current_col += 1;
            }
            row_i.push(row);
        }

        while current_col < *cols {
            col_i.push(row_i.len());
            current_col += 1;
        }

        // Part 3: Construct in parts
        SymbolicSparseColMat::<usize>::new_checked(*cols, *rows, col_i, None, row_i)
    }

    // fn create_symbolic(&self) -> SymbolicSparseColMat<usize> {
    //     let mut blocks = Vec::<Block>::with_capacity(self.count_nnz_blocks());
    //     let (vertex_map, _vertex_acc) = &self.vertex_map;
    //
    //     for (_key, edge) in self.edges.iter() {
    //         let ii = edge.get_vertices();
    //         let vvec = self.query_vertices(&ii);
    //
    //         let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);
    //
    //         for (i, &v_idx_i) in ii.iter().enumerate() {
    //             let offset_i = *vertex_map.get(&v_idx_i).unwrap();
    //             let dim_i = j_vec[i].ncols();
    //
    //             for (j, &v_idx_j) in ii.iter().enumerate() {
    //                 let offset_j = *vertex_map.get(&v_idx_j).unwrap();
    //                 if offset_j > offset_i {
    //                     continue;
    //                 }
    //                 let dim_j = j_vec[j].ncols();
    //
    //                 blocks.push(Block {
    //                     col_start: offset_j,
    //                     row_start: offset_i,
    //                     width: dim_j,
    //                     height: dim_i,
    //                 });
    //
    //                 if i != j {
    //                     blocks.push(Block {
    //                         col_start: offset_i,
    //                         row_start: offset_j,
    //                         width: dim_i,
    //                         height: dim_j,
    //                     });
    //                 }
    //             }
    //         }
    //     }
    //
    //     blocks.sort_unstable();
    //     blocks.dedup();
    //
    //     let total_cols = *_vertex_acc;
    //     let total_rows = *_vertex_acc;
    //
    //     let mut col_ptr = Vec::<usize>::with_capacity(total_cols + 1);
    //     col_ptr.push(0);
    //
    //     let estimated_nnz = self.approx_nnz_alloc();
    //     let mut row_idx = Vec::<usize>::with_capacity(estimated_nnz);
    //
    //     let mut block_idx = 0;
    //     let mut active_blocks: Vec<Block> = Vec::with_capacity(16); // Usually small
    //
    //     for c in 0..total_cols {
    //         active_blocks.retain(|b| c < (b.col_start + b.width));
    //
    //         while block_idx < blocks.len() && blocks[block_idx].col_start == c {
    //             active_blocks.push(blocks[block_idx]);
    //             block_idx += 1;
    //         }
    //
    //         active_blocks.sort_unstable_by_key(|b| b.row_start);
    //
    //         for b in &active_blocks {
    //             for r in 0..b.height {
    //                 if b.col_start + c > b.row_start + r {
    //                     continue;
    //                 }
    //                 row_idx.push(b.row_start + r);
    //             }
    //         }
    //
    //         col_ptr.push(row_idx.len());
    //     }
    //     SymbolicSparseColMat::<usize>::new_checked(total_cols, total_rows, col_ptr, None, row_idx)
    // }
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

            let sparse_ws = &mut self.sparse_ws.as_mut().unwrap();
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

impl SolverBase {
    fn calc_adjacency(&mut self) {
        let mut a = HashMap::<usize, usize>::default();

        for key in self.vertices.keys() {
            a.insert(*key, 0);
        }
        for (_key, e) in self.edges.iter() {
            let ii = e.get_vertices();

            for i in ii {
                *a.get_mut(&i).unwrap() += 1;
            }
        }
    }
}

impl SolverTraitsInterface for SolverBase {
    fn get_chi2(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();
            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

    fn get_mahalobis(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)].sqrt();
        }
        acc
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
        dbg!(self.vertex_id);
        self.vertex_id + 1
    }

    fn get_edge_id(&self) -> usize {
        // TODO CHECK IF EXISTS
        // dbg!(self.edge_id);
        self.edge_id + 1
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (_key, vertex) in self.vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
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

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual_i(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn get_residual(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = &self.edge_map;
        let mut ret = na::DVector::<f64>::zeros(*edge_acc);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();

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

    fn linearize_lut(&mut self) {
        // let (edge_map, edge_acc) = &self.edge_map;
        self.compute_all_jacobians();
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            let residual = edge.get_residual(vvec.as_slice());
            // let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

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
                    sparse_ws.insert_matrix_lut(&h, &jac_lut.data_j[count]);
                    count += 1;
                }
            }
        }
    }
    fn linearize(&mut self) {
        self.compute_all_jacobians();
        // let (edge_map, edge_acc) = &self.edge_map;
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            let residual = edge.get_residual(vvec.as_slice());
            // let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

            let info = edge.get_info();

            let sparse_ws = self.sparse_ws.as_mut().unwrap();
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

                for j in 0..ii.len() {
                    if !is_optimizable[j] {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j); //
                    let h = &j_at_i_t_info * j_at_j;
                    // copy into global hessian
                    let offset_j = vertex_map.get(&ii[j]).unwrap();
                    if offset_j > offset_i {
                        continue;
                    }
                    sparse_ws.insert_matrix((*offset_i, *offset_j), h.shape(), &h);
                    if i != j {
                        // sparse_ws.insert_matrix_optim(
                        //     (*offset_j, *offset_i),
                        //     h.transpose().shape(),
                        //     &h.transpose(),
                        // );
                    }
                }
            }
        }

        // set fixtures
        let sparse_ws = self.sparse_ws.as_mut().unwrap();
        for (key, vertex) in self.vertices.iter() {
            if !vertex.is_optimizable() {
                let s = vertex.get_optim_size();
                let offset_v = *vertex_map.get(key).unwrap();
                let h = na::DMatrix::<f64>::identity(s, s);
                sparse_ws.insert_matrix((offset_v, offset_v), h.shape(), &h);
                let mut grad_view = sparse_ws.neg_grad.view_mut((offset_v, 0), (s, 1));
                grad_view.fill(0.0);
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

        ///////---------------------------------------------------------------
        // Indices of the vertices reported by edge
        ///////---------------------------------------------------------------
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            // let residual = edge.get_residual(vvec.as_slice());
            let j_vec: Vec<na::DMatrix<f64>> = edge.get_jacobians(&vvec);

            let info = edge.get_info();

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            // let sparse_ws = self.sparse_ws.as_mut().unwrap();
            let mut j_v = Vec::<na::DMatrix<usize>>::default();
            for i in 0..ii.len() {
                if !is_optimizable[i] {
                    continue;
                }
                // common
                let j_at_i = &j_vec[i];

                let j_at_i_t_info = j_at_i.transpose() * info;

                // resudial
                // TODO: just actual size
                // let r = &j_at_i_t_info * &residual;
                let offset_i = vertex_map.get(&ii[i]).unwrap();

                for j in 0..ii.len() {
                    if !is_optimizable[j] {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j); //
                    // TODO: just actual size
                    let h = &j_at_i_t_info * j_at_j;
                    // copy into global hessian
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    if offset_j > offset_i {
                        continue;
                    }
                    let (c, r) = h.shape();
                    let mut jac_d = na::DMatrix::<usize>::zeros(c, r);

                    for i_idx in 0..h.nrows() {
                        for j_idx in 0..h.ncols() {
                            // jac_d[(i_idx, j_idx)] =
                            //     sparse_ws.get_value_index_k(*offset_i + i_idx, *offset_j + j_idx);
                            // dbg!(*offset_i + i_idx);
                            // dbg!(*offset_j + j_idx);
                            // dbg!(*offset_i + i_idx);
                            // dbg!(*offset_j + j_idx);

                            if *offset_i + i_idx < offset_j + j_idx {
                                continue;
                            }

                            // dbg!(*offset_i + i_idx);
                            // dbg!(*offset_j + j_idx);
                            jac_d[(i_idx, j_idx)] =
                                sparse_ws.get_value_index_k(*offset_i + i_idx, *offset_j + j_idx);
                        }
                    }
                    // dbg!(&jac_d);
                    // println!("{jac_d}");
                    j_v.push(jac_d);
                }
            }
            let jcv = JacobianElement {
                data_j: j_v.clone(),
                data_r: j_v,
            };
            jws.data.insert(*key, jcv);
        }
        jws
    }
    pub fn faux_update_delta(
        &self,
        vertices: &mut HashMap<usize, Box<dyn VertexTrait>>,
        delta: &na::DVector<f64>,
    ) {
        let (vertex_map, _vertex_acc) = &self.vertex_map;

        for (_key, vertex) in vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    pub fn faux_get_chi2(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).unwrap().as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }

    pub fn faux_get_residual(&self, vertices: &HashMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .map(|x| vertices.get(x).unwrap().as_ref())
                .collect();
            let r = edge.get_residual(vvec.as_slice());
            // let i = edge.get_info();

            acc += (r.transpose() * r)[(0, 0)];
        }
        acc / 2.0
    }

    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for (_key, vertex) in self.vertices.iter() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }
    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
    }

    pub fn print_info_extra(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        // println!("State vector is: {:.2}", self.get_x().transpose());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
        // for (_key, vertex) in self.vertices.iter() {
        //     println!("-------vxid: {_key}");
        //     vertex.print();
        // }
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            println!(
                "-------edge: {_key} from: {} to {} {} ",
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
    data_j: Vec<na::DMatrix<usize>>,
    data_r: Vec<na::DMatrix<usize>>,
}
