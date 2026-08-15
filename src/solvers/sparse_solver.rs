#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::HashMap;

extern crate nalgebra;
use nalgebra as na;

use faer::sparse::SymbolicSparseColMat;

use crate::assert_no_nan;
use crate::assert_non_zero;
use crate::edges::edge::EdgeTrait;
use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, SolverTraitsInterface, StopReason,
};
use crate::solvers::sparse_workspace::SparseWorkspace;
use crate::utils::SillyTimer;
use crate::vertices::vertex::VertexTrait;

#[derive(Clone, Copy, Debug)]
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

pub struct SparseSolver<'a> {
    pub base: &'a mut Graph,
    pub sparse_ws: Option<SparseWorkspace>,
    pub jacobian_ws: JacobianWorkspace,
}

impl<'a> SparseSolver<'a> {
    pub fn new(base: &'a mut Graph) -> Self {
        Self {
            base,
            sparse_ws: None,
            jacobian_ws: JacobianWorkspace::default(),
        }
    }
}

impl SparseSolver<'_> {
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        self.base.get_vertex_mut(id)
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
        // TODO: FIXME: hardcoded values here. performance hit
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
            let vvec = Graph::query_vertices_static(vertices, &ii);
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

                    let h_contrib = ji.transpose() * info * jj;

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

impl SolverTraits<GN> for SparseSolver<'_> {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();

        let gn = opts;
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.base.get_chi2();
        s.now_and_reset("build_finished");

        for _ in 0..gn.max_iter {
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

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        let _ = SolverTraitsInterface::update(self, new_vertices, new_factors);
    }
}

impl SolverTraits<LM> for SparseSolver<'_> {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        let lm = opts;
        let mut lambda = lm.lambda_init;
        let lambda_factor = 10.0;

        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.base.get_chi2();
        s.now_and_reset(">>>build stage");

        let mut sf = SillyTimer::new("full loop----------------");
        for _ in 0..lm.max_iter {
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
                lambda = (lambda / lambda_factor).max(lm.lambda_min);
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
                lambda *= lambda_factor;
                if lambda > lm.lambda_max {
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

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) {
        let _ = SolverTraitsInterface::update(self, new_vertices, new_factors);
    }
}

impl SolverTraitsInterface for SparseSolver<'_> {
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
        Graph::query_vertices_static(vertices, indices)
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

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> SolveResult {
        for (id, v) in new_vertices {
            self.add_vertex_i(id, v);
        }
        for f in new_factors {
            let id = self.get_edge_id();
            self.add_edge_i(id, f);
        }
        <Self as SolverTraits<GN>>::solve(self, GNOpts::default())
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
