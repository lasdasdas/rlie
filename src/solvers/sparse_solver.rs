#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic)]

use std::collections::HashMap;

use nalgebra as na;

use faer::sparse::SymbolicSparseColMat;

use crate::edges::edge::EdgeTrait;
use crate::edges::marginal_edge::MarginalEdge;
use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason, chi2_decrease_below,
};
use crate::solvers::sparse_workspace::{Ordering, SparseWorkspace};
use crate::utils::SillyTimer;
use crate::vertices::vertex::VertexTrait;

/// Error raised while validating or building a [`SparseSolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseSolverError {
    /// Graph structure is invalid (missing/mistyped/duplicate/arity mismatch).
    Graph(GraphError),
    /// `SparseSolver` can only assemble ordinary factors, not separator
    /// factors that carry linearized marginal information.
    MarginalEdge { edge: usize },
    /// An edge references a vertex that has no entry in the graph vertex map.
    MissingVertexMap {
        edge: usize,
        slot: usize,
        vertex: usize,
    },
    /// A Jacobian block does not fit in the graph's vertex layout.
    Topology {
        edge: usize,
        slot: usize,
        vertex: usize,
        offset: usize,
        dof: usize,
        vertex_acc: usize,
    },
}

impl std::fmt::Display for SparseSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "invalid graph: {err}"),
            Self::MarginalEdge { edge } => write!(
                f,
                "edge {edge} is a marginalized separator factor: solve the graph with BayesSolver instead"
            ),
            Self::MissingVertexMap { edge, slot, vertex } => write!(
                f,
                "edge {edge} vertex slot {slot} references vertex {vertex}, which is missing from the vertex map"
            ),
            Self::Topology {
                edge,
                slot,
                vertex,
                offset,
                dof,
                vertex_acc,
            } => write!(
                f,
                "edge {edge} vertex slot {slot} (id {vertex}) has offset {offset} and dof {dof}, which exceeds graph vertex layout size {vertex_acc}"
            ),
        }
    }
}

impl std::error::Error for SparseSolverError {}

impl From<GraphError> for SparseSolverError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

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
    /// Fill-reducing ordering for the symbolic Cholesky.
    pub ordering: Ordering,
}

impl<'a> SparseSolver<'a> {
    pub fn new(base: &'a mut Graph) -> Self {
        Self::with_ordering(base, Ordering::Metis)
    }

    /// Solver for 2-D data: AMD orders these graphs better than METIS.
    pub fn new_2d(base: &'a mut Graph) -> Self {
        Self::with_ordering(base, Ordering::Amd)
    }

    /// Solver for 3-D data: METIS nested dissection orders these better.
    pub fn new_3d(base: &'a mut Graph) -> Self {
        Self::with_ordering(base, Ordering::Metis)
    }

    pub fn with_ordering(base: &'a mut Graph, ordering: Ordering) -> Self {
        Self {
            base,
            sparse_ws: None,
            jacobian_ws: JacobianWorkspace::default(),
            ordering,
        }
    }

    /// Fallible constructor that validates graph structure and rejects
    /// marginalized separator factors.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if the graph is structurally invalid or
    /// contains a [`MarginalEdge`], which this solver cannot assemble.
    pub fn try_new(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::try_with_ordering(base, Ordering::Metis)
    }

    /// Fallible 2-D constructor (`AMD` ordering).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if graph validation fails.
    pub fn try_new_2d(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::try_with_ordering(base, Ordering::Amd)
    }

    /// Fallible 3-D constructor (`METIS` ordering).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if graph validation fails.
    pub fn try_new_3d(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::try_with_ordering(base, Ordering::Metis)
    }

    /// Fallible constructor with explicit ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if graph validation fails.
    pub fn try_with_ordering(
        base: &'a mut Graph,
        ordering: Ordering,
    ) -> Result<Self, SparseSolverError> {
        Self::validate_graph(base)?;
        Ok(Self::with_ordering(base, ordering))
    }

    fn validate_graph(base: &Graph) -> Result<(), SparseSolverError> {
        base.validate()?;
        for (&edge_id, edge) in &base.edges {
            if edge.as_any().downcast_ref::<MarginalEdge>().is_some() {
                return Err(SparseSolverError::MarginalEdge { edge: edge_id });
            }
        }
        Ok(())
    }

    fn validate_topology(&self) -> Result<(), SparseSolverError> {
        let vertex_map_guard = self.base.vertex_map();
        let (vertex_map, vertex_acc) = &*vertex_map_guard;
        let cols = *vertex_acc;
        for (&edge_id, edge) in &self.base.edges {
            let ii = edge.get_vertices();
            for (slot, &v_id) in ii.iter().enumerate() {
                let Some(&offset) = vertex_map.get(&v_id) else {
                    return Err(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                    });
                };
                let dof = edge.get_jacobian(slot).ncols();
                if offset + dof > cols {
                    return Err(SparseSolverError::Topology {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                        offset,
                        dof,
                        vertex_acc: cols,
                    });
                }
            }
        }
        Ok(())
    }
}

impl SparseSolver<'_> {
    pub fn get_vertex_mut(&mut self, id: usize) -> Option<&mut dyn VertexTrait> {
        self.base.get_vertex_mut(id)
    }

    fn create_symbolic(&self) -> SymbolicSparseColMat<usize> {
        let mut t = SillyTimer::new("create_symbolic");
        let vertex_map_guard = self.base.vertex_map();
        let (vertex_map, vertex_acc) = &*vertex_map_guard;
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
        // Every optimizable vertex needs its diagonal block in the pattern even
        // when no factor touches it: LM adds damping there, and a missing entry
        // leaves a structurally zero pivot that the factorization cannot handle.
        for (v_id, offset) in vertex_map {
            let Some(vertex) = self.base.vertices.get(v_id) else {
                continue;
            };
            if !vertex.is_optimizable() {
                continue;
            }
            let dof = vertex.get_optim_size();
            for c in 0..dof {
                intervals.push(Interval {
                    col: offset + c,
                    start: offset + c,
                    end: offset + dof,
                });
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
        self.try_build_ws()
            .unwrap_or_else(|err| crate::utils::fatal(format!("build_ws: {err}")));
    }

    /// Validates graph topology and builds the sparse workspace.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if an edge references a missing vertex map
    /// entry or a Jacobian block does not fit the graph layout.
    pub fn try_build_ws(&mut self) -> Result<(), SparseSolverError> {
        self.validate_topology()?;
        let sym = self.create_symbolic();
        self.sparse_ws = Some(SparseWorkspace::new_with_ordering(sym, self.ordering));
        Ok(())
    }

    fn fill_jacobian_ws(&mut self) {
        self.jacobian_ws = self.new_jacobian_ws();
    }

    fn new_jacobian_ws(&self) -> JacobianWorkspace {
        let mut jws = JacobianWorkspace::default();

        let vertex_map_guard = self.base.vertex_map();
        let (vertex_map, _vertex_acc) = &*vertex_map_guard;

        for (key, edge) in &self.base.edges {
            let ii = edge.get_vertices();

            let vvec = self.base.query_vertices(&ii);
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            jws.max_residual = jws.max_residual.max(edge.get_info().ncols());
            for i in 0..ii.len() {
                jws.max_block = jws.max_block.max(edge.get_jacobian(i).ncols());
            }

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
        self.try_compute_all_jacobians()
            .unwrap_or_else(|err| crate::utils::fatal(format!("compute_all_jacobians: {err}")));
    }

    /// Computes Jacobians for all ordinary edges, rejecting marginalized
    /// separator factors.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError::MarginalEdge`] when a [`MarginalEdge`] is
    /// present, or [`SparseSolverError::Graph`] when an edge references a
    /// missing vertex.
    pub fn try_compute_all_jacobians(&mut self) -> Result<(), SparseSolverError> {
        let vertices = &self.base.vertices;
        let mut edge_ids: Vec<usize> = self.base.edges.keys().copied().collect();
        edge_ids.sort_unstable();
        for key in edge_ids {
            let edge = self
                .base
                .edges
                .get_mut(&key)
                .unwrap_or_else(|| crate::utils::fatal("edge id disappeared"));
            if edge.as_any().downcast_ref::<MarginalEdge>().is_some() {
                return Err(SparseSolverError::MarginalEdge { edge: key });
            }
            let ii = edge.get_vertices();
            for (slot, v_id) in ii.iter().enumerate() {
                if !vertices.contains_key(v_id) {
                    return Err(SparseSolverError::Graph(GraphError::MissingVertex {
                        edge: key,
                        slot,
                        vertex: *v_id,
                    }));
                }
            }
            let vvec = Graph::query_vertices_static(vertices, &ii);
            edge.compute_jacobians(&vvec);
            assert!(
                edge.is_linearized(),
                "edge {key} was not linearized after compute_jacobians"
            );
        }
        Ok(())
    }

    pub fn linearize(&mut self) {
        self.compute_all_jacobians();
        let vertex_map_guard = self.base.vertex_map();
        let (vertex_map, _vertex_acc) = &*vertex_map_guard;

        // Scratch for the two per-block products, sized from the largest block
        // in this graph and allocated once: the inner loop only writes views.
        let (max_block, max_residual) = (self.jacobian_ws.max_block, self.jacobian_ws.max_residual);
        let mut jt_info = na::DMatrix::<f64>::zeros(max_block, max_residual);
        let mut h = na::DMatrix::<f64>::zeros(max_block, max_block);

        for (key, edge) in &self.base.edges {
            let ii = edge.get_vertices();
            let vvec = self.base.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());

            let info = edge.get_info();

            let sparse_ws = self.sparse_ws.as_mut().unwrap();

            let jac_lut = self.jacobian_ws.data.get(key).unwrap();
            let mut count = 0;
            for i in 0..ii.len() {
                if !vvec[i].is_optimizable() {
                    continue;
                }
                let j_at_i = edge.get_jacobian(i);

                // jt_info = J_i^T * Sigma, in place.
                let (n_i, m) = (j_at_i.ncols(), info.ncols());
                jt_info
                    .view_mut((0, 0), (n_i, m))
                    .gemm(1.0, &j_at_i.transpose(), &info, 0.0);
                let jt_view = jt_info.view((0, 0), (n_i, m));

                let r = jt_view * &residual;

                let offset_i = vertex_map.get(&ii[i]).unwrap();
                let mut grad_view = sparse_ws.neg_grad.view_mut((*offset_i, 0), (r.nrows(), 1));
                grad_view -= r;

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    if !vvec[j].is_optimizable() {
                        continue;
                    }
                    let offset_j = vertex_map.get(&ii[j]).unwrap();

                    if offset_j > offset_i {
                        continue;
                    }
                    let j_at_j = edge.get_jacobian(j);
                    // h = jt_info * J_j, in place.
                    let mut h_view = h.view_mut((0, 0), (n_i, j_at_j.ncols()));
                    h_view.gemm(1.0, &jt_view, &j_at_j, 0.0);

                    sparse_ws.insert_matrix_lut(&h_view, &jac_lut.data_j_v[count]);
                    count += 1;
                }
            }
            debug_assert_eq!(count, jac_lut.data_j_v.len());
        }
    }

    pub const fn get_ws(&mut self) -> &mut SparseWorkspace {
        self.sparse_ws.as_mut().unwrap()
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
        let gn = opts;
        self.base.compute_vertex_map();
        self.base.refresh_edge_map();
        let mut t = SillyTimer::new("gn_setup");
        self.build_ws();
        t.now_and_reset("build_ws");
        self.fill_jacobian_ws();
        t.now_and_reset("fill_jacobian_ws");
        let mut curr_chi2 = self.base.get_chi2();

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
                let vertex_map_guard = self.base.vertex_map();
                let (vertex_map, _) = &*vertex_map_guard;
                let sparse_ws = self.sparse_ws.as_mut().unwrap();
                for (id, vertex) in &self.base.vertices {
                    if vertex.is_optimizable() {
                        continue;
                    }
                    let offset = *vertex_map.get(id).unwrap();
                    for k in 0..vertex.get_optim_size() {
                        if let Some(v) = sparse_ws.mat.get_mut(offset + k, offset + k) {
                            *v = 1.0;
                        }
                    }
                }
            }

            self.sparse_ws.as_mut().unwrap().solve();
            let delta = self.sparse_ws.as_ref().unwrap().neg_grad.clone();

            self.base.update_delta(&delta);
            let new_chi2 = self.base.get_chi2();

            if new_chi2 < curr_chi2 {
                if curr_chi2 - new_chi2 < gn.chi2_tol {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }
                curr_chi2 = new_chi2;
            } else {
                self.base.update_delta(&-delta);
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

impl SolverTraits<LM> for SparseSolver<'_> {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        let lm = opts;
        let mut lambda = lm.lambda_init;
        let lambda_factor = lm.lambda_factor;

        self.base.compute_vertex_map();
        self.base.refresh_edge_map();
        let mut t = SillyTimer::new("gn_setup");
        self.build_ws();
        t.now_and_reset("build_ws");
        self.fill_jacobian_ws();
        t.now_and_reset("fill_jacobian_ws");
        let mut curr_chi2 = self.base.get_chi2();

        for _ in 0..lm.max_iter {
            self.sparse_ws.as_mut().unwrap().reset_val();
            self.linearize();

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

            self.sparse_ws.as_mut().unwrap().solve();
            let delta = self.sparse_ws.as_ref().unwrap().neg_grad.clone();

            self.base.update_delta(&delta);
            let new_chi2 = self.base.get_chi2();

            if new_chi2 < curr_chi2 {
                lambda = (lambda / lambda_factor).max(lm.lambda_min);

                if delta.amax() < lm.step_tol
                    || chi2_decrease_below(curr_chi2, new_chi2, lm.chi2_tol)
                {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }

                curr_chi2 = new_chi2;
            } else if chi2_decrease_below(curr_chi2, new_chi2, lm.chi2_tol) {
                // Rejected, but only by rounding: this is the numerical minimum.
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::ChiThresh,
                };
            } else {
                self.base.update_delta(&-delta);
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
}

impl SparseSolver<'_> {
    pub fn get_chi2(&self) -> f64 {
        self.base.get_chi2()
    }

    pub fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.add_vertex_i(i, in_)
    }

    pub fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.add_edge_i(i, in_)
    }

    pub fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.add_vertex(in_)
    }

    pub fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.add_edge(in_)
    }

    pub fn get_vertex_id(&self) -> usize {
        self.base.get_vertex_id()
    }

    pub fn get_edge_id(&self) -> usize {
        self.base.get_edge_id()
    }

    pub fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.update_delta(delta);
    }

    pub fn get_weighted_residual(&self) -> na::DVector<f64> {
        self.base.get_weighted_residual()
    }

    pub fn get_residual(&self) -> na::DVector<f64> {
        self.base.get_residual()
    }

    pub fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.get_edges_by_vertex(vertex_id)
    }

    pub fn update(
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
        self.base.refresh_edge_map();
        SolveResult {
            chi: self.base.get_chi2(),
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

#[derive(Default, Debug, Clone)]
pub struct JacobianWorkspace {
    data: HashMap<usize, JacobianElement>,
    /// Largest vertex block and residual dimension over all edges. The
    /// linearize scratch is allocated from these once, so it does not assume
    /// a particular Lie group or DoF count.
    max_block: usize,
    max_residual: usize,
}

#[derive(Default, Debug, Clone)]
struct JacobianElement {
    data_j_v: Vec<(bool, Vec<usize>)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::edges::marginal_edge::MarginalEdge;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::lie_types::se2::SE2;
    use crate::vertices::vertex::SE2Vertex;

    #[test]
    fn try_new_rejects_missing_vertex() {
        let mut g = Graph::default();
        let edge = BetweenSE2EdgeAnalytic::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        g.edges.insert(0, Box::new(edge));
        let err = match SparseSolver::try_new(&mut g) {
            Ok(_) => panic!("expected missing-vertex error"),
            Err(err) => err,
        };
        match err {
            SparseSolverError::Graph(GraphError::MissingVertex { edge: 0, .. }) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn try_new_rejects_marginal_edge() {
        let mut g = Graph::default();
        let v0 = g.add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true));
        g.edges.insert(
            1,
            Box::new(MarginalEdge::new(
                vec![v0],
                na::DMatrix::identity(3, 3),
                na::DVector::zeros(3),
            )),
        );
        g.refresh_edge_map();
        let err = match SparseSolver::try_new(&mut g) {
            Ok(_) => panic!("expected marginal-edge error"),
            Err(err) => err,
        };
        assert_eq!(err, SparseSolverError::MarginalEdge { edge: 1 });
    }
}
