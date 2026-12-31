use std::collections::{HashMap, HashSet};

use faer::sparse::SymbolicSparseColMat;
use nalgebra as na;

use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::sparse::error::SparseSolverError;
use crate::solvers::sparse::workspace::{BlockGraph, Ordering, OrderingStats, SparseWorkspace};
use crate::vertices::vertex::VertexTrait;

#[derive(Clone, Copy, Debug)]
struct Interval {
    col: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LayoutSignature {
    total_dof: usize,
    /// (vertex id, offset, dof, optimizable) in ascending vertex-id order.
    entries: Vec<(usize, usize, usize, bool)>,
}

impl LayoutSignature {
    fn from_graph(graph: &Graph) -> Result<Self, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let mut entries = Vec::with_capacity(layout.ids.len());
        for id in &layout.ids {
            let vertex = graph
                .vertex_raw(*id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing while building layout signature"),
                })?;
            let offset = *layout
                .offsets
                .get(id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing offset while building layout signature"),
                })?;
            let dim = *layout
                .dims
                .get(id)
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!("vertex {id} missing dim while building layout signature"),
                })?;
            entries.push((*id, offset, dim, vertex.is_optimizable()));
        }
        Ok(Self {
            total_dof: layout.total_dof,
            entries,
        })
    }
}

/// Workspace and graph-to-matrix assembly for the sparse solver.
///
/// The assembler owns the symbolic pattern, the sparsity lookup tables, and
/// the pure numeric [`SparseWorkspace`]. It does not drive iterations; the
/// caller decides when to linearize, damp, and solve.
pub(crate) struct SparseAssembler {
    vertex_map: HashMap<usize, usize>,
    jacobian_ws: JacobianWorkspace,
    workspace: SparseWorkspace,
    generation: u64,
    ordering: Ordering,
    layout_sig: LayoutSignature,
    // Reused linearize scratch (resized only when max block/residual grows).
    jt_info: na::DMatrix<f64>,
    h: na::DMatrix<f64>,
    info_r: na::DVector<f64>,
    jt_r: na::DVector<f64>,
}

fn build_block_graph(
    graph: &Graph,
    layout_ids: &[usize],
    vertex_map: &HashMap<usize, usize>,
    layout_dims: &HashMap<usize, usize>,
    factor_ids: &[usize],
) -> Result<BlockGraph, SparseSolverError> {
    let nblocks = layout_ids.len();
    let mut id_to_block = HashMap::with_capacity(nblocks);
    let mut offsets = Vec::with_capacity(nblocks);
    let mut dims = Vec::with_capacity(nblocks);
    let mut optimizable = Vec::with_capacity(nblocks);
    for (block, &id) in layout_ids.iter().enumerate() {
        id_to_block.insert(id, block);
        let offset = *vertex_map
            .get(&id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing from vertex map during block graph build"),
            })?;
        let dim = *layout_dims
            .get(&id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing dimension during block graph build"),
            })?;
        let vertex = graph
            .vertex_raw(id)
            .ok_or_else(|| SparseSolverError::Invariant {
                message: format!("vertex {id} missing during block graph build"),
            })?;
        offsets.push(offset);
        dims.push(dim);
        optimizable.push(vertex.is_optimizable());
    }

    let mut neighbors = vec![Vec::<usize>::new(); nblocks];
    for &edge_id in factor_ids {
        let edge = graph
            .factor_raw(edge_id)
            .ok_or(SparseSolverError::MissingFactor { edge: edge_id })?;
        let verts = edge.vertices();
        for i in 0..verts.len() {
            let bi = *id_to_block
                .get(&verts[i])
                .ok_or_else(|| SparseSolverError::Invariant {
                    message: format!(
                        "vertex {} missing from block map while building block graph",
                        verts[i]
                    ),
                })?;
            for &vj in &verts[i + 1..] {
                let bj = *id_to_block
                    .get(&vj)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!(
                            "vertex {vj} missing from block map while building block graph"
                        ),
                    })?;
                if bi == bj || (!optimizable[bi] && !optimizable[bj]) {
                    continue;
                }
                neighbors[bi].push(bj);
                neighbors[bj].push(bi);
            }
        }
    }
    for nbrs in &mut neighbors {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    Ok(BlockGraph {
        offsets,
        dims,
        neighbors,
    })
}

impl SparseAssembler {
    #[allow(clippy::too_many_lines)]
    pub(crate) fn try_new(graph: &Graph, ordering: Ordering) -> Result<Self, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let vertex_count = layout.ids.len();
        let max_block_dim = layout.dims.values().copied().max().unwrap_or(0);
        let vertex_map = layout.offsets;
        let cols = layout.total_dof;
        let factor_ids = graph.factor_ids();

        for &edge_id in &factor_ids {
            let Some(edge) = graph.factor_raw(edge_id) else {
                return Err(SparseSolverError::MissingFactor { edge: edge_id });
            };
            for (slot, &v_id) in edge.vertices().iter().enumerate() {
                let Some(&offset) = vertex_map.get(&v_id) else {
                    return Err(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot,
                        vertex: v_id,
                    });
                };
                let dof = edge.jacobian_cols(slot).map_err(|source| {
                    SparseSolverError::EdgeEvaluation {
                        edge: edge_id,
                        source,
                    }
                })?;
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

        let symbolic = Self::build_symbolic(graph, &vertex_map, cols, &factor_ids)?;
        let stats = OrderingStats {
            vertices: vertex_count,
            factors: factor_ids.len(),
            dim: cols,
            nnz: symbolic.compute_nnz(),
            max_block_dim,
        };
        let block_graph = if ordering.resolve(stats) == Ordering::BlockMetis {
            Some(build_block_graph(
                graph,
                &layout.ids,
                &vertex_map,
                &layout.dims,
                &factor_ids,
            )?)
        } else {
            None
        };
        let workspace =
            SparseWorkspace::new_with_ordering(symbolic, ordering, stats, block_graph.as_ref())?;
        let layout_sig = LayoutSignature::from_graph(graph)?;
        let mut assembler = Self {
            vertex_map,
            jacobian_ws: JacobianWorkspace::default(),
            workspace,
            generation: graph.generation(),
            ordering,
            layout_sig,
            jt_info: na::DMatrix::<f64>::zeros(0, 0),
            h: na::DMatrix::<f64>::zeros(0, 0),
            info_r: na::DVector::<f64>::zeros(0),
            jt_r: na::DVector::<f64>::zeros(0),
        };
        assembler.rebuild_jacobian_ws(graph)?;
        Ok(assembler)
    }

    pub(crate) fn ensure_current(&mut self, graph: &Graph) -> Result<(), SparseSolverError> {
        if self.generation == graph.generation() {
            return Ok(());
        }

        let new_layout = LayoutSignature::from_graph(graph)?;
        let layout_changed = new_layout != self.layout_sig;

        if layout_changed {
            // Supported layout edit: append new vertices at the end while preserving
            // all existing vertex offsets/dofs/optimizable flags. We can extend the
            // existing permutation and rebuild symbolic structure without an
            // expensive METIS/AMD recomputation.
            if Self::is_layout_append_compatible(&self.layout_sig, &new_layout)
                && self.rebuild_keeping_perm(graph, new_layout)?
            {
                return Ok(());
            }
            // Unsupported layout change (removed/moved/shrunk/retyped vertices): full rebuild.
            *self = Self::try_new(graph, self.ordering)?;
            return Ok(());
        }

        // Layout unchanged: structural edit is an edge add/remove (or equivalent).
        // Try an incremental symbolic/LUT update before falling back.
        let new_factor_ids: HashSet<usize> = graph.factor_ids().into_iter().collect();
        let old_factor_ids: HashSet<usize> = self.jacobian_ws.data.keys().copied().collect();

        if new_factor_ids == old_factor_ids {
            // Same layout and same edge-id set, but generation changed. This can
            // happen with unchecked/test-only edge replacement; be conservative.
            *self = Self::try_new(graph, self.ordering)?;
            return Ok(());
        }

        // Removals: drop LUT entries. Existing symbolic pattern is a safe superset.
        self.jacobian_ws
            .data
            .retain(|edge_id, _| new_factor_ids.contains(edge_id));

        let mut added: Vec<usize> = new_factor_ids
            .iter()
            .copied()
            .filter(|id| !self.jacobian_ws.data.contains_key(id))
            .collect();
        added.sort_unstable();

        if !added.is_empty() {
            let mut new_entries = Vec::with_capacity(added.len());
            let mut needs_pattern_rebuild = false;
            for edge_id in added {
                match self.build_jacobian_lut_for_edge(graph, edge_id)? {
                    IncrementalLut::Covered {
                        entry,
                        max_block,
                        max_residual,
                    } => new_entries.push((edge_id, entry, max_block, max_residual)),
                    IncrementalLut::NeedsFullRebuild => {
                        needs_pattern_rebuild = true;
                        break;
                    }
                }
            }

            if needs_pattern_rebuild {
                // New edge introduces blocks outside the existing symbolic pattern.
                // Rebuild pattern+symbolic factorization but REUSE the existing
                // permutation (skip METIS/AMD), which is the expensive part.
                if !self.rebuild_keeping_perm(graph, new_layout)? {
                    *self = Self::try_new(graph, self.ordering)?;
                }
                return Ok(());
            }

            for (edge_id, entry, max_block, max_residual) in new_entries {
                self.jacobian_ws.max_block = self.jacobian_ws.max_block.max(max_block);
                self.jacobian_ws.max_residual = self.jacobian_ws.max_residual.max(max_residual);
                self.jacobian_ws.data.insert(edge_id, entry);
            }
        }

        // Removals may leave max_block/max_residual overestimated; harmless.
        self.generation = graph.generation();
        self.layout_sig = new_layout;
        Ok(())
    }

    fn ensure_scratch(&mut self) {
        let (max_block, max_residual) = (self.jacobian_ws.max_block, self.jacobian_ws.max_residual);
        if self.jt_info.nrows() < max_block || self.jt_info.ncols() < max_residual {
            self.jt_info = na::DMatrix::<f64>::zeros(max_block, max_residual);
        }
        if self.h.nrows() < max_block || self.h.ncols() < max_block {
            self.h = na::DMatrix::<f64>::zeros(max_block, max_block);
        }
        if self.info_r.len() < max_residual {
            self.info_r = na::DVector::<f64>::zeros(max_residual);
        }
        if self.jt_r.len() < max_block {
            self.jt_r = na::DVector::<f64>::zeros(max_block);
        }
    }

    fn is_layout_append_compatible(old: &LayoutSignature, new: &LayoutSignature) -> bool {
        if new.total_dof < old.total_dof || new.entries.len() < old.entries.len() {
            return false;
        }
        let new_map: HashMap<usize, (usize, usize, bool)> =
            new.entries.iter().map(|e| (e.0, (e.1, e.2, e.3))).collect();
        for (id, off, dof, opt) in &old.entries {
            match new_map.get(id) {
                Some(&(no, nd, nopt)) if no == *off && nd == *dof && nopt == *opt => {}
                _ => return false,
            }
        }
        for (id, off, _dof, _opt) in &new.entries {
            if old.entries.binary_search_by_key(id, |e| e.0).is_ok() {
                continue;
            }
            // New vertex must be appended at/after old total_dof.
            if *off < old.total_dof {
                return false;
            }
        }
        true
    }

    fn rebuild_keeping_perm(
        &mut self,
        graph: &Graph,
        new_layout: LayoutSignature,
    ) -> Result<bool, SparseSolverError> {
        let layout = graph.vertex_layout()?;
        let vertex_map = layout.offsets.clone();
        let cols = layout.total_dof;
        let factor_ids = graph.factor_ids();
        let symbolic = Self::build_symbolic(graph, &vertex_map, cols, &factor_ids)?;
        let Some(workspace) = SparseWorkspace::new_reusing_perm(symbolic, self.workspace.perm())?
        else {
            return Ok(false);
        };
        self.workspace = workspace;
        self.vertex_map = vertex_map;
        self.layout_sig = new_layout;
        self.generation = graph.generation();
        self.rebuild_jacobian_ws(graph)?;
        Ok(true)
    }

    fn build_jacobian_lut_for_edge(
        &self,
        graph: &Graph,
        edge_id: usize,
    ) -> Result<IncrementalLut, SparseSolverError> {
        let Some(edge) = graph.factor_raw(edge_id) else {
            return Err(SparseSolverError::MissingFactor { edge: edge_id });
        };
        let ii = edge.vertices();
        let vvec = graph.query_vertices(ii).map_err(SparseSolverError::from)?;
        let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();

        let max_residual = edge.get_info().ncols();
        let mut max_block = 0usize;
        for i in 0..ii.len() {
            let ncols =
                edge.jacobian_cols(i)
                    .map_err(|source| SparseSolverError::EdgeEvaluation {
                        edge: edge_id,
                        source,
                    })?;
            max_block = max_block.max(ncols);
        }

        let mut j_v_v = Vec::<(bool, Vec<usize>)>::default();
        for i in 0..ii.len() {
            if !is_optimizable[i] {
                continue;
            }
            let offset_i =
                *self
                    .vertex_map
                    .get(&ii[i])
                    .ok_or(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot: i,
                        vertex: ii[i],
                    })?;

            for j in 0..ii.len() {
                if !is_optimizable[j] {
                    continue;
                }
                let hessian_cols =
                    edge.jacobian_cols(j)
                        .map_err(|source| SparseSolverError::EdgeEvaluation {
                            edge: edge_id,
                            source,
                        })?;
                let offset_j =
                    *self
                        .vertex_map
                        .get(&ii[j])
                        .ok_or(SparseSolverError::MissingVertexMap {
                            edge: edge_id,
                            slot: j,
                            vertex: ii[j],
                        })?;

                if offset_i == offset_j {
                    let mut indices = Vec::with_capacity(hessian_cols);
                    for j_idx in 0..hessian_cols {
                        let Some(idx) = self
                            .workspace
                            .try_get_value_index_k(offset_i + j_idx, offset_j + j_idx)
                        else {
                            return Ok(IncrementalLut::NeedsFullRebuild);
                        };
                        indices.push(idx);
                    }
                    j_v_v.push((true, indices));
                } else if offset_j < offset_i {
                    let mut indices = Vec::with_capacity(hessian_cols);
                    for j_idx in 0..hessian_cols {
                        let Some(idx) = self
                            .workspace
                            .try_get_value_index_k(offset_i, offset_j + j_idx)
                        else {
                            return Ok(IncrementalLut::NeedsFullRebuild);
                        };
                        indices.push(idx);
                    }
                    j_v_v.push((false, indices));
                }
            }
        }

        Ok(IncrementalLut::Covered {
            entry: JacobianElement { data_j_v: j_v_v },
            max_block,
            max_residual,
        })
    }

    #[allow(clippy::too_many_lines)] // Symbolic assembly is a single cohesive scan.
    fn build_symbolic(
        graph: &Graph,
        vertex_map: &HashMap<usize, usize>,
        cols: usize,
        factor_ids: &[usize],
    ) -> Result<SymbolicSparseColMat<usize>, SparseSolverError> {
        // Capacity estimate: factor blocks + per-vertex diagonal blocks.
        let mut intervals = Vec::with_capacity(factor_ids.len().saturating_mul(16) + cols);
        for &edge_id in factor_ids {
            let Some(edge) = graph.factor_raw(edge_id) else {
                return Err(SparseSolverError::MissingFactor { edge: edge_id });
            };
            let ii = edge.vertices();
            for i in 0..ii.len() {
                let v_i = ii[i];
                let Some(vtx_i) = graph.vertex_raw(v_i) else {
                    return Err(SparseSolverError::MissingVertexMap {
                        edge: edge_id,
                        slot: i,
                        vertex: v_i,
                    });
                };
                let offset_i =
                    *vertex_map
                        .get(&v_i)
                        .ok_or(SparseSolverError::MissingVertexMap {
                            edge: edge_id,
                            slot: i,
                            vertex: v_i,
                        })?;
                let width =
                    edge.jacobian_cols(i)
                        .map_err(|source| SparseSolverError::EdgeEvaluation {
                            edge: edge_id,
                            source,
                        })?;
                let i_optimizable = vtx_i.is_optimizable();

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    let v_j = ii[j];
                    let Some(vtx_j) = graph.vertex_raw(v_j) else {
                        return Err(SparseSolverError::MissingVertexMap {
                            edge: edge_id,
                            slot: j,
                            vertex: v_j,
                        });
                    };
                    // Only include blocks that touch at least one optimizable variable.
                    // Fixed-fixed blocks are irrelevant to the solve and would create
                    // structural entries that GN pinning cannot meaningfully use.
                    if !i_optimizable && !vtx_j.is_optimizable() {
                        continue;
                    }
                    let offset_j =
                        *vertex_map
                            .get(&v_j)
                            .ok_or(SparseSolverError::MissingVertexMap {
                                edge: edge_id,
                                slot: j,
                                vertex: v_j,
                            })?;
                    let height = edge.jacobian_cols(j).map_err(|source| {
                        SparseSolverError::EdgeEvaluation {
                            edge: edge_id,
                            source,
                        }
                    })?;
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

        // Every vertex needs its diagonal block in the pattern even when no factor
        // touches it: LM adds damping there, GN pins fixed vertices there, and a
        // missing entry leaves a structurally zero pivot.
        for (&v_id, &offset) in vertex_map {
            let Some(vertex) = graph.vertex_raw(v_id) else {
                return Err(SparseSolverError::Invariant {
                    message: format!("vertex {v_id} missing from graph during sparse assembly"),
                });
            };
            let dof = vertex.get_optim_size();
            for c in 0..dof {
                intervals.push(Interval {
                    col: offset + c,
                    start: offset + c,
                    end: offset + dof,
                });
            }
        }

        intervals.sort_unstable_by_key(|k| k.col);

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
                    if next.start < curr_end {
                        curr_end = curr_end.max(next.end);
                    } else {
                        add_row_i(curr_start, curr_end, &mut row_i);
                        curr_start = next.start;
                        curr_end = next.end;
                    }
                }
                add_row_i(curr_start, curr_end, &mut row_i);
            }
        }

        while col_i.len() < cols + 1 {
            col_i.push(row_i.len());
        }

        Ok(SymbolicSparseColMat::<usize>::new_checked(
            cols, cols, col_i, None, row_i,
        ))
    }
    fn rebuild_jacobian_ws(&mut self, graph: &Graph) -> Result<(), SparseSolverError> {
        let mut jws = JacobianWorkspace::default();

        for key in graph.factor_ids() {
            let Some(edge) = graph.factor_raw(key) else {
                continue;
            };
            let ii = edge.vertices();
            let vvec = graph.query_vertices(ii).map_err(SparseSolverError::from)?;
            let is_optimizable: Vec<bool> = vvec.iter().map(|v| v.is_optimizable()).collect();
            jws.max_residual = jws.max_residual.max(edge.get_info().ncols());
            for i in 0..ii.len() {
                let ncols = edge
                    .jacobian_cols(i)
                    .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?;
                jws.max_block = jws.max_block.max(ncols);
            }

            let mut j_v_v = Vec::<(bool, Vec<usize>)>::default();
            for i in 0..ii.len() {
                if !is_optimizable[i] {
                    continue;
                }
                let offset_i =
                    *self
                        .vertex_map
                        .get(&ii[i])
                        .ok_or(SparseSolverError::MissingVertexMap {
                            edge: key,
                            slot: i,
                            vertex: ii[i],
                        })?;

                for j in 0..ii.len() {
                    if !is_optimizable[j] {
                        continue;
                    }
                    let hessian_cols = edge.jacobian_cols(j).map_err(|source| {
                        SparseSolverError::EdgeEvaluation { edge: key, source }
                    })?;
                    let offset_j = *self.vertex_map.get(&ii[j]).ok_or(
                        SparseSolverError::MissingVertexMap {
                            edge: key,
                            slot: j,
                            vertex: ii[j],
                        },
                    )?;

                    if offset_i == offset_j {
                        let mut indices = Vec::with_capacity(hessian_cols);
                        for j_idx in 0..hessian_cols {
                            let i = offset_i + j_idx;
                            let j = offset_j + j_idx;
                            let idx =
                                self.workspace.try_get_value_index_k(i, j).ok_or_else(|| {
                                    SparseSolverError::Invariant {
                                        message: format!(
                                            "missing sparse index ({i}, {j}) in symbolic pattern"
                                        ),
                                    }
                                })?;
                            indices.push(idx);
                        }
                        j_v_v.push((true, indices));
                    } else if offset_j < offset_i {
                        let mut indices = Vec::with_capacity(hessian_cols);
                        for j_idx in 0..hessian_cols {
                            let i = offset_i;
                            let j = offset_j + j_idx;
                            let idx =
                                self.workspace.try_get_value_index_k(i, j).ok_or_else(|| {
                                    SparseSolverError::Invariant {
                                        message: format!(
                                            "missing sparse index ({i}, {j}) in symbolic pattern"
                                        ),
                                    }
                                })?;
                            indices.push(idx);
                        }
                        j_v_v.push((false, indices));
                    }
                }
            }
            let jcv = JacobianElement { data_j_v: j_v_v };
            jws.data.insert(key, jcv);
        }
        self.jacobian_ws = jws;
        Ok(())
    }

    /// Linearize all factors and assemble the sparse normal equations.
    /// Returns the largest absolute gradient component.
    #[allow(clippy::too_many_lines)] // Assembly loop keeps sparse/jacobian bookkeeping in one place.
    pub(crate) fn linearize(&mut self, graph: &mut Graph) -> Result<f64, SparseSolverError> {
        self.ensure_current(graph)?;
        self.ensure_scratch();
        self.workspace.reset_val();
        graph
            .compute_all_jacobians()
            .map_err(SparseSolverError::from)?;

        let Self {
            vertex_map,
            jacobian_ws,
            workspace,
            generation: _,
            ordering: _,
            layout_sig: _,
            jt_info,
            h,
            info_r,
            jt_r,
        } = self;

        let mut vvec_buf: Vec<&dyn VertexTrait> = Vec::new();

        for key in graph.factor_ids() {
            let Some(edge) = graph.factor_raw(key) else {
                continue;
            };
            let ii = edge.vertices();
            vvec_buf.clear();
            vvec_buf.reserve(ii.len());
            for &id in ii {
                let vertex = graph
                    .vertex_raw(id)
                    .ok_or(GraphError::UnknownVertex { id })?;
                vvec_buf.push(vertex);
            }
            let residual_owned;
            let residual: &na::DVector<f64> = if let Some(r) = edge.cached_residual() {
                r
            } else {
                residual_owned = edge
                    .try_get_residual(vvec_buf.as_slice())
                    .map_err(|source| {
                        SparseSolverError::Graph(GraphError::from_edge_error(key, source))
                    })?;
                &residual_owned
            };
            let info_view = edge.get_info();
            let m = residual.len();
            info_r.rows_mut(0, m).gemv(1.0, &info_view, residual, 0.0);
            let chi2_unhalved = residual.dot(&info_r.rows(0, m));
            let w = edge.robust_weight(chi2_unhalved);

            let jac_lut =
                jacobian_ws
                    .data
                    .get(&key)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!("symbolic pattern missing factor {key}"),
                    })?;

            let mut count = 0;
            for i in 0..ii.len() {
                if !vvec_buf[i].is_optimizable() {
                    continue;
                }
                let j_at_i = edge
                    .try_get_jacobian(i)
                    .map_err(|source| SparseSolverError::EdgeEvaluation { edge: key, source })?;

                // jt_info = J_i^T * (w * Sigma), in place (fold robust weight into alpha).
                let n_i = j_at_i.ncols();
                jt_info
                    .view_mut((0, 0), (n_i, m))
                    .gemm(w, &j_at_i.transpose(), &info_view, 0.0);
                let jt_view = jt_info.view((0, 0), (n_i, m));

                jt_r.rows_mut(0, n_i).gemv(1.0, &jt_view, residual, 0.0);

                let offset_i =
                    vertex_map
                        .get(&ii[i])
                        .ok_or(SparseSolverError::MissingVertexMap {
                            edge: key,
                            slot: i,
                            vertex: ii[i],
                        })?;
                let mut grad_view = workspace.neg_grad.view_mut((*offset_i, 0), (n_i, 1));
                grad_view -= &jt_r.rows(0, n_i);

                #[allow(clippy::needless_range_loop)]
                for j in 0..ii.len() {
                    if !vvec_buf[j].is_optimizable() {
                        continue;
                    }
                    let offset_j = vertex_map.get(&ii[j]).ok_or_else(|| {
                        SparseSolverError::MissingVertexMap {
                            edge: key,
                            slot: j,
                            vertex: ii[j],
                        }
                    })?;
                    if offset_j > offset_i {
                        continue;
                    }
                    let j_at_j = edge.try_get_jacobian(j).map_err(|source| {
                        SparseSolverError::EdgeEvaluation { edge: key, source }
                    })?;
                    // h = jt_info * J_j, in place.
                    let n_j = j_at_j.ncols();
                    let mut h_view = h.view_mut((0, 0), (n_i, n_j));
                    h_view.gemm(1.0, &jt_view, &j_at_j, 0.0);

                    workspace.insert_matrix_lut(&h_view, &jac_lut.data_j_v[count]);
                    count += 1;
                }
            }
            if count != jac_lut.data_j_v.len() {
                return Err(SparseSolverError::Invariant {
                    message: format!(
                        "jacobian LUT count mismatch for edge {key}: wrote {count}, expected {}",
                        jac_lut.data_j_v.len()
                    ),
                });
            }
        }

        Ok(workspace
            .neg_grad
            .iter()
            .map(|t| t.abs())
            .fold(0.0, f64::max))
    }

    pub(crate) const fn gradient(&self) -> &na::DVector<f64> {
        &self.workspace.neg_grad
    }

    #[cfg(test)]
    pub(crate) fn workspace_values_ptr(&self) -> *const f64 {
        self.workspace.mat.val().as_ptr()
    }

    pub(crate) fn hessian_mul(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        self.workspace.sym_mul_lower(x)
    }

    /// Solve the assembled normal equations. `None` pins fixed vertices for a
    /// Gauss-Newton step; `Some(lambda)` adds Marquardt-style damping
    /// (`lambda * max(|H_ii|, 1e-6)`) to optimizable vertices and pins fixed ones.
    ///
    /// Diagonal modifications are restored after the solve so repeated solves do
    /// not double-damp/pin the assembled Hessian.
    pub(crate) fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<na::DVector<f64>, SparseSolverError> {
        self.ensure_current(graph)?;
        let mut diag_backup: Vec<(usize, f64)> = Vec::with_capacity(self.workspace.neg_grad.len());

        match damping {
            Some(lambda) => {
                for (&id, &offset) in &self.vertex_map {
                    let Some(vertex) = graph.vertex_raw(id) else {
                        return Err(SparseSolverError::Invariant {
                            message: format!(
                                "vertex {id} missing from graph during sparse assembly"
                            ),
                        });
                    };
                    let dof = vertex.get_optim_size();
                    if vertex.is_optimizable() {
                        for k in 0..dof {
                            let idx = offset + k;
                            let v = self.workspace.mat.get_mut(idx, idx).ok_or_else(|| {
                                SparseSolverError::Invariant {
                                    message: format!(
                                        "missing diagonal entry for vertex {id} dof {k} during damping"
                                    ),
                                }
                            })?;
                            diag_backup.push((idx, *v));
                            let scale = v.abs().max(1e-6);
                            *v += lambda * scale;
                        }
                    } else {
                        // Fixed vertices are pinned, not damped.
                        for k in 0..dof {
                            let idx = offset + k;
                            let v = self.workspace.mat.get_mut(idx, idx).ok_or_else(|| {
                                SparseSolverError::Invariant {
                                    message: format!(
                                        "missing diagonal entry for fixed vertex {id} dof {k} during GN pinning"
                                    ),
                                }
                            })?;
                            diag_backup.push((idx, *v));
                            *v = 1.0;
                        }
                    }
                }
            }
            None => {
                for (&id, &offset) in &self.vertex_map {
                    let Some(vertex) = graph.vertex_raw(id) else {
                        return Err(SparseSolverError::Invariant {
                            message: format!(
                                "vertex {id} missing from graph during sparse assembly"
                            ),
                        });
                    };
                    if vertex.is_optimizable() {
                        continue;
                    }
                    let dof = vertex.get_optim_size();
                    for k in 0..dof {
                        let idx = offset + k;
                        let v = self.workspace.mat.get_mut(idx, idx).ok_or_else(|| {
                            SparseSolverError::Invariant {
                                message: format!(
                                    "missing diagonal entry for fixed vertex {id} dof {k} during GN pinning"
                                ),
                            }
                        })?;
                        diag_backup.push((idx, *v));
                        *v = 1.0;
                    }
                }
            }
        }

        // Preserve the assembled gradient so a damped retry at the same linearization
        // can solve from the same right-hand side without re-linearizing.
        let grad = self.workspace.neg_grad.clone();
        let solve_res = self.workspace.solve();
        let sol = std::mem::replace(&mut self.workspace.neg_grad, grad);
        // Restore diagonal so repeated solves / next linearization see the original Hessian.
        for (idx, old) in diag_backup {
            if let Some(v) = self.workspace.mat.get_mut(idx, idx) {
                *v = old;
            }
        }
        solve_res?;
        Ok(sol)
    }
}

enum IncrementalLut {
    Covered {
        entry: JacobianElement,
        max_block: usize,
        max_residual: usize,
    },
    /// A new edge requires sparse entries not present in the current symbolic pattern.
    NeedsFullRebuild,
}

#[derive(Default, Debug, Clone)]
struct JacobianWorkspace {
    data: HashMap<usize, JacobianElement>,
    /// Largest vertex block and residual dimension over all edges. The
    /// linearize scratch is allocated from these once, so it does not assume
    /// a particular Lie group or `DoF` count.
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
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::lie_types::se2::SE2;
    use crate::vertices::vertex::{SE2Vertex, VertexId};
    use nalgebra as na;

    fn add_between(g: &mut Graph, a: usize, b: usize, dx: f64, dy: f64, dtheta: f64) -> usize {
        let e = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([dx, dy, dtheta]).eexp(),
            [a, b],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.add_edge(e).unwrap().as_usize()
    }

    fn perm_fwd(a: &SparseAssembler) -> Vec<usize> {
        a.workspace.perm().as_ref().arrays().0.to_vec()
    }

    fn build_chain3() -> (Graph, usize, usize, usize) {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
            .unwrap()
            .as_usize();
        let v1 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.1, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        let v2 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.2, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v0, v1, 1.0, 0.0, 0.0);
        add_between(&mut g, v1, v2, 1.0, 0.0, 0.0);
        (g, v0, v1, v2)
    }

    fn solve_delta(g: &mut Graph, a: &mut SparseAssembler) -> na::DVector<f64> {
        let _ = a.linearize(g).unwrap();
        let delta = a.solve(g, None).unwrap();
        assert!(delta.iter().all(|v| v.is_finite()));
        delta
    }

    #[test]
    fn repeated_damped_solves_reuse_same_linearization() {
        let (mut g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let _ = a.linearize(&mut g).unwrap();
        let grad_before = a.gradient().clone();
        let d1 = a.solve(&g, Some(1e-3)).unwrap();
        let d2 = a.solve(&g, Some(1e-3)).unwrap();
        let d3 = a.solve(&g, Some(1.0)).unwrap();
        let grad_after = a.gradient().clone();
        assert!(d1.iter().all(|v| v.is_finite()));
        assert_eq!(
            grad_before, grad_after,
            "damped solve must preserve the assembled gradient for retries"
        );
        assert!(
            (&d1 - &d2).norm() < 1e-12,
            "same damping on the same linearization should reproduce the delta"
        );
        assert!(
            (&d1 - &d3).norm() > 1e-6,
            "changing damping should change the retried delta"
        );
    }

    #[test]
    fn edge_removal_is_incremental_and_keeps_solution() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        solve_delta(&mut g, &mut a);

        g.remove_edge_raw(e02).unwrap();
        a.ensure_current(&g).unwrap();
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "removal should keep perm/symbolic"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn edge_add_covered_by_existing_pattern_is_incremental() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        g.remove_edge_raw(e02).unwrap();
        a.ensure_current(&g).unwrap();
        let perm_before = perm_fwd(&a);

        let _e02b = add_between(&mut g, v0, v2, 2.1, 0.0, 0.0);
        a.ensure_current(&g).unwrap();
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "covered edge add should not rebuild perm"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn edge_add_new_block_reuses_perm_without_metis() {
        let (mut g, v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();

        // Adds a new 0-2 block not present before: pattern grows, but perm can be reused.
        let _e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        a.ensure_current(&g).unwrap();
        assert_eq!(dim_before, a.workspace.dim());
        assert_eq!(
            perm_before,
            perm_fwd(&a),
            "same-dim new block should reuse perm"
        );

        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), dim_before);
    }

    #[test]
    fn append_vertex_layout_reuses_perm_prefix() {
        let (mut g, _v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();

        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);

        a.ensure_current(&g).unwrap();
        let perm_after = perm_fwd(&a);
        assert!(a.workspace.dim() > dim_before);
        assert_eq!(
            &perm_after[..perm_before.len()],
            &perm_before[..],
            "prefix perm preserved"
        );
        assert_eq!(
            perm_after[perm_before.len()..].to_vec(),
            (dim_before..a.workspace.dim()).collect::<Vec<_>>(),
            "new dims appended in identity order"
        );

        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn block_metis_incremental_structural_edits_keep_results() {
        let (mut g, _v0, _v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::BlockMetis).unwrap();
        let perm_before = perm_fwd(&a);
        let _delta = solve_delta(&mut g, &mut a);

        let v3 = g
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.3, 0.0, 0.0]).eexp(),
                true,
            ))
            .unwrap()
            .as_usize();
        add_between(&mut g, v2, v3, 1.0, 0.0, 0.0);

        a.ensure_current(&g).unwrap();
        let perm_after = perm_fwd(&a);
        assert_eq!(
            &perm_after[..perm_before.len()],
            &perm_before[..],
            "block-derived prefix perm preserved"
        );
        let delta = solve_delta(&mut g, &mut a);
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn layout_change_not_append_compatible_rebuilds_but_is_correct() {
        let (mut g, v0, v1, v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        solve_delta(&mut g, &mut a);

        // Toggle optimizability (layout entry changes, not append-compatible).
        if let Some(v) = g.vertex_mut(VertexId::<()>::from_raw(v1)) {
            v.optimizable(false);
        }
        // toggle doesn't bump generation; force a structural bump so ensure_current runs.
        let e_tmp = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        g.remove_edge_raw(e_tmp).unwrap();
        a.ensure_current(&g).unwrap();

        let delta = solve_delta(&mut g, &mut a);
        assert!(delta.iter().all(|v| v.is_finite()));
        assert_eq!(delta.len(), a.workspace.dim());
    }

    #[test]
    fn generation_guard_skips_when_unchanged() {
        let (g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let generation = g.generation();
        let perm_before = perm_fwd(&a);
        let dim_before = a.workspace.dim();
        a.ensure_current(&g).unwrap();
        assert_eq!(a.generation, generation);
        assert_eq!(g.generation(), generation);
        assert_eq!(perm_before, perm_fwd(&a));
        assert_eq!(dim_before, a.workspace.dim());
    }

    #[test]
    fn same_edge_ids_generation_desync_forces_safe_rebuild() {
        let (mut g, _v0, _v1, _v2) = build_chain3();
        let mut a = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        solve_delta(&mut g, &mut a);
        // Simulate desynced generation (e.g. unchecked replacement): generation differs but ids same.
        a.generation = a.generation.wrapping_sub(1);
        let old_gen = a.generation;
        a.ensure_current(&g).unwrap();
        assert_eq!(a.generation, g.generation());
        assert_ne!(old_gen, a.generation);
        let delta = solve_delta(&mut g, &mut a);
        assert!(delta.iter().all(|v| v.is_finite()));
    }
}
