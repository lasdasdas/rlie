use std::collections::{HashMap, HashSet};

use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::sparse_solver::SparseSolverError;
use crate::solvers::sparse_solver::assembly::{
    FactorPlan, JacobianWorkspace, LayoutSignature, LinearizerScratch, LutBlock, SlotPlan,
    SparseAssembler, SymbolicBuild,
};

use super::error::SparseGpuSolverError;
use super::workspace::GpuWorkspace;

pub(crate) struct GpuSparseAssembler {
    vertex_map: HashMap<usize, usize>,
    jacobian_ws: JacobianWorkspace,
    workspace: GpuWorkspace,
    generation: u64,
    layout_sig: LayoutSignature,
    scratch: LinearizerScratch,
    optimizable_diag: Vec<usize>,
    fixed_diag: Vec<usize>,
    diag_backup: Vec<f64>,
    last_chi2: f64,
    last_residual_norm_sq: f64,
}

impl GpuSparseAssembler {
    pub(crate) fn try_new(graph: &Graph) -> Result<Self, SparseGpuSolverError> {
        let layout = graph.vertex_layout()?;
        let vertex_map = layout.offsets.clone();
        let cols = layout.total_dof;
        let factor_ids = graph.factor_ids();

        // Reuse SparseAssembler's symbolic/plan builder (original-order indices).
        let SymbolicBuild {
            symbolic,
            jacobian_ws,
        } = SparseAssembler::build_symbolic(graph, &vertex_map, cols, &factor_ids)?;
        let col_ptr = symbolic.col_ptr().to_vec();
        let row_idx = symbolic.row_idx().to_vec();
        let workspace = GpuWorkspace::new(cols, &col_ptr, &row_idx)?;
        let layout_sig = LayoutSignature::from_graph(graph)?;
        let (optimizable_diag, fixed_diag) = Self::build_diag_plan(&workspace, &layout_sig)?;

        Ok(Self {
            vertex_map,
            jacobian_ws,
            workspace,
            generation: graph.generation(),
            layout_sig,
            scratch: LinearizerScratch::default(),
            optimizable_diag,
            fixed_diag,
            diag_backup: Vec::new(),
            last_chi2: 0.0,
            last_residual_norm_sq: 0.0,
        })
    }

    fn build_diag_plan(
        workspace: &GpuWorkspace,
        layout_sig: &LayoutSignature,
    ) -> Result<(Vec<usize>, Vec<usize>), SparseSolverError> {
        let mut optimizable_diag = Vec::new();
        let mut fixed_diag = Vec::new();
        for (id, offset, dof, is_optimizable) in &layout_sig.entries {
            let target = if *is_optimizable {
                &mut optimizable_diag
            } else {
                &mut fixed_diag
            };
            for k in 0..*dof {
                let idx = offset + k;
                let pos = workspace
                    .try_get_value_index_original(idx, idx)
                    .ok_or_else(|| SparseSolverError::Invariant {
                        message: format!(
                            "missing diagonal entry for vertex {id} dof {k} in symbolic pattern"
                        ),
                    })?;
                target.push(pos);
            }
        }
        Ok((optimizable_diag, fixed_diag))
    }

    fn rebuild(&mut self, graph: &Graph) -> Result<(), SparseGpuSolverError> {
        *self = Self::try_new(graph)?;
        Ok(())
    }

    pub(crate) fn ensure_current(&mut self, graph: &Graph) -> Result<(), SparseGpuSolverError> {
        if self.generation == graph.generation() {
            return Ok(());
        }

        let new_layout = LayoutSignature::from_graph(graph)?;
        let layout_changed = new_layout != self.layout_sig;

        if layout_changed {
            // Any layout change rebuilds the workspace and cuDSS analysis state.
            self.rebuild(graph)?;
            return Ok(());
        }

        let new_factor_ids: HashSet<usize> = graph.factor_ids().into_iter().collect();
        let old_factor_ids: HashSet<usize> = self
            .jacobian_ws
            .plans
            .iter()
            .map(|plan| plan.edge_id)
            .collect();

        if new_factor_ids == old_factor_ids {
            self.rebuild(graph)?;
            return Ok(());
        }

        // Removals: drop plans (symbolic superset remains safe).
        self.jacobian_ws
            .plans
            .retain(|plan| new_factor_ids.contains(&plan.edge_id));

        let mut added: Vec<usize> = new_factor_ids
            .iter()
            .copied()
            .filter(|id| !old_factor_ids.contains(id))
            .collect();
        added.sort_unstable();

        if !added.is_empty() {
            let mut new_entries = Vec::new();
            let mut needs_pattern_rebuild = false;
            for edge_id in added {
                let Some(edge) = graph.factor_raw(edge_id) else {
                    return Err(SparseSolverError::MissingFactor { edge: edge_id }.into());
                };
                match self.build_factor_plan(graph, edge_id, edge)? {
                    Some((plan, max_block, max_residual)) => {
                        new_entries.push((plan, max_block, max_residual));
                    }
                    None => {
                        needs_pattern_rebuild = true;
                        break;
                    }
                }
            }

            if needs_pattern_rebuild {
                self.rebuild(graph)?;
                return Ok(());
            }

            for (plan, max_block, max_residual) in new_entries {
                self.jacobian_ws.max_block = self.jacobian_ws.max_block.max(max_block);
                self.jacobian_ws.max_residual = self.jacobian_ws.max_residual.max(max_residual);
                self.jacobian_ws.plans.push(plan);
            }
            self.jacobian_ws
                .plans
                .sort_unstable_by_key(|plan| plan.edge_id);
        }

        #[cfg(feature = "par-scatter")]
        self.scratch.invalidate_scatter();
        self.generation = graph.generation();
        self.layout_sig = new_layout;
        // Structure unchanged => keep workspace and its analysis.
        Ok(())
    }

    fn build_factor_plan(
        &self,
        graph: &Graph,
        edge_id: usize,
        edge: &dyn EdgeTrait,
    ) -> Result<Option<(FactorPlan, usize, usize)>, SparseGpuSolverError> {
        let ii = edge.vertices();
        let mut slots = Vec::with_capacity(ii.len());
        let mut optimizable = Vec::with_capacity(ii.len());
        for &v_id in ii {
            let Some(vertex) = graph.vertex_raw(v_id) else {
                return Err(
                    SparseSolverError::Graph(GraphError::UnknownVertex { id: v_id }).into(),
                );
            };
            optimizable.push(vertex.is_optimizable());
        }

        let max_residual = edge.get_info().ncols();
        let mut max_block = 0usize;
        for (slot, &is_opt) in optimizable.iter().enumerate() {
            let cols = edge.jacobian_cols(slot).map_err(|source| {
                SparseGpuSolverError::Sparse(SparseSolverError::EdgeEvaluation {
                    edge: edge_id,
                    source,
                })
            })?;
            max_block = max_block.max(cols);
            slots.push(SlotPlan {
                vertex_id: ii[slot],
                offset: 0,
                optimizable: is_opt,
                cols,
            });
        }

        let mut plan = FactorPlan {
            edge_id,
            slots,
            lut_blocks: Vec::new(),
            lut_indices: Vec::new(),
        };
        for i in 0..ii.len() {
            if !plan.slots[i].optimizable {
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
            let rows_i = plan.slots[i].cols;
            plan.slots[i].offset = offset_i;

            for j in 0..ii.len() {
                if !plan.slots[j].optimizable {
                    continue;
                }
                let cols_j = plan.slots[j].cols;
                let offset_j =
                    *self
                        .vertex_map
                        .get(&ii[j])
                        .ok_or(SparseSolverError::MissingVertexMap {
                            edge: edge_id,
                            slot: j,
                            vertex: ii[j],
                        })?;
                plan.slots[j].offset = offset_j;

                if offset_i == offset_j {
                    let start = plan.lut_indices.len();
                    for j_idx in 0..cols_j {
                        for i_idx in j_idx..rows_i {
                            let row = offset_i + i_idx;
                            let col = offset_j + j_idx;
                            let Some(idx) = self.workspace.try_get_value_index_original(row, col)
                            else {
                                return Ok(None);
                            };
                            plan.lut_indices.push(idx);
                        }
                    }
                    plan.lut_blocks.push(LutBlock {
                        is_diag: true,
                        len: plan.lut_indices.len() - start,
                        start,
                    });
                } else if offset_j < offset_i {
                    let start = plan.lut_indices.len();
                    for j_idx in 0..cols_j {
                        for i_idx in 0..rows_i {
                            let row = offset_i + i_idx;
                            let col = offset_j + j_idx;
                            let Some(idx) = self.workspace.try_get_value_index_original(row, col)
                            else {
                                return Ok(None);
                            };
                            plan.lut_indices.push(idx);
                        }
                    }
                    plan.lut_blocks.push(LutBlock {
                        is_diag: false,
                        len: plan.lut_indices.len() - start,
                        start,
                    });
                }
            }
        }

        Ok(Some((plan, max_block, max_residual)))
    }

    pub(crate) fn linearize(&mut self, graph: &mut Graph) -> Result<f64, SparseGpuSolverError> {
        self.ensure_current(graph)?;
        self.workspace.reset_val();

        let (total_chi2, residual_norm_sq) = {
            let Self {
                jacobian_ws,
                workspace,
                scratch,
                ..
            } = self;
            let (neg_grad, values) = workspace.neg_grad_and_values_mut();
            scratch
                .linearize(graph, jacobian_ws, neg_grad, values)
                .map_err(SparseGpuSolverError::Sparse)?
        };

        if !total_chi2.is_finite() {
            return Err(SparseGpuSolverError::Sparse(SparseSolverError::Graph(
                GraphError::NonFinite {
                    message: "graph chi2 is non-finite".to_owned(),
                },
            )));
        }
        self.last_chi2 = total_chi2;
        self.last_residual_norm_sq = residual_norm_sq;

        Ok(self
            .workspace
            .neg_grad_mut()
            .iter()
            .map(|t| t.abs())
            .fold(0.0, f64::max))
    }

    pub(crate) const fn chi2(&self) -> f64 {
        self.last_chi2
    }

    pub(crate) fn residual_norm(&self) -> f64 {
        self.last_residual_norm_sq.sqrt()
    }

    pub(crate) const fn gradient(&self) -> &na::DVector<f64> {
        &self.workspace.neg_grad
    }

    pub(crate) fn hessian_mul(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        self.workspace.sym_mul_lower(x)
    }

    pub(crate) fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<na::DVector<f64>, SparseGpuSolverError> {
        self.ensure_current(graph)?;
        let Self {
            workspace,
            optimizable_diag,
            fixed_diag,
            diag_backup,
            ..
        } = self;

        match damping {
            Some(lambda) => {
                let opt_len = optimizable_diag.len();
                let total = opt_len + fixed_diag.len();
                diag_backup.resize(total, 0.0);
                let vals = workspace.values_mut();
                for (slot, &idx) in optimizable_diag.iter().enumerate() {
                    let v = &mut vals[idx];
                    diag_backup[slot] = *v;
                    let scale = v.abs().max(1e-6);
                    *v += lambda * scale;
                }
                for (k, &idx) in fixed_diag.iter().enumerate() {
                    let v = &mut vals[idx];
                    diag_backup[opt_len + k] = *v;
                    *v = 1.0;
                }

                let solve_res = workspace.solve();
                let vals = workspace.values_mut();
                for (slot, &idx) in optimizable_diag.iter().enumerate() {
                    vals[idx] = diag_backup[slot];
                }
                for (k, &idx) in fixed_diag.iter().enumerate() {
                    vals[idx] = diag_backup[opt_len + k];
                }
                solve_res
            }
            None => {
                let total = fixed_diag.len();
                diag_backup.resize(total, 0.0);
                let vals = workspace.values_mut();
                for (slot, &idx) in fixed_diag.iter().enumerate() {
                    let v = &mut vals[idx];
                    diag_backup[slot] = *v;
                    *v = 1.0;
                }
                let solve_res = workspace.solve();
                let vals = workspace.values_mut();
                for (slot, &idx) in fixed_diag.iter().enumerate() {
                    vals[idx] = diag_backup[slot];
                }
                solve_res
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::solvers::sparse_solver::Ordering;
    use crate::solvers::sparse_solver::assembly::SparseAssembler;
    use crate::vertices::vertex::SE2Vertex;

    fn add_between(g: &mut Graph, a: usize, b: usize, dx: f64, dy: f64, dtheta: f64) -> usize {
        let e = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([dx, dy, dtheta]).eexp(),
            [a, b],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.add_edge(e).unwrap().as_usize()
    }

    fn assert_linearize_matches(
        cpu: &mut SparseAssembler,
        gpu: &mut GpuSparseAssembler,
        g: &mut Graph,
    ) {
        let cpu_grad = cpu.linearize(g).unwrap();
        let gpu_grad = gpu.linearize(g).unwrap();
        assert!(
            (cpu_grad - gpu_grad).abs() <= 1e-10 * cpu_grad.abs().max(1.0),
            "max gradient mismatch: cpu={cpu_grad} gpu={gpu_grad}"
        );
        assert!(
            (cpu.chi2() - gpu.chi2()).abs() <= 1e-9 * cpu.chi2().abs().max(1.0),
            "chi2 mismatch: cpu={} gpu={}",
            cpu.chi2(),
            gpu.chi2()
        );
        assert_eq!(cpu.gradient().len(), gpu.gradient().len());
        for (c, g_val) in cpu.gradient().iter().zip(gpu.gradient().iter()) {
            assert!(
                (c - g_val).abs() <= 1e-10 * c.abs().max(1.0),
                "gradient mismatch: cpu={c} gpu={g_val}"
            );
        }
    }

    #[test]
    fn gpu_assembler_incremental_edits_match_cpu() {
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
        let _e01 = add_between(&mut g, v0, v1, 1.0, 0.0, 0.0);
        let _e12 = add_between(&mut g, v1, v2, 1.0, 0.0, 0.0);

        let mut cpu = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let mut gpu = match GpuSparseAssembler::try_new(&g) {
            Ok(a) => a,
            Err(SparseGpuSolverError::RuntimeUnavailable { message }) => {
                eprintln!("skipping GPU assembler test: {message}");
                return;
            }
            Err(e) => panic!("unexpected GPU assembler init error: {e}"),
        };

        assert_linearize_matches(&mut cpu, &mut gpu, &mut g);

        // New block 0-2 forces a symbolic/workspace rebuild.
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        assert_linearize_matches(&mut cpu, &mut gpu, &mut g);

        // Removing it keeps the symbolic superset and drops the plan incrementally.
        g.remove_edge_raw(e02).unwrap();
        assert_linearize_matches(&mut cpu, &mut gpu, &mut g);

        // Editing an existing block adds/removes plans without rebuilding the pattern.
        let e01b = add_between(&mut g, v0, v1, 1.0, 0.01, 0.0);
        assert_linearize_matches(&mut cpu, &mut gpu, &mut g);
        g.remove_edge_raw(e01b).unwrap();
        assert_linearize_matches(&mut cpu, &mut gpu, &mut g);
    }
}
