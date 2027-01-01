use std::collections::HashMap;

use nalgebra as na;

use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::sparse_solver::SparseSolverError;
use crate::solvers::sparse_solver::assembly::{
    JacobianWorkspace, LayoutSignature, LinearizerScratch, PlanUpdateOutcome, SparseAssembler,
    SymbolicBuild, apply_diagonal_adjustment, build_diag_plan, restore_diagonal_adjustment,
    update_plans_incremental,
};
use crate::solvers::sparse_solver::driver::SparseAssemblerOps;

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
        let (optimizable_diag, fixed_diag) = build_diag_plan(&layout_sig, |row, col| {
            workspace.try_get_value_index_original(row, col)
        })?;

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

        #[cfg(feature = "par-scatter")]
        self.scratch.invalidate_scatter();
        let outcome = {
            let Self {
                jacobian_ws,
                workspace,
                vertex_map,
                ..
            } = self;
            update_plans_incremental(graph, jacobian_ws, vertex_map, |row, col| {
                workspace.try_get_value_index_original(row, col)
            })?
        };
        match outcome {
            PlanUpdateOutcome::SameFactorIds | PlanUpdateOutcome::NeedsSymbolicRebuild => {
                self.rebuild(graph)?;
            }
            PlanUpdateOutcome::Updated => {
                self.generation = graph.generation();
                self.layout_sig = new_layout;
            }
        }
        Ok(())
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

        let state = apply_diagonal_adjustment(
            workspace.values_mut(),
            optimizable_diag,
            fixed_diag,
            diag_backup,
            damping,
        );
        let solve_res = workspace.solve();
        restore_diagonal_adjustment(
            workspace.values_mut(),
            optimizable_diag,
            fixed_diag,
            diag_backup,
            state,
        );
        solve_res
    }
}

#[allow(clippy::use_self)]
impl SparseAssemblerOps for GpuSparseAssembler {
    type Error = SparseGpuSolverError;

    fn linearize(&mut self, graph: &mut Graph) -> Result<f64, Self::Error> {
        Self::linearize(self, graph)
    }

    fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<na::DVector<f64>, Self::Error> {
        Self::solve(self, graph, damping)
    }

    fn chi2(&self) -> f64 {
        Self::chi2(self)
    }

    fn residual_norm(&self) -> f64 {
        Self::residual_norm(self)
    }

    fn gradient(&self) -> &na::DVector<f64> {
        Self::gradient(self)
    }

    fn hessian_mul(&self, x: &na::DVector<f64>) -> na::DVector<f64> {
        Self::hessian_mul(self, x)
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
