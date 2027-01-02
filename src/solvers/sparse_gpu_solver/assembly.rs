use faer::sparse::SymbolicSparseColMat;
use nalgebra as na;

use crate::solvers::graph::Graph;
use crate::solvers::sparse_solver::assembly::{
    AssemblerBuildContext, AssemblerCore, JacobianWorkspace, SparseAssemblerBackend,
};
use crate::solvers::sparse_solver::driver::BatchAssembler;

use super::error::SparseGpuSolverError;
use super::workspace::GpuWorkspace;

#[derive(Clone, Copy)]
pub(crate) struct GpuBackend;

pub(crate) type GpuSparseAssembler = AssemblerCore<GpuBackend>;

impl AssemblerCore<GpuBackend> {
    pub(crate) fn try_new(graph: &Graph) -> Result<Self, SparseGpuSolverError> {
        let layout = graph.vertex_layout()?;
        Self::try_new_with_layout(graph, layout, GpuBackend)
    }
}

impl BatchAssembler for GpuSparseAssembler {
    type Config = ();

    fn build(graph: &Graph, (): ()) -> Result<Self, Self::Error> {
        Self::try_new(graph)
    }
}

impl SparseAssemblerBackend for GpuBackend {
    type Workspace = GpuWorkspace;
    type Error = SparseGpuSolverError;

    fn build_workspace(
        &self,
        ctx: &AssemblerBuildContext<'_>,
        symbolic: SymbolicSparseColMat<usize>,
        _jacobian_ws: &mut JacobianWorkspace,
    ) -> Result<GpuWorkspace, SparseGpuSolverError> {
        let col_ptr = symbolic.col_ptr().to_vec();
        let row_idx = symbolic.row_idx().to_vec();
        GpuWorkspace::new(ctx.layout.total_dof, &col_ptr, &row_idx)
    }

    fn reset_workspace(workspace: &mut GpuWorkspace) {
        workspace.reset_val();
    }

    fn values_mut(workspace: &mut GpuWorkspace) -> &mut [f64] {
        workspace.values_mut()
    }

    fn neg_grad(workspace: &GpuWorkspace) -> &na::DVector<f64> {
        &workspace.neg_grad
    }

    fn linearize_buffers(workspace: &mut GpuWorkspace) -> (&mut na::DVector<f64>, &mut [f64]) {
        workspace.neg_grad_and_values_mut()
    }

    fn try_get_value_index(workspace: &GpuWorkspace, row: usize, col: usize) -> Option<usize> {
        workspace.try_get_value_index_original(row, col)
    }

    fn sym_mul_lower(workspace: &GpuWorkspace, x: &na::DVector<f64>) -> na::DVector<f64> {
        workspace.sym_mul_lower(x)
    }

    fn solve_workspace(
        workspace: &mut GpuWorkspace,
    ) -> Result<na::DVector<f64>, SparseGpuSolverError> {
        workspace.solve()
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
