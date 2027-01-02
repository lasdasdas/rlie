use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::impl_solver_ext_inherent;
use crate::solvers::sparse_solver::Ordering;
use crate::solvers::sparse_solver::driver::{
    BatchSolverShell, impl_batch_solver_traits, precheck_batch_graph,
};

use super::assembly::GpuSparseAssembler;
pub use super::error::SparseGpuSolverError;

/// Batch sparse solver using cuDSS on GPU (Gauss-Newton / LM / Dogleg).
///
/// Supports ordinary nonlinear factors only. Linear separator/marginal factors
/// are rejected at construction (`UnsupportedFactorKind`).
///
/// The solver mutably borrows the graph, so concurrent solver runs on the same
/// graph are prevented by the borrow checker.
pub struct SparseGpuSolver<'a> {
    core: BatchSolverShell<'a, GpuSparseAssembler>,
}

impl<'a> SparseGpuSolver<'a> {
    /// Builds a solver. The CUDA/cuDSS dynamic libraries are loaded eagerly;
    /// the CUDA context and cuDSS workspace are created lazily on first solve.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn new(base: &'a mut Graph) -> Result<Self, SparseGpuSolverError> {
        Self::with_ordering(base, Ordering::Amd)
    }

    /// Builds a solver for 2-D data (ordering is ignored by cuDSS).
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn new_2d(base: &'a mut Graph) -> Result<Self, SparseGpuSolverError> {
        Self::with_ordering(base, Ordering::Auto)
    }

    /// Builds a solver. `ordering` is accepted for API parity; cuDSS uses its own reordering.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn with_ordering(
        base: &'a mut Graph,
        _ordering: Ordering,
    ) -> Result<Self, SparseGpuSolverError> {
        precheck_batch_graph(base)?;
        super::workspace::preload_runtime()?;
        Ok(Self {
            core: BatchSolverShell::new(base, ()),
        })
    }

    #[must_use]
    pub const fn graph(&self) -> &Graph {
        self.core.graph()
    }
}

impl_batch_solver_traits!(SparseGpuSolver<'_>, SparseGpuSolverError);
impl_solver_ext_inherent!(SparseGpuSolver, 'a);

#[cfg(test)]
mod tests {
    #![allow(clippy::similar_names)]
    use super::*;
    use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::lie::{LieTrait, TangentW};
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::LMOpts;
    use crate::solvers::sparse_solver::SparseSolver;
    use crate::vertices::vertex::SE2Vertex;

    fn make_se2_chain(n: usize) -> Graph {
        let mut g = Graph::default();
        let mut ids = Vec::new();
        for i in 0..n {
            let x = i as f64 + 0.1 * (i as f64).sin();
            let y = 0.05 * (i as f64).cos();
            let theta = 0.02 * i as f64;
            let pose = TangentW::<SE2>::na_new([x, y, theta]).eexp();
            let fixed = i == 0;
            let id = g
                .add_vertex(SE2Vertex::new(pose, fixed))
                .unwrap()
                .as_usize();
            ids.push(id);
        }
        for i in 1..n {
            let meas = TangentW::<SE2>::na_new([1.0, 0.0, 0.02]).eexp();
            let edge = BetweenSE2EdgeAnalytic::try_new_raw(
                meas,
                [ids[i - 1], ids[i]],
                <SE2 as LieTrait>::JacobianT::identity(),
            )
            .unwrap();
            g.add_edge(edge).unwrap();
        }
        if n > 3 {
            let meas = TangentW::<SE2>::na_new([(n - 1) as f64, 0.0, 0.02 * (n - 1) as f64]).eexp();
            let edge = BetweenSE2EdgeAnalytic::try_new_raw(
                meas,
                [ids[0], ids[n - 1]],
                <SE2 as LieTrait>::JacobianT::identity() * 0.5,
            )
            .unwrap();
            g.add_edge(edge).unwrap();
        }
        g
    }

    #[test]
    fn gpu_solver_matches_sparse_solver_on_se2_chain() {
        let mut g_cpu = make_se2_chain(8);
        let mut g_gpu = make_se2_chain(8);

        let cpu_res = SparseSolver::new(&mut g_cpu)
            .unwrap()
            .solve_lm(LMOpts::default())
            .unwrap();

        let mut gpu_solver = match SparseGpuSolver::new(&mut g_gpu) {
            Ok(s) => s,
            Err(SparseGpuSolverError::RuntimeUnavailable { message }) => {
                eprintln!("skipping GPU test: {message}");
                return;
            }
            Err(e) => panic!("unexpected GPU solver init error: {e}"),
        };
        let gpu_res = match gpu_solver.solve_lm(LMOpts::default()) {
            Ok(r) => r,
            Err(SparseGpuSolverError::RuntimeUnavailable { message }) => {
                eprintln!("skipping GPU test: {message}");
                return;
            }
            Err(e) => panic!("GPU solve failed: {e}"),
        };

        assert!(cpu_res.chi.is_finite());
        assert!(gpu_res.chi.is_finite());
        assert!(
            (cpu_res.chi - gpu_res.chi).abs() < 1e-6,
            "chi mismatch: cpu={} gpu={}",
            cpu_res.chi,
            gpu_res.chi
        );
        assert!(
            (cpu_res.err - gpu_res.err).abs() < 1e-6,
            "residual norm mismatch: cpu={} gpu={}",
            cpu_res.err,
            gpu_res.err
        );
    }
}
