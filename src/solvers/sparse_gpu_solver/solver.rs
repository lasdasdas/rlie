use crate::solvers::graph::{Graph, VertexStateBackup};
use crate::solvers::lm_policy::{StepDecision, chi2_converged, decide_lm_step, gradient_converged};
use crate::solvers::solver_traits::{
    Dogleg, DoglegOpts, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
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
    base: &'a mut Graph,
    assembler: Option<GpuSparseAssembler>,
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
        Self::with_ordering(base, crate::solvers::sparse_solver::Ordering::Amd)
    }

    /// Builds a solver for 2-D data.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn new_2d(base: &'a mut Graph) -> Result<Self, SparseGpuSolverError> {
        Self::new(base)
    }

    /// Builds a solver. `ordering` is accepted for API parity; cuDSS uses its own reordering.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn with_ordering(
        base: &'a mut Graph,
        _ordering: crate::solvers::sparse_solver::Ordering,
    ) -> Result<Self, SparseGpuSolverError> {
        base.validate()?;
        super::workspace::preload_runtime()?;
        for edge_id in base.factor_ids() {
            let Some(edge) = base.factor_raw(edge_id) else {
                continue;
            };
            if edge.is_linear_factor() {
                return Err(
                    crate::solvers::sparse_solver::SparseSolverError::UnsupportedFactorKind {
                        edge: edge_id,
                    }
                    .into(),
                );
            }
        }
        Ok(Self {
            base,
            assembler: None,
        })
    }

    #[must_use]
    pub const fn graph(&self) -> &Graph {
        self.base
    }

    /// Solves with Gauss-Newton.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] on graph/linearization/factorization failures.
    pub fn solve_gn(&mut self, opts: GNOpts) -> Result<SolveResult, SparseGpuSolverError> {
        <Self as SolverTraits<GN>>::solve(self, opts)
    }

    /// Solves with Levenberg-Marquardt.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] on graph/linearization/factorization failures.
    pub fn solve_lm(&mut self, opts: LMOpts) -> Result<SolveResult, SparseGpuSolverError> {
        <Self as SolverTraits<LM>>::solve(self, opts)
    }

    /// Solves with Powell dogleg.
    ///
    /// # Errors
    ///
    /// Returns [`SparseGpuSolverError`] on graph/linearization/factorization failures.
    pub fn solve_dogleg(&mut self, opts: DoglegOpts) -> Result<SolveResult, SparseGpuSolverError> {
        <Self as SolverTraits<Dogleg>>::solve(self, opts)
    }

    fn assembler_and_base(
        &mut self,
    ) -> Result<(&mut Graph, &mut GpuSparseAssembler), SparseGpuSolverError> {
        if self.assembler.is_none() {
            self.assembler = Some(GpuSparseAssembler::try_new(self.base)?);
        }
        let Self {
            base, assembler, ..
        } = self;
        let Some(assembler) = assembler.as_mut() else {
            return Err(
                crate::solvers::sparse_solver::SparseSolverError::Invariant {
                    message: "gpu sparse assembler was not initialized".to_string(),
                }
                .into(),
            );
        };
        Ok((&mut **base, assembler))
    }
}

impl SolverTraits<GN> for SparseGpuSolver<'_> {
    type Error = SparseGpuSolverError;

    fn solve(&mut self, opts: GNOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let gn = opts;
        let generation = self.base.generation();
        let lm = LMOpts {
            max_iter: gn.max_iter,
            chi2_tol: gn.chi2_tol,
            grad_tol: gn.grad_tol,
            ..LMOpts::default()
        };

        let (base, assembler) = self.assembler_and_base()?;
        let mut vertex_backup = VertexStateBackup::default();
        let mut curr_chi2 = 0.0;
        let mut curr_err = 0.0;
        let mut state_evaluated = false;

        for _ in 0..gn.max_iter {
            let max_abs_gradient = assembler.linearize(base)?;
            if !state_evaluated {
                curr_chi2 = assembler.chi2();
                curr_err = assembler.residual_norm();
                state_evaluated = true;
            }
            if gradient_converged(max_abs_gradient, gn.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: curr_err,
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let delta = assembler.solve(base, None)?;
            if let Err(e) = base.backup_and_update_delta(&delta, &mut vertex_backup) {
                base.restore_from_backup(&vertex_backup);
                return Err(e.into());
            }
            let (new_chi2, new_err) = match base.chi2_and_residual_norm() {
                Ok(v) => v,
                Err(e) => {
                    base.restore_from_backup(&vertex_backup);
                    return Err(e.into());
                }
            };
            if !new_chi2.is_finite() {
                base.restore_from_backup(&vertex_backup);
                return Err(
                    crate::solvers::sparse_solver::SparseSolverError::Invariant {
                        message: format!("non-finite chi2 during solve step: {new_chi2}"),
                    }
                    .into(),
                );
            }
            match decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.norm()),
                0.0,
                &lm,
                true,
                None,
            ) {
                StepDecision::Accept {
                    converged,
                    stop_reason,
                    ..
                } => {
                    curr_chi2 = new_chi2;
                    curr_err = new_err;
                    if converged {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: curr_err,
                            stop_reason,
                        });
                    }
                }
                StepDecision::Reject { stop_reason, .. } => {
                    base.restore_from_backup(&vertex_backup);
                    if let Some(stop_reason) = stop_reason {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: curr_err,
                            stop_reason,
                        });
                    }
                    break;
                }
            }
        }

        if generation != base.generation() {
            return Err(
                crate::solvers::sparse_solver::SparseSolverError::Invariant {
                    message: "graph topology changed during solve".to_string(),
                }
                .into(),
            );
        }
        if !state_evaluated {
            curr_chi2 = base.chi2()?;
            curr_err = base.residual()?.norm();
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: curr_err,
            stop_reason: StopReason::IterReached,
        })
    }
}

impl SolverTraits<LM> for SparseGpuSolver<'_> {
    type Error = SparseGpuSolverError;

    #[allow(clippy::too_many_lines)]
    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let lm = opts;
        let generation = self.base.generation();
        let mut lambda = lm.lambda_init.max(lm.lambda_min);

        let (base, assembler) = self.assembler_and_base()?;
        let mut vertex_backup = VertexStateBackup::default();
        let mut curr_chi2 = 0.0;
        let mut curr_err = 0.0;
        let mut state_evaluated = false;
        let mut needs_linearize = true;

        for _ in 0..lm.max_iter {
            if needs_linearize {
                let max_abs_gradient = assembler.linearize(base)?;
                if !state_evaluated {
                    curr_chi2 = assembler.chi2();
                    curr_err = assembler.residual_norm();
                    state_evaluated = true;
                }
                if gradient_converged(max_abs_gradient, lm.grad_tol) {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: curr_err,
                        stop_reason: StopReason::GradientThresh,
                    });
                }
                needs_linearize = false;
            }

            let delta = match assembler.solve(base, Some(lambda)) {
                Ok(d) => d,
                Err(SparseGpuSolverError::Sparse(
                    crate::solvers::sparse_solver::SparseSolverError::FactorizationFailed {
                        ..
                    },
                )) => {
                    // Damping recovery: increase lambda and retry the damped solve
                    // at the unchanged linearization instead of re-linearizing.
                    lambda *= lm.lambda_factor.max(2.0);
                    if lambda > lm.lambda_max {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: curr_err,
                            stop_reason: StopReason::MaxLambda,
                        });
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };
            if let Err(e) = base.backup_and_update_delta(&delta, &mut vertex_backup) {
                base.restore_from_backup(&vertex_backup);
                return Err(e.into());
            }
            let (new_chi2, new_err) = match base.chi2_and_residual_norm() {
                Ok(v) => v,
                Err(e) => {
                    base.restore_from_backup(&vertex_backup);
                    return Err(e.into());
                }
            };
            if !new_chi2.is_finite() {
                base.restore_from_backup(&vertex_backup);
                return Err(
                    crate::solvers::sparse_solver::SparseSolverError::Invariant {
                        message: format!("non-finite chi2 during solve step: {new_chi2}"),
                    }
                    .into(),
                );
            }
            match decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.norm()),
                lambda,
                &lm,
                false,
                None,
            ) {
                StepDecision::Accept {
                    converged,
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    curr_chi2 = new_chi2;
                    curr_err = new_err;
                    lambda = lambda_next;
                    if converged {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: curr_err,
                            stop_reason,
                        });
                    }
                    needs_linearize = true;
                }
                StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    base.restore_from_backup(&vertex_backup);
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: curr_err,
                            stop_reason,
                        });
                    }
                    // State rolled back: reuse H/g/J and retry only the damped solve.
                }
            }
        }

        if generation != base.generation() {
            return Err(
                crate::solvers::sparse_solver::SparseSolverError::Invariant {
                    message: "graph topology changed during solve".to_string(),
                }
                .into(),
            );
        }
        if !state_evaluated {
            curr_chi2 = base.chi2()?;
            curr_err = base.residual()?.norm();
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: curr_err,
            stop_reason: StopReason::IterReached,
        })
    }
}

impl SolverTraits<Dogleg> for SparseGpuSolver<'_> {
    type Error = SparseGpuSolverError;

    #[allow(clippy::too_many_lines)]
    fn solve(&mut self, opts: DoglegOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let generation = self.base.generation();
        let (base, assembler) = self.assembler_and_base()?;
        let mut vertex_backup = VertexStateBackup::default();
        let mut curr_chi2 = 0.0;
        let mut curr_err = 0.0;
        let mut state_evaluated = false;
        let mut radius = opts.radius_init;

        for _ in 0..opts.max_iter {
            let max_abs_gradient = assembler.linearize(base)?;
            if !state_evaluated {
                curr_chi2 = assembler.chi2();
                curr_err = assembler.residual_norm();
                state_evaluated = true;
            }
            if gradient_converged(max_abs_gradient, opts.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: curr_err,
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let b = assembler.gradient().clone();
            let g = -&b;
            let gg = g.dot(&g);
            if !gg.is_finite() || gg <= 0.0 {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: curr_err,
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let h_g = assembler.hessian_mul(&g);
            let g_h_g = g.dot(&h_g);
            let have_curvature = g_h_g.is_finite() && g_h_g > 0.0;
            let alpha = if have_curvature { gg / g_h_g } else { 0.0 };
            let delta_sd = if have_curvature {
                &g * (-alpha)
            } else {
                let n = gg.sqrt();
                &g * (-(radius / n))
            };

            let delta_gn = assembler.solve(base, None)?;
            let gn_norm = delta_gn.norm();
            let sd_norm = delta_sd.norm();

            let (delta, pred_f) = if gn_norm <= radius {
                let pred = 0.5 * b.dot(&delta_gn);
                (delta_gn, pred)
            } else if sd_norm >= radius {
                let scale = if sd_norm > 0.0 { radius / sd_norm } else { 0.0 };
                let d = &delta_sd * scale;
                let tau = if gg > 0.0 { radius / gg.sqrt() } else { 0.0 };
                let pred = if have_curvature {
                    tau * gg - 0.5 * tau * tau * g_h_g
                } else {
                    tau * gg
                };
                (d, pred)
            } else {
                let dseg = &delta_gn - &delta_sd;
                let a = dseg.dot(&dseg);
                let bb = 2.0 * delta_sd.dot(&dseg);
                let c = radius.mul_add(-radius, delta_sd.dot(&delta_sd));
                let disc = (bb * bb - 4.0 * a * c).max(0.0);
                let beta = if a > 0.0 {
                    ((-bb + disc.sqrt()) / (2.0 * a)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dstep = &delta_sd + &dseg * beta;
                let pred = if have_curvature {
                    let h_delta = &h_g * (-alpha) + (&(&g * (-1.0)) + &h_g * alpha) * beta;
                    0.5f64.mul_add(-dstep.dot(&h_delta), -g.dot(&dstep))
                } else {
                    -g.dot(&dstep)
                };
                (dstep, pred)
            };

            let step_norm = delta.norm();
            if step_norm < opts.step_tol {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: curr_err,
                    stop_reason: StopReason::StepThresh,
                });
            }

            let pred_chi2 = pred_f;
            if !pred_chi2.is_finite() || pred_chi2 <= 0.0 {
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: curr_err,
                        stop_reason: StopReason::TrustRegionTooSmall,
                    });
                }
                continue;
            }

            if let Err(e) = base.backup_and_update_delta(&delta, &mut vertex_backup) {
                base.restore_from_backup(&vertex_backup);
                return Err(e.into());
            }
            let (new_chi2, new_err) = match base.chi2_and_residual_norm() {
                Ok(v) => v,
                Err(e) => {
                    base.restore_from_backup(&vertex_backup);
                    return Err(e.into());
                }
            };
            if !new_chi2.is_finite() {
                base.restore_from_backup(&vertex_backup);
                return Err(
                    crate::solvers::sparse_solver::SparseSolverError::Invariant {
                        message: format!("non-finite chi2 during solve step: {new_chi2}"),
                    }
                    .into(),
                );
            }
            let actual = curr_chi2 - new_chi2;
            let rho = actual / pred_chi2;

            if rho >= opts.eta && actual.is_finite() && actual > 0.0 {
                let prev = curr_chi2;
                curr_chi2 = new_chi2;
                curr_err = new_err;
                if gn_norm <= radius + 1e-12 || rho > 0.75 {
                    radius = (radius * opts.grow).min(opts.radius_max);
                }
                if chi2_converged(prev, curr_chi2, opts.chi2_tol) {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: curr_err,
                        stop_reason: StopReason::ChiThresh,
                    });
                }
            } else {
                base.restore_from_backup(&vertex_backup);
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: curr_err,
                        stop_reason: StopReason::TrustRegionTooSmall,
                    });
                }
            }
        }

        if generation != base.generation() {
            return Err(
                crate::solvers::sparse_solver::SparseSolverError::Invariant {
                    message: "graph topology changed during solve".to_string(),
                }
                .into(),
            );
        }
        if !state_evaluated {
            curr_chi2 = base.chi2()?;
            curr_err = base.residual()?.norm();
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: curr_err,
            stop_reason: StopReason::IterReached,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::similar_names)]
    use super::*;
    use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::lie::{LieTrait, TangentW};
    use crate::solvers::graph::Graph;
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
