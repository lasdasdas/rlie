//! Shared Gauss-Newton / Levenberg-Marquardt / Powell-dogleg drivers for the
//! CPU and GPU sparse solvers.
//!
//! The only solver-specific pieces are how a linear system is solved (assembler
//! operations) and how errors are represented (`BatchSolverError`).

use crate::solvers::graph::{Graph, GraphError, VertexStateBackup};
use crate::solvers::lm_policy::{StepDecision, chi2_converged, decide_lm_step, gradient_converged};
use crate::solvers::solver_traits::{
    Dogleg, DoglegOpts, GN, GNOpts, LM, LMOpts, OptValidationError, SolveResult, SolverTraits,
    StopReason,
};

use super::SparseSolverError;

/// Validates graph structure and rejects linear factors unsupported by batch solvers.
pub(crate) fn precheck_batch_graph(graph: &Graph) -> Result<(), SparseSolverError> {
    graph.validate()?;
    for edge_id in graph.factor_ids() {
        let Some(edge) = graph.factor_raw(edge_id) else {
            continue;
        };
        if edge.is_linear_factor() {
            return Err(SparseSolverError::UnsupportedFactorKind { edge: edge_id });
        }
    }
    Ok(())
}

/// Error type accepted by the shared batch-solver drivers.
pub(crate) trait BatchSolverError:
    std::error::Error + From<GraphError> + From<OptValidationError> + From<SparseSolverError>
{
    /// Whether the error is a numeric factorization failure that LM may retry
    /// with stronger damping on the same linearization.
    fn is_factorization_failed(&self) -> bool;
}

impl BatchSolverError for SparseSolverError {
    fn is_factorization_failed(&self) -> bool {
        matches!(self, Self::Graph(err) if err.is_factorization_failed())
    }
}

/// Assembler operations required by the shared batch-solver drivers.
pub(crate) trait SparseAssemblerOps {
    type Error: BatchSolverError;

    fn linearize(&mut self, graph: &mut Graph) -> Result<f64, Self::Error>;
    fn solve(
        &mut self,
        graph: &Graph,
        damping: Option<f64>,
    ) -> Result<nalgebra::DVector<f64>, Self::Error>;
    fn chi2(&self) -> f64;
    fn residual_norm(&self) -> f64;
    fn gradient(&self) -> &nalgebra::DVector<f64>;
    fn hessian_mul(&self, x: &nalgebra::DVector<f64>) -> nalgebra::DVector<f64>;
}

/// Assembler construction hook for the shared batch-solver shell.
pub(crate) trait BatchAssembler: SparseAssemblerOps + Sized {
    type Config: Copy;

    fn build(graph: &Graph, config: Self::Config) -> Result<Self, Self::Error>;
}

/// Shared state for lazily constructed batch sparse solvers.
pub(crate) struct BatchSolverShell<'a, A: BatchAssembler> {
    base: &'a mut Graph,
    config: A::Config,
    pub(crate) assembler: Option<A>,
}

impl<'a, A: BatchAssembler> BatchSolverShell<'a, A> {
    pub(crate) const fn new(base: &'a mut Graph, config: A::Config) -> Self {
        Self {
            base,
            config,
            assembler: None,
        }
    }

    #[must_use]
    pub(crate) const fn graph(&self) -> &Graph {
        self.base
    }

    fn assembler_and_base(&mut self) -> Result<(&mut Graph, &mut A), A::Error> {
        if self.assembler.is_none() {
            let assembler = A::build(self.base, self.config)?;
            self.assembler = Some(assembler);
        }
        let Self {
            base, assembler, ..
        } = self;
        let Some(assembler) = assembler.as_mut() else {
            return Err(
                SparseSolverError::invariant("batch sparse assembler was not initialized").into(),
            );
        };
        Ok((&mut **base, assembler))
    }
}

impl<A: BatchAssembler> SolverTraits<GN> for BatchSolverShell<'_, A> {
    type Error = A::Error;

    fn solve(&mut self, opts: GNOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let generation = self.base.generation();
        let (base, assembler) = self.assembler_and_base()?;
        solve_gn(base, assembler, generation, opts)
    }
}

impl<A: BatchAssembler> SolverTraits<LM> for BatchSolverShell<'_, A> {
    type Error = A::Error;

    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let generation = self.base.generation();
        let (base, assembler) = self.assembler_and_base()?;
        solve_lm(base, assembler, generation, opts)
    }
}

impl<A: BatchAssembler> SolverTraits<Dogleg> for BatchSolverShell<'_, A> {
    type Error = A::Error;

    fn solve(&mut self, opts: DoglegOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let generation = self.base.generation();
        let (base, assembler) = self.assembler_and_base()?;
        solve_dogleg(base, assembler, generation, &opts)
    }
}

macro_rules! impl_batch_solver_traits {
    ($solver:ty, $err:ty) => {
        impl $crate::solvers::solver_traits::SolverTraits<$crate::solvers::solver_traits::GN>
            for $solver
        {
            type Error = $err;

            fn solve(
                &mut self,
                opts: $crate::solvers::solver_traits::GNOpts,
            ) -> Result<$crate::solvers::solver_traits::SolveResult, Self::Error> {
                $crate::solvers::solver_traits::SolverTraits::<$crate::solvers::solver_traits::GN>::solve(
                    &mut self.core,
                    opts,
                )
            }
        }

        impl $crate::solvers::solver_traits::SolverTraits<$crate::solvers::solver_traits::LM>
            for $solver
        {
            type Error = $err;

            fn solve(
                &mut self,
                opts: $crate::solvers::solver_traits::LMOpts,
            ) -> Result<$crate::solvers::solver_traits::SolveResult, Self::Error> {
                $crate::solvers::solver_traits::SolverTraits::<$crate::solvers::solver_traits::LM>::solve(
                    &mut self.core,
                    opts,
                )
            }
        }

        impl $crate::solvers::solver_traits::SolverTraits<$crate::solvers::solver_traits::Dogleg>
            for $solver
        {
            type Error = $err;

            fn solve(
                &mut self,
                opts: $crate::solvers::solver_traits::DoglegOpts,
            ) -> Result<$crate::solvers::solver_traits::SolveResult, Self::Error> {
                $crate::solvers::solver_traits::SolverTraits::<$crate::solvers::solver_traits::Dogleg>::solve(
                    &mut self.core,
                    opts,
                )
            }
        }
    };
}
pub(crate) use impl_batch_solver_traits;

pub(crate) fn solve_gn<A>(
    base: &mut Graph,
    assembler: &mut A,
    generation: u64,
    opts: GNOpts,
) -> Result<SolveResult, A::Error>
where
    A: SparseAssemblerOps,
{
    let gn = opts;
    let lm = LMOpts {
        max_iter: gn.max_iter,
        chi2_tol: gn.chi2_tol,
        grad_tol: gn.grad_tol,
        ..LMOpts::default()
    };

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
            return Err(GraphError::NonFinite {
                message: format!("non-finite chi2 during solve step: {new_chi2}"),
            }
            .into());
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
        return Err(GraphError::Invariant {
            message: "graph topology changed during solve".to_string(),
        }
        .into());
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

#[allow(clippy::too_many_lines)]
pub(crate) fn solve_lm<A>(
    base: &mut Graph,
    assembler: &mut A,
    generation: u64,
    opts: LMOpts,
) -> Result<SolveResult, A::Error>
where
    A: SparseAssemblerOps,
{
    let lm = opts;
    let mut lambda = lm.lambda_init.max(lm.lambda_min);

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
            Err(err) if err.is_factorization_failed() => {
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
            return Err(GraphError::NonFinite {
                message: format!("non-finite chi2 during solve step: {new_chi2}"),
            }
            .into());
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
        return Err(GraphError::Invariant {
            message: "graph topology changed during solve".to_string(),
        }
        .into());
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

#[allow(clippy::too_many_lines)]
pub(crate) fn solve_dogleg<A>(
    base: &mut Graph,
    assembler: &mut A,
    generation: u64,
    opts: &DoglegOpts,
) -> Result<SolveResult, A::Error>
where
    A: SparseAssemblerOps,
{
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

        let b = assembler.gradient().clone(); // b = -g_f
        let g = -&b; // g_f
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
            // Negative/invalid curvature: follow steepest descent to trust boundary.
            let n = gg.sqrt();
            &g * (-(radius / n))
        };

        let delta_gn = assembler.solve(base, None)?;
        let gn_norm = delta_gn.norm();
        let sd_norm = delta_sd.norm();

        let (delta, pred_f) = if gn_norm <= radius {
            // Full Gauss-Newton step.
            let pred = 0.5 * b.dot(&delta_gn); // = -0.5*g_f^T*delta_gn
            (delta_gn, pred)
        } else if sd_norm >= radius {
            // Truncate Cauchy/steepest-descent step to trust radius.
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
            // Dogleg interpolation: delta = sd + beta*(gn-sd), ||delta|| = radius.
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
                // H*delta = -alpha*H*g + beta*(-g + alpha*H*g)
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
            return Err(GraphError::NonFinite {
                message: format!("non-finite chi2 during solve step: {new_chi2}"),
            }
            .into());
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
        return Err(GraphError::Invariant {
            message: "graph topology changed during solve".to_string(),
        }
        .into());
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
