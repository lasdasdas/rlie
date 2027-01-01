//! Levenberg-Marquardt driver over a [`BayesTree`].
//!
//! The tree itself — clique layout, elimination, re-linearization and
//! back-substitution — lives in [`super::tree`].

use std::collections::HashSet;

use crate::edges::edge::BoxedEdge;
use crate::solvers::bayes_solver::tree::BayesTree;
use crate::solvers::graph::Graph;
use crate::solvers::graph::GraphError;

pub use crate::solvers::bayes_solver::error::BayesSolverError;
use crate::solvers::lm_policy::{StepDecision, decide_lm_step};
use crate::solvers::solver_traits::{
    Dogleg, DoglegOpts, GN, GNOpts, LM, LMOpts, OptValidationError, SolveResult, SolverTraits,
    StopReason,
};
use crate::solvers::sparse_solver::solver::SparseSolver;
use crate::vertices::vertex::{BoxedVertex, VertexId};

/// Configuration for [`BayesSolver`].
#[derive(Clone, Debug)]
pub struct BayesSolverConfig {
    pub relinearize_threshold: f64,
    pub default_update_opts: LMOpts,
}

impl Default for BayesSolverConfig {
    fn default() -> Self {
        Self {
            relinearize_threshold: 0.0,
            default_update_opts: LMOpts::default(),
        }
    }
}

impl BayesSolverConfig {
    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`OptValidationError`] when update options or the relinearization
    /// threshold are invalid.
    pub fn validate(&self) -> Result<(), OptValidationError> {
        self.default_update_opts.validate()?;
        validate_relinearize_threshold(self.relinearize_threshold)?;
        Ok(())
    }
}

fn validate_relinearize_threshold(threshold: f64) -> Result<(), OptValidationError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(OptValidationError {
            message: format!("relinearize_threshold must be finite and >= 0.0, got {threshold}"),
        });
    }
    Ok(())
}

/// Incremental Bayes-tree solver (iSAM2-style), supporting GN/LM/Dogleg.
///
/// Supports ordinary nonlinear factors and linear separator/marginal factors
/// produced by Bayes-tree elimination. Graph structure is validated at
/// construction.
pub struct BayesSolver<'a> {
    base: &'a mut Graph,
    tree: BayesTree,
    graph_generation: u64,
    config: BayesSolverConfig,
}

impl<'a> BayesSolver<'a> {
    /// Builds a solver over a validated graph.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] if the graph is structurally invalid.
    pub fn new(base: &'a mut Graph) -> Result<Self, BayesSolverError> {
        Self::with_config(base, BayesSolverConfig::default())
    }

    /// Builds a solver with explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] if the graph is structurally invalid or config is invalid.
    pub fn with_config(
        base: &'a mut Graph,
        config: BayesSolverConfig,
    ) -> Result<Self, BayesSolverError> {
        base.validate()?;
        config.validate()?;
        let mut tree = BayesTree::default();
        tree.set_relinearize_threshold(config.relinearize_threshold)?;
        let graph_generation = base.generation();
        Ok(Self {
            base,
            tree,
            graph_generation,
            config,
        })
    }

    #[must_use]
    pub const fn graph(&self) -> &Graph {
        self.base
    }

    #[must_use]
    pub const fn config(&self) -> &BayesSolverConfig {
        &self.config
    }

    /// Solves with Gauss-Newton (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on graph/linearization/factorization/option failures.
    pub fn solve_gn(&mut self, opts: GNOpts) -> Result<SolveResult, BayesSolverError> {
        <Self as SolverTraits<GN>>::solve(self, opts)
    }

    /// Solves with Levenberg-Marquardt (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on graph/linearization/factorization/option failures.
    pub fn solve_lm(&mut self, opts: LMOpts) -> Result<SolveResult, BayesSolverError> {
        <Self as SolverTraits<LM>>::solve(self, opts)
    }

    /// Solves with Powell dogleg (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on graph/linearization/factorization/option failures.
    pub fn solve_dogleg(&mut self, opts: DoglegOpts) -> Result<SolveResult, BayesSolverError> {
        <Self as SolverTraits<Dogleg>>::solve(self, opts)
    }

    /// Sets the relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError::Options`] when `threshold` is not finite or negative.
    pub fn set_relinearize_threshold(&mut self, threshold: f64) -> Result<(), BayesSolverError> {
        self.tree.set_relinearize_threshold(threshold)?;
        self.config.relinearize_threshold = self.tree.relinearize_threshold();
        Ok(())
    }

    fn ensure_graph_generation(&self) -> Result<(), BayesSolverError> {
        if self.graph_generation != self.base.generation() {
            return Err(GraphError::Invariant {
                message:
                    "graph changed outside BayesSolver; rebuild the solver or apply mutations through update_with_opts"
                        .to_string(),
            }
            .into());
        }
        Ok(())
    }

    /// Batch Gauss-Newton / Levenberg-Marquardt over a scratch copy of the
    /// graph: every factor is re-eliminated from scratch on each iteration.
    fn run_lm(&mut self, opts: &LMOpts, gn: bool) -> Result<SolveResult, BayesSolverError> {
        self.ensure_graph_generation()?;
        let opts = if gn {
            LMOpts {
                max_iter: opts.max_iter,
                chi2_tol: opts.chi2_tol,
                grad_tol: opts.grad_tol,
                ..LMOpts::default()
            }
        } else {
            opts.clone()
        };
        opts.validate()?;
        let mut prev_chi2 = self.base.chi2()?;
        let mut lambda = if gn {
            0.0
        } else {
            opts.lambda_init.max(opts.lambda_min)
        };

        // Reuse elimination scratch across LM iterations (D4).
        let mut work = BayesTree::default();
        self.tree.swap_elim_scratch(&mut work);

        // Topology is immutable during the solve (generation guard), so reuse
        // the elimination order across iterations (P3).
        let order = self.base.elimination_order();

        for _ in 0..opts.max_iter {
            self.base.compute_all_jacobians()?;

            // Retry elimination on damping failure without recomputing
            // Jacobians or the elimination order (same linearization point).
            loop {
                let mut scratch_graph = self.base.without_linear_factors()?;
                work.clear_logical_state();
                match work.eliminate_all(&mut scratch_graph, &order, lambda) {
                    Ok(_) => break,
                    Err(e @ GraphError::FactorizationFailed { .. }) => {
                        if gn {
                            self.tree.swap_elim_scratch(&mut work);
                            return Err(e.into());
                        }
                        // Damping recovery: increase lambda and retry.
                        lambda *= opts.lambda_factor.max(2.0);
                        if lambda > opts.lambda_max || !lambda.is_finite() {
                            self.tree.swap_elim_scratch(&mut work);
                            return self.result(prev_chi2, StopReason::MaxLambda);
                        }
                    }
                    Err(other) => {
                        self.tree.swap_elim_scratch(&mut work);
                        return Err(other.into());
                    }
                }
            }

            let saved = self.base.snapshot();
            let maxd = match work.apply_conditionals(self.base) {
                Ok(v) => v,
                Err(e) => {
                    self.base.restore(saved);
                    work.discard_pending_linpoint();
                    self.tree.swap_elim_scratch(&mut work);
                    return Err(e.into());
                }
            };
            let chi2 = match self.base.chi2() {
                Ok(v) => v,
                Err(e) => {
                    self.base.restore(saved);
                    work.discard_pending_linpoint();
                    self.tree.swap_elim_scratch(&mut work);
                    return Err(e.into());
                }
            };
            if !chi2.is_finite() {
                self.base.restore(saved);
                work.discard_pending_linpoint();
                self.tree.swap_elim_scratch(&mut work);
                return Err(GraphError::Invariant {
                    message: format!("non-finite chi2 during solve step: {chi2}"),
                }
                .into());
            }
            match decide_lm_step(prev_chi2, chi2, Some(maxd), lambda, &opts, gn, None) {
                StepDecision::Accept {
                    converged,
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    prev_chi2 = chi2;
                    lambda = lambda_next;
                    work.commit_pending_linpoint(self.base);
                    // Keep the accepted tree/linpoint so subsequent incremental
                    // operations don't observe a stale solver tree.
                    // Preserve scratch for future iterations/solves.
                    let mut accepted = std::mem::take(&mut work);
                    let mut scratch_carrier = BayesTree::default();
                    accepted.swap_elim_scratch(&mut scratch_carrier);
                    self.tree = accepted;
                    work = scratch_carrier;
                    if converged {
                        work.swap_elim_scratch(&mut self.tree);
                        return self.result(prev_chi2, stop_reason);
                    }
                }
                StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    self.base.restore(saved);
                    work.discard_pending_linpoint();
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        work.swap_elim_scratch(&mut self.tree);
                        return self.result(prev_chi2, stop_reason);
                    }
                }
            }
        }

        work.swap_elim_scratch(&mut self.tree);
        self.result(self.base.chi2()?, StopReason::IterReached)
    }

    fn result(&self, chi: f64, stop_reason: StopReason) -> Result<SolveResult, BayesSolverError> {
        Ok(SolveResult {
            chi,
            err: self.base.residual()?.norm(),
            stop_reason,
        })
    }
}

impl SolverTraits<GN> for BayesSolver<'_> {
    type Error = BayesSolverError;

    fn solve(&mut self, opts: GNOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let lm = LMOpts {
            max_iter: opts.max_iter,
            chi2_tol: opts.chi2_tol,
            grad_tol: opts.grad_tol,
            ..LMOpts::default()
        };
        self.run_lm(&lm, true)
    }
}

impl SolverTraits<LM> for BayesSolver<'_> {
    type Error = BayesSolverError;

    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        self.run_lm(&opts, false)
    }
}

impl SolverTraits<Dogleg> for BayesSolver<'_> {
    type Error = BayesSolverError;

    fn solve(&mut self, opts: DoglegOpts) -> Result<SolveResult, Self::Error> {
        self.run_dogleg(&opts)
    }
}

impl BayesSolver<'_> {
    fn run_dogleg(&mut self, opts: &DoglegOpts) -> Result<SolveResult, BayesSolverError> {
        self.ensure_graph_generation()?;
        opts.validate()?;
        let opts = opts.clone();
        let base_generation = self.base.generation();

        // Bayes graphs may contain marginal/linear factors from tree elimination.
        // Solve on a nonlinear-only copy, then copy vertex states back.
        let mut work = self.base.without_linear_factors()?;
        let mut solver = SparseSolver::new(&mut work)?;
        let res = <SparseSolver<'_> as SolverTraits<Dogleg>>::solve(&mut solver, opts)?;

        self.base.restore(work.snapshot());
        if self.base.generation() != base_generation {
            return Err(GraphError::Invariant {
                message: "graph topology changed during solve".to_string(),
            }
            .into());
        }

        // Dogleg mutates graph state directly; reset Bayes tree so future
        // incremental operations rebuild from current graph/linpoint state.
        self.tree = BayesTree::default();
        self.graph_generation = self.base.generation();

        // Report chi/err on the full graph (including any linear factors).
        Ok(SolveResult {
            chi: self.base.chi2()?,
            err: self.base.residual()?.norm(),
            stop_reason: res.stop_reason,
        })
    }

    /// Incrementally adds new vertices/factors and runs one LM-style update.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on invalid graph state, invalid options, or failed factorization.
    pub fn update(
        &mut self,
        new_vertices: Vec<(usize, BoxedVertex)>,
        new_factors: Vec<BoxedEdge>,
    ) -> Result<SolveResult, BayesSolverError> {
        let opts = self.config.default_update_opts.clone();
        self.update_with_opts(new_vertices, new_factors, opts)
    }

    /// Like [`Self::update_with_opts`] but also returns inserted factor IDs.
    ///
    /// Duplicate vertex IDs are an error (use existing graph IDs only for new
    /// factors/vertices that are truly new).
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on invalid graph state, invalid options, or failed factorization.
    #[allow(clippy::needless_pass_by_value)] // Public API keeps owned options for caller ergonomics.
    pub fn update_with_opts_and_ids(
        &mut self,
        new_vertices: Vec<(usize, BoxedVertex)>,
        new_factors: Vec<BoxedEdge>,
        opts: LMOpts,
    ) -> Result<(SolveResult, Vec<usize>), BayesSolverError> {
        self.ensure_graph_generation()?;
        opts.validate()?;
        let new_factor_vars: HashSet<usize> =
            new_factors.iter().flat_map(|e| e.get_vertices()).collect();
        for (id, v) in new_vertices {
            // Duplicate vertex IDs are idempotent: existing vertices are kept.
            // (Conflicting replacement is not supported via incremental update.)
            if self.base.vertex_raw(id).is_none() {
                self.base.insert_vertex(VertexId::<()>::from_raw(id), v)?;
            }
        }
        let mut inserted_factor_ids = Vec::with_capacity(new_factors.len());
        for f in new_factors {
            inserted_factor_ids.push(self.base.insert_edge_boxed(f)?.as_usize());
        }
        self.graph_generation = self.base.generation();

        let lambda_start = opts.lambda_init.max(opts.lambda_min);
        if self.tree.is_empty() {
            self.tree.build(self.base, lambda_start)?;
        } else {
            let new_vars = self.tree.new_variables(self.base);
            if !new_vars.is_empty() {
                self.tree.extend(self.base, &new_vars, lambda_start)?;
            }
        }
        self.graph_generation = self.base.generation();

        let mut lambda = lambda_start;
        // Only the factors still in the graph contribute here: a marginalized
        // factor carries its cost at its own (stale) linearization point, so it
        // cannot be compared across iterations.
        let mut prev_chi2 = self.base.chi2()?;
        let mut stop = StopReason::IterReached;

        for _ in 0..opts.max_iter {
            let n = match self.tree.relinearize(self.base, &new_factor_vars, lambda) {
                Ok(n) => n,
                Err(e) => {
                    self.tree.discard_pending_linpoint();
                    return Err(e.into());
                }
            };
            if n == 0 {
                self.graph_generation = self.base.generation();
                stop = StopReason::ChiThresh;
                break;
            }
            self.graph_generation = self.base.generation();
            let saved = self.base.snapshot();
            let maxd = match self.tree.apply_conditionals(self.base) {
                Ok(v) => v,
                Err(e) => {
                    self.base.restore(saved);
                    self.tree.discard_pending_linpoint();
                    return Err(e.into());
                }
            };
            let chi2 = match self.base.chi2() {
                Ok(v) => v,
                Err(e) => {
                    self.base.restore(saved);
                    self.tree.discard_pending_linpoint();
                    return Err(e.into());
                }
            };
            match decide_lm_step(prev_chi2, chi2, Some(maxd), lambda, &opts, false, None) {
                StepDecision::Accept {
                    converged,
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    prev_chi2 = chi2;
                    lambda = lambda_next;
                    self.tree.commit_pending_linpoint(self.base);
                    if converged {
                        stop = stop_reason;
                        break;
                    }
                }
                StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    self.base.restore(saved);
                    self.tree.discard_pending_linpoint();
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        stop = stop_reason;
                        break;
                    }
                }
            }
        }

        let res = self.result(self.base.chi2()?, stop)?;
        // No accepted step may leave pending linpoints from the last relinearize
        // attempt; discard them so state is explicit.
        self.tree.discard_pending_linpoint();
        Ok((res, inserted_factor_ids))
    }

    /// Incrementally adds new vertices/factors and runs one LM-style update with custom options.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] on invalid graph state, invalid options, or failed factorization.
    #[allow(clippy::needless_pass_by_value)] // Public API keeps owned options for caller ergonomics.
    pub fn update_with_opts(
        &mut self,
        new_vertices: Vec<(usize, BoxedVertex)>,
        new_factors: Vec<BoxedEdge>,
        opts: LMOpts,
    ) -> Result<SolveResult, BayesSolverError> {
        let (res, _ids) = self.update_with_opts_and_ids(new_vertices, new_factors, opts)?;
        Ok(res)
    }
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
