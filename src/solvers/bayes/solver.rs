//! Levenberg-Marquardt driver over a [`BayesTree`].
//!
//! The tree itself — clique layout, elimination, re-linearization and
//! back-substitution — lives in [`super::tree`].

use std::collections::HashSet;

use crate::edges::edge::EdgeTrait;
use crate::solvers::bayes::tree::BayesTree;
use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use crate::vertices::vertex::{VertexId, VertexTrait};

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
    /// Returns [`GraphError`](crate::solvers::graph::GraphError) if the graph is structurally invalid.
    pub fn new(base: &'a mut Graph) -> Result<Self, crate::solvers::graph::GraphError> {
        Self::with_config(base, BayesSolverConfig::default())
    }

    /// Builds a solver with explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`](crate::solvers::graph::GraphError) if the graph is structurally invalid or config is invalid.
    pub fn with_config(
        base: &'a mut Graph,
        config: BayesSolverConfig,
    ) -> Result<Self, crate::solvers::graph::GraphError> {
        base.validate()?;
        config.default_update_opts.validate()?;
        let mut tree = BayesTree::default();
        tree.try_set_relinearize_threshold(config.relinearize_threshold)?;
        let graph_generation = base.generation();
        let relinearize_threshold = tree.relinearize_threshold();
        Ok(Self {
            base,
            tree,
            graph_generation,
            config: BayesSolverConfig {
                relinearize_threshold,
                default_update_opts: config.default_update_opts,
            },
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
    /// Returns [`GraphError`](crate::solvers::graph::GraphError) on graph/linearization/factorization failures.
    pub fn solve_gn(
        &mut self,
        opts: GNOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        <Self as SolverTraits<GN>>::solve(self, opts)
    }

    /// Solves with Levenberg-Marquardt (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`](crate::solvers::graph::GraphError) on graph/linearization/factorization failures.
    pub fn solve_lm(
        &mut self,
        opts: LMOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        <Self as SolverTraits<LM>>::solve(self, opts)
    }

    /// Solves with Powell dogleg (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`](crate::solvers::graph::GraphError) on graph/linearization/factorization failures.
    pub fn solve_dogleg(
        &mut self,
        opts: crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        <Self as SolverTraits<crate::solvers::solver_traits::Dogleg>>::solve(self, opts)
    }

    pub fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.tree.set_relinearize_threshold(threshold);
        self.config.relinearize_threshold = self.tree.relinearize_threshold();
    }

    /// Strictly validates and sets the relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Invariant`](crate::solvers::graph::GraphError::Invariant) for invalid threshold values.
    pub fn try_set_relinearize_threshold(
        &mut self,
        threshold: f64,
    ) -> Result<(), crate::solvers::graph::GraphError> {
        self.tree.try_set_relinearize_threshold(threshold)?;
        self.config.relinearize_threshold = self.tree.relinearize_threshold();
        Ok(())
    }

    fn ensure_graph_generation(&self) -> Result<(), crate::solvers::graph::GraphError> {
        if self.graph_generation != self.base.generation() {
            return Err(crate::solvers::graph::GraphError::Invariant {
                message:
                    "graph changed outside BayesSolver; rebuild the solver or apply mutations through update_with_opts"
                        .to_string(),
            });
        }
        Ok(())
    }

    /// Batch Gauss-Newton / Levenberg-Marquardt over a scratch copy of the
    /// graph: every factor is re-eliminated from scratch on each iteration.
    fn run_lm(
        &mut self,
        opts: &LMOpts,
        gn: bool,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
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
                    Err(e @ crate::solvers::graph::GraphError::FactorizationFailed { .. }) => {
                        if gn {
                            self.tree.swap_elim_scratch(&mut work);
                            return Err(e);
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
                        return Err(other);
                    }
                }
            }

            let saved = self.base.snapshot();
            let maxd = work.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            if !chi2.is_finite() {
                self.base.restore(saved);
                work.discard_pending_linpoint();
                self.tree.swap_elim_scratch(&mut work);
                return Err(crate::solvers::graph::GraphError::Invariant {
                    message: format!("non-finite chi2 during solve step: {chi2}"),
                });
            }
            match crate::solvers::lm_policy::decide_lm_step(
                prev_chi2,
                chi2,
                Some(maxd),
                lambda,
                &opts,
                gn,
                None,
            ) {
                crate::solvers::lm_policy::StepDecision::Accept {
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
                crate::solvers::lm_policy::StepDecision::Reject {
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

    fn result(
        &self,
        chi: f64,
        stop_reason: StopReason,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        Ok(SolveResult {
            chi,
            err: self.base.residual()?.norm(),
            stop_reason,
        })
    }
}

impl SolverTraits<GN> for BayesSolver<'_> {
    type Error = crate::solvers::graph::GraphError;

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
    type Error = crate::solvers::graph::GraphError;

    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        self.run_lm(&opts, false)
    }
}

impl SolverTraits<crate::solvers::solver_traits::Dogleg> for BayesSolver<'_> {
    type Error = crate::solvers::graph::GraphError;

    fn solve(
        &mut self,
        opts: crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, Self::Error> {
        self.run_dogleg(&opts)
    }
}

impl BayesSolver<'_> {
    fn run_dogleg(
        &mut self,
        opts: &crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        self.ensure_graph_generation()?;
        opts.validate()?;
        let opts = opts.clone();
        // Use the shared sparse Dogleg implementation to avoid dense O(n^2)/O(n^3)
        // assembly and to keep stop-reason semantics unified.
        let mut solver =
            crate::solvers::sparse::solver::SparseSolver::new(self.base).map_err(|e| match e {
                crate::solvers::sparse::solver::SparseSolverError::Graph(ge) => ge,
                other => crate::solvers::graph::GraphError::Invariant {
                    message: other.to_string(),
                },
            })?;
        let res = <crate::solvers::sparse::solver::SparseSolver<'_> as crate::solvers::solver_traits::SolverTraits<
            crate::solvers::solver_traits::Dogleg,
        >>::solve(&mut solver, opts)
        .map_err(|e| match e {
            crate::solvers::sparse::solver::SparseSolverError::Graph(ge) => ge,
            other => crate::solvers::graph::GraphError::Invariant {
                message: other.to_string(),
            },
        })?;
        // Dogleg mutates graph state directly; reset Bayes tree so future
        // incremental operations rebuild from current graph/linpoint state.
        self.tree = BayesTree::default();
        self.graph_generation = self.base.generation();
        Ok(res)
    }

    /// Incrementally adds new vertices/factors and runs one LM-style update.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] on invalid graph state, invalid options, or failed factorization.
    pub fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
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
    /// Returns [`GraphError`] on invalid graph state, invalid options, or failed factorization.
    #[allow(clippy::needless_pass_by_value)] // Public API keeps owned options for caller ergonomics.
    pub fn update_with_opts_and_ids(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
        opts: LMOpts,
    ) -> Result<(SolveResult, Vec<usize>), crate::solvers::graph::GraphError> {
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
            if self.tree.relinearize(self.base, &new_factor_vars, lambda)? == 0 {
                self.graph_generation = self.base.generation();
                stop = StopReason::ChiThresh;
                break;
            }
            self.graph_generation = self.base.generation();
            let saved = self.base.snapshot();
            let maxd = self.tree.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            match crate::solvers::lm_policy::decide_lm_step(
                prev_chi2,
                chi2,
                Some(maxd),
                lambda,
                &opts,
                false,
                None,
            ) {
                crate::solvers::lm_policy::StepDecision::Accept {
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
                crate::solvers::lm_policy::StepDecision::Reject {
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
    /// Returns [`GraphError`] on invalid graph state, invalid options, or failed factorization.
    #[allow(clippy::needless_pass_by_value)] // Public API keeps owned options for caller ergonomics.
    pub fn update_with_opts(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
        opts: LMOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        let (res, _ids) = self.update_with_opts_and_ids(new_vertices, new_factors, opts)?;
        Ok(res)
    }
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
