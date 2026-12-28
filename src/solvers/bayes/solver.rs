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
use crate::vertices::vertex::VertexTrait;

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
    /// Returns [`GraphError`] if the graph is structurally invalid.
    pub fn new(base: &'a mut Graph) -> Result<Self, crate::solvers::graph::GraphError> {
        Self::with_config(base, BayesSolverConfig::default())
    }

    /// Builds a solver with explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the graph is structurally invalid or config is invalid.
    pub fn with_config(
        base: &'a mut Graph,
        config: BayesSolverConfig,
    ) -> Result<Self, crate::solvers::graph::GraphError> {
        base.validate()?;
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
                default_update_opts: config.default_update_opts.sanitized(),
            },
        })
    }

    #[must_use]
    pub fn graph(&self) -> &Graph {
        self.base
    }

    #[must_use]
    pub const fn config(&self) -> &BayesSolverConfig {
        &self.config
    }

    pub fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.tree.set_relinearize_threshold(threshold);
        self.config.relinearize_threshold = self.tree.relinearize_threshold();
    }

    /// Strictly validates and sets the relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError::Invariant`] for invalid threshold values.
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
    fn solve_lm(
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
        let opts = opts.sanitized();
        let mut prev_chi2 = self.base.chi2()?;
        let mut lambda = if gn {
            0.0
        } else {
            opts.lambda_init.max(opts.lambda_min)
        };

        for _ in 0..opts.max_iter {
            self.base.compute_all_jacobians()?;
            let mut scratch = self.base.without_linear_factors()?;
            let order = scratch.elimination_order();
            let mut tree = BayesTree::default();
            let _ = tree.eliminate_all(&mut scratch, &order, lambda)?;

            let saved = self.base.snapshot();
            let maxd = tree.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            match crate::solvers::lm_policy::decide_lm_step(
                prev_chi2,
                chi2,
                Some(maxd),
                lambda,
                &opts,
                gn,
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
                        return self.result(prev_chi2, stop_reason);
                    }
                }
                crate::solvers::lm_policy::StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    self.base.restore(&saved);
                    self.tree.discard_pending_linpoint();
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        return self.result(prev_chi2, stop_reason);
                    }
                }
            }
        }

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
        let opts = opts.sanitized();
        let lm = LMOpts {
            max_iter: opts.max_iter,
            chi2_tol: opts.chi2_tol,
            grad_tol: opts.grad_tol,
            ..LMOpts::default()
        };
        self.solve_lm(&lm, true)
    }
}

impl SolverTraits<LM> for BayesSolver<'_> {
    type Error = crate::solvers::graph::GraphError;

    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        let opts = opts.sanitized();
        self.solve_lm(&opts, false)
    }
}

impl BayesSolver<'_> {
    pub fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        let opts = self.config.default_update_opts.clone();
        self.update_with_opts(new_vertices, new_factors, opts)
    }

    pub fn update_with_opts(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
        opts: LMOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        self.ensure_graph_generation()?;
        let opts = opts.sanitized();
        let new_factor_vars: HashSet<usize> =
            new_factors.iter().flat_map(|e| e.get_vertices()).collect();
        for (id, v) in new_vertices {
            if self.base.vertex(id).is_none() {
                self.base.insert_vertex(id, v)?;
            }
        }
        for f in new_factors {
            self.base.insert_edge_boxed(f)?;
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
                    self.base.restore(&saved);
                    self.tree.discard_pending_linpoint();
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        stop = stop_reason;
                        break;
                    }
                }
            }
        }

        self.result(self.base.chi2()?, stop)
    }
}

#[cfg(test)]
#[path = "solver_tests.rs"]
mod tests;
