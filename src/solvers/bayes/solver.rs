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
            if let Err(e) = tree.eliminate_all(&mut scratch, &order, lambda) {
                match e {
                    crate::solvers::graph::GraphError::FactorizationFailed { .. } if !gn => {
                        // Damping recovery: increase lambda and retry instead of aborting.
                        lambda *= opts.lambda_factor.max(2.0);
                        if lambda > opts.lambda_max {
                            return self.result(prev_chi2, StopReason::MaxLambda);
                        }
                        continue;
                    }
                    other => return Err(other),
                }
            }

            let saved = self.base.snapshot();
            let maxd = tree.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            if !chi2.is_finite() {
                self.base.restore(&saved);
                tree.discard_pending_linpoint();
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
            ) {
                crate::solvers::lm_policy::StepDecision::Accept {
                    converged,
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    prev_chi2 = chi2;
                    lambda = lambda_next;
                    tree.commit_pending_linpoint(self.base);
                    // Keep the accepted tree/linpoint so subsequent incremental
                    // operations don't observe a stale solver tree.
                    self.tree = tree;
                    if converged {
                        return self.result(prev_chi2, stop_reason);
                    }
                }
                crate::solvers::lm_policy::StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    self.base.restore(&saved);
                    tree.discard_pending_linpoint();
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

impl SolverTraits<crate::solvers::solver_traits::Dogleg> for BayesSolver<'_> {
    type Error = crate::solvers::graph::GraphError;

    fn solve(
        &mut self,
        opts: crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, Self::Error> {
        self.solve_dogleg(&opts)
    }
}

impl BayesSolver<'_> {
    fn solve_dogleg(
        &mut self,
        opts: &crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, crate::solvers::graph::GraphError> {
        use crate::solvers::graph::GraphError;
        self.ensure_graph_generation()?;
        let opts = opts.clone().sanitized();
        let mut prev_chi2 = self.base.chi2()?;
        let mut radius = opts.radius_init;

        for _ in 0..opts.max_iter {
            self.base.compute_all_jacobians()?;
            let layout = self.base.vertex_layout()?;
            let n = layout.total_dof;
            let mut g = nalgebra::DVector::<f64>::zeros(n); // g_f
            let mut h = nalgebra::DMatrix::<f64>::zeros(n, n);

            for fid in self.base.factor_ids() {
                let Some(factor) = self.base.factor(fid) else {
                    continue;
                };
                let vids = factor.get_vertices();
                let vvec = self.base.query_vertices(&vids)?;
                let residual = factor
                    .try_get_residual(vvec.as_slice())
                    .map_err(|source| GraphError::EdgeVertexTuple { edge: fid, source })?;
                let info = factor.get_info();

                let mut blocks: Vec<(usize, usize, nalgebra::DMatrix<f64>)> =
                    Vec::with_capacity(vids.len());
                for (slot, &vid) in vids.iter().enumerate() {
                    let j = factor
                        .try_get_jacobian(slot)
                        .map_err(|source| GraphError::EdgeEvaluation { edge: fid, source })?;
                    let off = *layout
                        .offsets
                        .get(&vid)
                        .ok_or(GraphError::UnknownVertex { id: vid })?;
                    blocks.push((vid, off, j.clone_owned()));
                }

                for (vid_i, off_i, ji) in &blocks {
                    let vi = self
                        .base
                        .vertex(*vid_i)
                        .ok_or(GraphError::UnknownVertex { id: *vid_i })?;
                    if !vi.is_optimizable() {
                        continue;
                    }
                    let jt_info = ji.transpose() * &info;
                    let gi = &jt_info * &residual;
                    let mut gv = g.view_mut((*off_i, 0), (gi.nrows(), 1));
                    gv += &gi;
                    for (vid_j, off_j, jj) in &blocks {
                        let vj = self
                            .base
                            .vertex(*vid_j)
                            .ok_or(GraphError::UnknownVertex { id: *vid_j })?;
                        if !vj.is_optimizable() {
                            continue;
                        }
                        if *off_j < *off_i {
                            continue;
                        }
                        let hij = &jt_info * jj;
                        let (ri, cj) = (hij.nrows(), hij.ncols());
                        for r in 0..ri {
                            for c in 0..cj {
                                h[(*off_i + r, *off_j + c)] += hij[(r, c)];
                                if *off_i != *off_j || r != c {
                                    h[(*off_j + c, *off_i + r)] += hij[(r, c)];
                                }
                            }
                        }
                    }
                }
            }

            // Pin fixed vertices.
            for (&id, &offset) in &layout.offsets {
                let v = self
                    .base
                    .vertex(id)
                    .ok_or(GraphError::UnknownVertex { id })?;
                if v.is_optimizable() {
                    continue;
                }
                let dim = layout.dims.get(&id).copied().unwrap_or(0);
                for k in 0..dim {
                    let idx = offset + k;
                    for cidx in 0..n {
                        h[(idx, cidx)] = 0.0;
                        h[(cidx, idx)] = 0.0;
                    }
                    h[(idx, idx)] = 1.0;
                    g[idx] = 0.0;
                }
            }

            let max_abs_gradient = g.iter().map(|v| v.abs()).fold(0.0, f64::max);
            if crate::solvers::lm_policy::gradient_converged(max_abs_gradient, opts.grad_tol) {
                return self.result(prev_chi2, StopReason::GradientThresh);
            }

            let gg = g.dot(&g);
            if !gg.is_finite() || gg <= 0.0 {
                return self.result(prev_chi2, StopReason::GradientThresh);
            }
            let h_g = &h * &g;
            let g_h_g = g.dot(&h_g);
            let have_curvature = g_h_g.is_finite() && g_h_g > 0.0;
            let alpha = if have_curvature { gg / g_h_g } else { 0.0 };
            let delta_sd = if have_curvature {
                &g * (-alpha)
            } else {
                let nrm = gg.sqrt();
                &g * (-(radius / nrm))
            };

            // GN step via dense solve (batch).
            let delta_gn = h
                .clone()
                .lu()
                .solve(&(-&g))
                .unwrap_or_else(|| delta_sd.clone());
            let gn_norm = delta_gn.norm();
            let sd_norm = delta_sd.norm();

            let (delta, pred_f) = if gn_norm <= radius {
                (delta_gn.clone(), 0.5 * (-&g).dot(&delta_gn))
            } else if sd_norm >= radius {
                let tau = if gg > 0.0 { radius / gg.sqrt() } else { 0.0 };
                let d = &delta_sd * (if sd_norm > 0.0 { radius / sd_norm } else { 0.0 });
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
                let cterm = delta_sd.dot(&delta_sd) - radius * radius;
                let disc = (bb * bb - 4.0 * a * cterm).max(0.0);
                let beta = if a > 0.0 {
                    ((-bb + disc.sqrt()) / (2.0 * a)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let dstep = &delta_sd + &dseg * beta;
                let pred = if have_curvature {
                    let h_delta = &h_g * (-alpha) + (&(&g * (-1.0)) + &h_g * alpha) * beta;
                    -g.dot(&dstep) - 0.5 * dstep.dot(&h_delta)
                } else {
                    -g.dot(&dstep)
                };
                (dstep, pred)
            };

            let step_norm = delta.norm();
            if step_norm < opts.step_tol {
                return self.result(prev_chi2, StopReason::ChiThresh);
            }
            let pred_chi2 = 2.0 * pred_f;
            if !pred_chi2.is_finite() || pred_chi2 <= 0.0 {
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return self.result(prev_chi2, StopReason::TrustRegionTooSmall);
                }
                continue;
            }

            let saved = self.base.snapshot();
            let mut delta_map: std::collections::HashMap<usize, nalgebra::DVector<f64>> =
                std::collections::HashMap::new();
            for (&vid, &off) in &layout.offsets {
                let dim = layout.dims.get(&vid).copied().unwrap_or(0);
                if dim == 0 {
                    continue;
                }
                delta_map.insert(vid, delta.rows(off, dim).into_owned());
            }
            self.base.apply_deltas(&delta_map);
            let new_chi2 = self.base.chi2()?;
            let actual = prev_chi2 - new_chi2;
            let rho = actual / pred_chi2;
            if rho >= opts.eta && actual.is_finite() && actual > 0.0 {
                let prev = prev_chi2;
                prev_chi2 = new_chi2;
                if gn_norm <= radius + 1e-12 || rho > 0.75 {
                    radius = (radius * opts.grow).min(opts.radius_max);
                }
                if crate::solvers::lm_policy::chi2_converged(prev, prev_chi2, opts.chi2_tol) {
                    return self.result(prev_chi2, StopReason::ChiThresh);
                }
            } else {
                self.base.restore(&saved);
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return self.result(prev_chi2, StopReason::TrustRegionTooSmall);
                }
            }
        }

        self.result(self.base.chi2()?, StopReason::IterReached)
    }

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
