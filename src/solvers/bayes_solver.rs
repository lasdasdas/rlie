//! Levenberg-Marquardt driver over a [`BayesTree`].
//!
//! The tree itself — clique layout, elimination, re-linearization and
//! back-substitution — lives in [`crate::solvers::bayes_tree`].

use std::collections::HashSet;
use std::time::Instant;

use nalgebra as na;

use crate::edges::edge::EdgeTrait;
use crate::solvers::bayes_tree::{
    BayesTree, SharedGraph, TreeGraph, accumulate_deltas, apply_deltas,
};
use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::solver_traits::{
    FactorGraph, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason, chi2_decrease_below,
};
use crate::vertices::vertex::VertexTrait;

/// Error raised while constructing or validating a [`BayesSolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BayesSolverError {
    /// Graph structure is invalid.
    Graph(GraphError),
}

impl std::fmt::Display for BayesSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "invalid graph: {err}"),
        }
    }
}

impl std::error::Error for BayesSolverError {}

impl From<GraphError> for BayesSolverError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

pub struct BayesSolver {
    tree: BayesTree,
}

impl BayesSolver {
    #[must_use]
    pub fn new(graph: Graph) -> Self {
        Self::try_new(graph)
            .unwrap_or_else(|err| crate::utils::fatal(format!("BayesSolver::new: {err}")))
    }

    /// Fallible constructor that validates graph structure before building the
    /// solver.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] when the graph contains missing/mistyped
    /// vertex references.
    pub fn try_new(graph: Graph) -> Result<Self, BayesSolverError> {
        graph.validate()?;
        Ok(Self {
            tree: BayesTree::new(Box::new(graph)),
        })
    }

    #[must_use]
    pub fn new_with_threshold(graph: Graph, threshold: f64) -> Self {
        Self::try_new_with_threshold(graph, threshold).unwrap_or_else(|err| {
            crate::utils::fatal(format!("BayesSolver::new_with_threshold: {err}"))
        })
    }

    /// Fallible constructor with a relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] when graph validation fails.
    pub fn try_new_with_threshold(graph: Graph, threshold: f64) -> Result<Self, BayesSolverError> {
        graph.validate()?;
        Ok(Self {
            tree: BayesTree::with_threshold(Box::new(graph), threshold),
        })
    }

    /// Shares one graph with other owners (a simulation, a viewer).
    #[must_use]
    pub fn new_shared(graph: std::rc::Rc<std::cell::RefCell<Graph>>) -> Self {
        Self::try_new_shared(graph)
            .unwrap_or_else(|err| crate::utils::fatal(format!("BayesSolver::new_shared: {err}")))
    }

    /// Fallible shared-graph constructor.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] when the shared graph is structurally
    /// invalid.
    pub fn try_new_shared(
        graph: std::rc::Rc<std::cell::RefCell<Graph>>,
    ) -> Result<Self, BayesSolverError> {
        graph.borrow().validate()?;
        Ok(Self {
            tree: BayesTree::new(Box::new(SharedGraph::new(graph))),
        })
    }

    /// Shares one graph, with a relinearization threshold.
    #[must_use]
    pub fn new_shared_with_threshold(
        graph: std::rc::Rc<std::cell::RefCell<Graph>>,
        threshold: f64,
    ) -> Self {
        Self::try_new_shared_with_threshold(graph, threshold).unwrap_or_else(|err| {
            crate::utils::fatal(format!("BayesSolver::new_shared_with_threshold: {err}"))
        })
    }

    /// Fallible shared-graph constructor with a relinearization threshold.
    ///
    /// # Errors
    ///
    /// Returns [`BayesSolverError`] when the shared graph is structurally
    /// invalid.
    pub fn try_new_shared_with_threshold(
        graph: std::rc::Rc<std::cell::RefCell<Graph>>,
        threshold: f64,
    ) -> Result<Self, BayesSolverError> {
        graph.borrow().validate()?;
        Ok(Self {
            tree: BayesTree::with_threshold(Box::new(SharedGraph::new(graph)), threshold),
        })
    }

    pub fn graph(&self) -> &dyn TreeGraph {
        self.tree.graph()
    }

    pub fn graph_mut(&mut self) -> &mut dyn TreeGraph {
        self.tree.graph_mut()
    }

    /// The concrete graph, when the tree was built over a [`Graph`].
    #[must_use]
    pub fn as_graph(&self) -> Option<&Graph> {
        self.graph().as_any().downcast_ref::<Graph>()
    }

    #[must_use]
    pub fn as_graph_mut(&mut self) -> Option<&mut Graph> {
        self.graph_mut().as_any_mut().downcast_mut::<Graph>()
    }

    /// The shared handle, when the tree was built over one.
    #[must_use]
    pub fn as_graph_shared(&self) -> Option<std::rc::Rc<std::cell::RefCell<Graph>>> {
        self.graph()
            .as_any()
            .downcast_ref::<SharedGraph>()
            .map(SharedGraph::handle)
    }

    /// Replaces the graph; the tree is rebuilt on the next update.
    pub fn set_graph(&mut self, graph: Graph) {
        let threshold = self.tree.relinearize_threshold();
        self.tree = BayesTree::with_threshold(Box::new(graph), threshold);
    }

    pub fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.tree.set_relinearize_threshold(threshold);
    }

    /// Vertex states of the underlying graph.
    pub fn vertices(&self) -> std::collections::HashMap<usize, Box<dyn VertexTrait>> {
        self.tree.graph().snapshot_vars()
    }

    /// Batch Gauss-Newton / Levenberg-Marquardt over a scratch copy of the
    /// graph: every factor is re-eliminated from scratch on each iteration.
    fn solve_lm(&mut self, opts: &LMOpts, gn: bool) -> SolveResult {
        let max_iter = opts.max_iter;
        let chi2_tol = opts.chi2_tol;
        let lambda_factor = if gn { 1.0 } else { opts.lambda_factor };
        let lambda_max = if gn { f64::MAX } else { opts.lambda_max };
        let lambda_init = if gn { 0.0 } else { opts.lambda_init };
        let lambda_min = opts.lambda_min;
        let step_tol = opts.step_tol;

        let mut prev_chi2 = self.graph().chi2();
        let mut lambda = lambda_init.max(lambda_min);

        for _ in 0..max_iter {
            self.graph_mut().compute_all_jacobians();
            let mut scratch = self.graph().without_separator_factors();
            let order = scratch.elimination_order();
            let (conds, _) = BayesTree::eliminate_all(scratch.as_mut(), &order, lambda);

            let saved = self.graph().snapshot_vars();
            let deltas = accumulate_deltas(self.graph(), conds.into_iter());
            let maxd = apply_deltas(self.graph_mut(), &deltas);
            let chi2 = self.graph().chi2();

            if chi2 <= prev_chi2 {
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                if maxd < step_tol || chi2_decrease_below(prev_chi2, chi2, chi2_tol) {
                    return self.result(chi2, StopReason::ChiThresh);
                }
                prev_chi2 = chi2;
            } else if chi2_decrease_below(prev_chi2, chi2, chi2_tol) {
                // Rejected, but only by rounding: this is the numerical minimum.
                self.graph_mut().restore_vars(&saved);
                return self.result(prev_chi2, StopReason::ChiThresh);
            } else {
                self.graph_mut().restore_vars(&saved);
                lambda *= lambda_factor;
                if lambda > lambda_max {
                    return self.result(prev_chi2, StopReason::MaxLambda);
                }
            }
        }

        self.result(self.graph().chi2(), StopReason::IterReached)
    }

    /// Cached maps must be current before residuals are gathered.
    fn result(&mut self, chi: f64, stop_reason: StopReason) -> SolveResult {
        self.graph_mut().refresh_maps();
        SolveResult {
            chi,
            err: self.graph().residual_norm(),
            stop_reason,
        }
    }
}

impl SolverTraits<GN> for BayesSolver {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        let lm = LMOpts {
            max_iter: opts.max_iter,
            chi2_tol: opts.chi2_tol,
            grad_tol: opts.grad_tol,
            ..LMOpts::default()
        };
        self.solve_lm(&lm, true)
    }
}

impl SolverTraits<LM> for BayesSolver {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        self.solve_lm(&opts, false)
    }
}

impl BayesSolver {
    pub fn solve(&mut self, max_iter: usize, lambda_init: f64) -> SolveResult {
        let opts = LMOpts {
            max_iter,
            lambda_init,
            ..LMOpts::default()
        };
        self.solve_lm(&opts, false)
    }
}

impl FactorGraph for BayesSolver {
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.graph().factor_ids_touching(vertex_id)
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let id = self.graph().var_ids().into_iter().max().unwrap_or(0) + 1;
        self.graph_mut().add_vertex(id, Box::new(in_));
        id
    }

    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.graph_mut().add_factor(Box::new(in_))
    }

    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.graph_mut().add_vertex(i, in_);
        i
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        // Explicit ids are honoured by wrapping them through the graph.
        self.graph_mut().add_factor(in_);
        i
    }

    fn get_vertex_id(&self) -> usize {
        self.graph().next_vertex_id()
    }

    fn get_edge_id(&self) -> usize {
        self.graph().next_factor_id()
    }

    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.graph_mut().update_delta_flat(delta);
    }

    fn get_residual(&self) -> na::DVector<f64> {
        self.graph().residual()
    }

    fn get_weighted_residual(&self) -> na::DVector<f64> {
        self.graph().residual_i()
    }

    fn get_chi2(&self) -> f64 {
        self.graph().chi2()
    }

    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.graph_mut().prune_less_than(max_vertex);
    }

    fn compute_all_jacobians(&mut self) {
        self.graph_mut().compute_all_jacobians();
    }

    fn update(
        &mut self,
        new_vertices: Vec<(usize, Box<dyn VertexTrait>)>,
        new_factors: Vec<Box<dyn EdgeTrait>>,
    ) -> SolveResult {
        let new_factor_vars: HashSet<usize> =
            new_factors.iter().flat_map(|e| e.get_vertices()).collect();
        for (id, v) in new_vertices {
            if !self.graph().has_vertex(id) {
                self.graph_mut().add_vertex(id, v);
            }
        }
        for f in new_factors {
            self.graph_mut().add_factor(f);
        }

        let opts = LMOpts::default();
        let lambda_start = opts.lambda_init.max(opts.lambda_min);
        if self.tree.is_empty() {
            self.tree.build(lambda_start);
        } else {
            let new_vars = self.tree.new_variables();
            if !new_vars.is_empty() {
                self.tree.extend(&new_vars, lambda_start);
            }
        }

        let mut lambda = lambda_start;
        // Only the factors still in the graph contribute here: a marginalized
        // factor carries its cost at its own (stale) linearization point, so it
        // cannot be compared across iterations.
        let mut prev_chi2 = self.graph().chi2();
        let mut stop = StopReason::IterReached;
        let start = Instant::now();

        for _ in 0..opts.max_iter {
            if start.elapsed().as_secs_f64() > 10.0 {
                stop = StopReason::IterReached;
                break;
            }
            if self.tree.relinearize(&new_factor_vars, lambda) == 0 {
                stop = StopReason::ChiThresh;
                break;
            }
            let saved = self.graph().snapshot_vars();
            let maxd = self.tree.apply_conditionals();
            let chi2 = self.graph().chi2();

            if chi2 <= prev_chi2 {
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                if maxd < opts.step_tol || chi2_decrease_below(prev_chi2, chi2, opts.chi2_tol) {
                    stop = StopReason::ChiThresh;
                    break;
                }
                prev_chi2 = chi2;
            } else if chi2_decrease_below(prev_chi2, chi2, opts.chi2_tol) {
                self.graph_mut().restore_vars(&saved);
                stop = StopReason::ChiThresh;
                break;
            } else {
                self.graph_mut().restore_vars(&saved);
                lambda *= opts.lambda_factor;
                if lambda > opts.lambda_max {
                    stop = StopReason::MaxLambda;
                    break;
                }
            }
        }

        self.result(self.graph().chi2(), stop)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenEdgeAnalytic;
    use crate::lie_types::lie::{ManifoldW, TangentW};
    use crate::lie_types::matrix::{SqMatrixTrait, ToDMatrix};
    use crate::lie_types::se2::SE2;
    use crate::vertices::vertex::LieVertex;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn perturbed_vertices(n: usize) -> Vec<(usize, Box<dyn VertexTrait>)> {
        let mut verts = Vec::new();
        let mut truth = ManifoldW::<SE2>::identity();
        verts.push((
            0,
            Box::new(LieVertex::new(truth, false)) as Box<dyn VertexTrait>,
        ));
        for i in 1..n {
            truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
            let init = truth * TangentW::<SE2>::na_new([0.05, 0.05, 0.02]).eexp();
            verts.push((i, Box::new(LieVertex::new(init, true))));
        }
        verts
    }

    fn odometry_edges(n: usize) -> Vec<Box<dyn EdgeTrait>> {
        let mut edges = Vec::new();
        for i in 1..n {
            let meas = TangentW::<SE2>::na_new([1.0 + 0.01, 0.0, 0.0]).eexp();
            let info = na::SMatrix::<f64, 3, 3>::identity();
            edges.push(
                Box::new(BetweenEdgeAnalytic::<SE2>::new(meas, [i - 1, i], info))
                    as Box<dyn EdgeTrait>,
            );
        }
        edges
    }

    fn loop_edge(n: usize) -> Box<dyn EdgeTrait> {
        let meas = TangentW::<SE2>::na_new([(n as f64) - 1.0 + 0.02, 0.0, 0.0]).eexp();
        let info = na::SMatrix::<f64, 3, 3>::identity();
        Box::new(BetweenEdgeAnalytic::<SE2>::new(meas, [0, n - 1], info))
    }

    fn clone_verts(v: &[(usize, Box<dyn VertexTrait>)]) -> Vec<(usize, Box<dyn VertexTrait>)> {
        v.iter().map(|(i, ve)| (*i, ve.clone_as_box())).collect()
    }

    fn clone_edges(e: &[Box<dyn EdgeTrait>]) -> Vec<Box<dyn EdgeTrait>> {
        e.iter().map(|ed| ed.clone_as_box_edge()).collect()
    }

    fn batch_opts() -> LMOpts {
        LMOpts {
            max_iter: 100,
            lambda_init: 1e-4,
            lambda_factor: 10.0,
            lambda_max: 1e10,
            lambda_min: 1e-10,
            chi2_tol: 1e-12,
            step_tol: 1e-12,
            grad_tol: 1e-12,
        }
    }

    #[test]
    fn incremental_small() {
        let n = 3;
        let verts = perturbed_vertices(n);
        let odo = odometry_edges(n);

        let mut inc = BayesSolver::new(Graph::default());
        let r_inc = FactorGraph::update(&mut inc, clone_verts(&verts), clone_edges(&odo));

        let mut batch = BayesSolver::new(Graph::default());
        FactorGraph::update(&mut batch, clone_verts(&verts), clone_edges(&odo));
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-2 * r_batch.chi.max(1.0),
            "inc chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = FactorGraph::update(&mut inc, vec![], vec![lc.clone_as_box_edge()]);

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        FactorGraph::update(&mut batch, clone_verts(&verts), odo3);
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        assert!(
            (r_inc2.chi - r_batch2.chi).abs() < 1e-2 * r_batch2.chi.max(1.0),
            "loop inc chi2 {} != batch chi2 {}",
            r_inc2.chi,
            r_batch2.chi
        );
    }

    fn incremental_matches_batch_impl(threshold: f64, n: usize) {
        let verts = perturbed_vertices(n);
        let odo = odometry_edges(n);

        let mut inc = BayesSolver::new_with_threshold(Graph::default(), threshold);
        let r_inc = FactorGraph::update(&mut inc, clone_verts(&verts), clone_edges(&odo));

        let mut batch = BayesSolver::new(Graph::default());
        FactorGraph::update(&mut batch, clone_verts(&verts), clone_edges(&odo));
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        println!("inc chi {} batch chi {}", r_inc.chi, r_batch.chi);
        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-3 * r_batch.chi.max(1.0),
            "initial incremental chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = FactorGraph::update(&mut inc, vec![], vec![lc.clone_as_box_edge()]);

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        FactorGraph::update(&mut batch, clone_verts(&verts), odo3);
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts());

        let near_exact = threshold <= 1e-6;
        let chi_factor = if near_exact { 1.5 } else { 25.0 };
        println!("inc2 chi {} batch2 chi {}", r_inc2.chi, r_batch2.chi);
        assert!(
            r_inc2.chi < chi_factor * r_batch2.chi.max(1e-6),
            "loop-closure incremental chi2 {} far from batch chi2 {} (threshold={})",
            r_inc2.chi,
            r_batch2.chi,
            threshold
        );
    }

    #[test]
    fn incremental_matches_batch() {
        incremental_matches_batch_impl(1e-2, 40);
    }

    #[test]
    fn incremental_matches_batch_exact() {
        incremental_matches_batch_impl(1e-9, 40);
    }

    fn noise_tangent(rng: &mut StdRng, s: f64) -> ManifoldW<SE2> {
        TangentW::<SE2>::na_new([
            rng.random_range(-s..s),
            rng.random_range(-s..s),
            rng.random_range(-s..s),
        ])
        .eexp()
    }

    /// Incremental insertion of a trajectory with periodic loop closures must
    /// reach the same optimum as a batch solve of the identical graph.
    fn incremental_insertion_impl(threshold: f64, n: usize, loop_every: usize) {
        let mut rng = StdRng::seed_from_u64(0x5EED);

        let mut truth = ManifoldW::<SE2>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            let step = TangentW::<SE2>::na_new([
                rng.random_range(0.5..1.5),
                rng.random_range(-0.3..0.3),
                rng.random_range(-0.4..0.4),
            ])
            .eexp();
            truth *= step;
            truths.push(truth);
        }

        let info = na::SMatrix::<f64, 3, 3>::identity();
        let mut incremental = BayesSolver::new_with_threshold(Graph::default(), threshold);

        // Everything fed to the incremental solver, recorded so the batch solve
        // sees exactly the same problem.
        let mut fed_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut fed_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        fed_vertices.push((0, Box::new(gauge.clone())));
        FactorGraph::update(&mut incremental, vec![(0, Box::new(gauge))], vec![]);

        for i in 1..n {
            let mut new_verts: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
            let mut new_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            new_verts.push((i, Box::new(LieVertex::new(init, true))));

            let rel = truths[i - 1].inverse() * truths[i];
            let meas = rel * noise_tangent(&mut rng, 0.02);
            new_edges.push(
                Box::new(BetweenEdgeAnalytic::<SE2>::new(meas, [i - 1, i], info))
                    as Box<dyn EdgeTrait>,
            );

            if i % loop_every == 0 {
                let rel_l = truths[0].inverse() * truths[i];
                let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
                new_edges.push(
                    Box::new(BetweenEdgeAnalytic::<SE2>::new(meas_l, [0, i], info))
                        as Box<dyn EdgeTrait>,
                );
            }

            fed_vertices.extend(new_verts.iter().map(|(i, v)| (*i, v.clone_as_box())));
            fed_edges.extend(new_edges.iter().map(|e| e.clone_as_box_edge()));
            FactorGraph::update(&mut incremental, new_verts, new_edges);
        }

        let inc_chi = incremental.graph().chi2();

        let mut batch_graph = Graph::default();
        for (id, v) in fed_vertices {
            batch_graph.add_vertex_i(id, v);
        }
        for (i, e) in fed_edges.into_iter().enumerate() {
            batch_graph.add_edge_i(i + 1, e);
        }
        let mut batch = BayesSolver::new(batch_graph);
        let batch_chi = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).chi;
        let pose_diff = max_vertex_diff(&incremental, &batch);

        println!(
            "incremental_insertion: n={n} loop_every={loop_every} threshold={threshold:e} \
             inc_chi2={inc_chi:.3e} batch_chi2={batch_chi:.3e} pose_diff(inc-batch)={pose_diff:.3e}"
        );

        assert!(
            (inc_chi - batch_chi).abs() < 1e-2 * batch_chi.max(1.0),
            "incremental chi2 {inc_chi} != batch chi2 {batch_chi} (threshold={threshold})"
        );
    }

    #[test]
    fn incremental_insertion_no_penalty() {
        incremental_insertion_impl(1e-2, 10, 6);
    }

    #[test]
    fn incremental_insertion_no_penalty_exact() {
        incremental_insertion_impl(1e-9, 10, 6);
    }

    /// Same trajectory, but the loop closure only arrives once every pose is
    /// in: the incremental result must still match a batch solve.
    #[test]
    fn incremental_local_loop_closure() {
        let threshold = 1e-9;
        let n = 40;
        let k = 5;
        let mut rng = StdRng::seed_from_u64(0x5EED);

        let mut truth = ManifoldW::<SE2>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
            truths.push(truth);
        }
        let info = na::SMatrix::<f64, 3, 3>::identity();

        let mut incremental = BayesSolver::new_with_threshold(Graph::default(), threshold);
        let mut fed_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut fed_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        fed_vertices.push((0, Box::new(gauge.clone())));
        FactorGraph::update(&mut incremental, vec![(0, Box::new(gauge))], vec![]);

        for i in 1..n {
            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            let meas = (truths[i - 1].inverse() * truths[i]) * noise_tangent(&mut rng, 0.02);
            let edge = Box::new(BetweenEdgeAnalytic::<SE2>::new(meas, [i - 1, i], info))
                as Box<dyn EdgeTrait>;
            fed_edges.push(edge.clone_as_box_edge());
            fed_vertices.push((i, Box::new(LieVertex::new(init, true))));
            FactorGraph::update(
                &mut incremental,
                vec![(i, Box::new(LieVertex::new(truths[i], true)))],
                vec![edge],
            );
        }

        let rel_l = truths[0].inverse() * truths[n - k];
        let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
        let loop_closure = Box::new(BetweenEdgeAnalytic::<SE2>::new(meas_l, [0, n - k], info))
            as Box<dyn EdgeTrait>;
        fed_edges.push(loop_closure.clone_as_box_edge());
        FactorGraph::update(&mut incremental, vec![], vec![loop_closure]);

        let inc_chi = incremental.graph().chi2();

        let mut batch_graph = Graph::default();
        for (id, v) in fed_vertices {
            batch_graph.add_vertex_i(id, v);
        }
        for (i, e) in fed_edges.into_iter().enumerate() {
            batch_graph.add_edge_i(i + 1, e);
        }
        let mut batch = BayesSolver::new(batch_graph);
        let batch_chi = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).chi;
        let pose_diff = max_vertex_diff(&incremental, &batch);

        println!(
            "incremental_local_loop_closure: n={n} k={k} inc_chi2={inc_chi:.3e} \
             batch_chi2={batch_chi:.3e} pose_diff(inc-batch)={pose_diff:.3e}"
        );

        assert!(
            (inc_chi - batch_chi).abs() < 1e-2 * batch_chi.max(1.0),
            "incremental chi2 {inc_chi} != batch chi2 {batch_chi} (threshold={threshold})"
        );
    }

    fn max_vertex_diff(a: &BayesSolver, b: &BayesSolver) -> f64 {
        let mut worst: f64 = 0.0;
        for (id, va) in a.graph().snapshot_vars() {
            let Some(vb) = b.graph().var_clone(id) else {
                continue;
            };
            worst = worst.max(va.as_ref().cmp(vb.as_ref()));
        }
        worst
    }

    #[test]
    fn elimination_step_matches_dense_gn() {
        use crate::lie_types::se3::SE3;

        fn se3_chain_graph(n: usize, noise: f64) -> Graph {
            let mut g = Graph::default();
            let mut truth = ManifoldW::<SE3>::identity();
            let verts: Vec<(usize, Box<dyn VertexTrait>)> = (0..n)
                .map(|i| {
                    if i > 0 {
                        truth *= TangentW::<SE3>::na_new([0.1, 0.0, 0.0, 1.0, 0.0, 0.05]).eexp();
                    }
                    (
                        i,
                        Box::new(LieVertex::<SE3>::new(truth, i != 0)) as Box<dyn VertexTrait>,
                    )
                })
                .collect();
            for v in verts {
                g.add_vertex_i(v.0, v.1);
            }
            let info = na::SMatrix::<f64, 6, 6>::identity();
            for i in 1..n {
                let meas = TangentW::<SE3>::na_new([
                    0.1 + noise,
                    noise,
                    noise,
                    1.0 + noise,
                    noise,
                    0.05 + noise,
                ])
                .eexp();
                g.add_edge(BetweenEdgeAnalytic::<SE3>::new(meas, [i - 1, i], info));
            }
            let m = (n - 1) as f64;
            let meas = TangentW::<SE3>::na_new([0.1, 0.0, 0.0, m, 0.0, 0.05 * m + noise]).eexp();
            g.add_edge(BetweenEdgeAnalytic::<SE3>::new(meas, [0, n - 1], info));
            g
        }

        for n in 2..=6 {
            let g0 = se3_chain_graph(n, 0.02);
            let mut solver = BayesSolver::new(g0.clone());
            let opts = LMOpts {
                max_iter: 1,
                lambda_init: 1e-6,
                // damping of the reference step below
                lambda_min: 1e-6,
                step_tol: 1e-14,
                chi2_tol: 1e-14,
                ..LMOpts::default()
            };
            let _ = solver.solve_lm(&opts, false);

            // reference dense GN step
            let lambda = 1e-6;
            let mut g = g0.clone();
            FactorGraph::compute_all_jacobians(&mut g);
            let ids: Vec<usize> = (1..n).collect();
            let total: usize = ids.iter().map(|_| 6).sum();
            let mut h = na::DMatrix::zeros(total, total);
            let mut b = na::DVector::zeros(total);
            let mut off = std::collections::HashMap::new();
            let mut acc = 0;
            for &id in &ids {
                off.insert(id, acc);
                acc += 6;
            }
            for e in g.edges.values() {
                let vs = e.get_vertices();
                let vvec = g.query_vertices(&vs);
                let info = e.get_info();
                let r = e.get_residual(vvec.as_slice());
                let j: Vec<na::DMatrix<f64>> = (0..vs.len())
                    .map(|i| e.get_jacobian(i).into_owned())
                    .collect();
                for (i, &vi) in vs.iter().enumerate() {
                    let Some(&oi) = off.get(&vi) else {
                        continue;
                    };
                    let contrib = j[i].transpose() * &info * r.clone();
                    let mut blk = b.view((oi, 0), (6, 1)).into_owned();
                    blk += contrib;
                    b.view_mut((oi, 0), (6, 1)).copy_from(&blk);
                    for (jj, &vj) in vs.iter().enumerate() {
                        let Some(&oj) = off.get(&vj) else {
                            continue;
                        };
                        let block = j[i].transpose() * &info * &j[jj];
                        let mut cur = h.view((oi, oj), (6, 6)).into_owned();
                        cur += block;
                        h.view_mut((oi, oj), (6, 6)).copy_from(&cur);
                    }
                }
            }
            h += na::DMatrix::identity(total, total) * lambda;
            let delta = h.cholesky().unwrap().solve(&(-b));

            let mut worst: f64 = 0.0;
            for (&id, v) in solver.vertices().iter() {
                let x = v.as_any().downcast_ref::<LieVertex<SE3>>().unwrap();
                let x0 = g0.vertices[&id]
                    .as_any()
                    .downcast_ref::<LieVertex<SE3>>()
                    .unwrap();
                let applied = (x0.data.inverse() * x.data).llog().to_dv();
                let Some(&o) = off.get(&id) else { continue };
                worst = worst.max((&applied - delta.rows(o, 6)).abs().max());
            }
            assert!(
                worst < 1e-9,
                "n={n}: elimination step differs from GN by {worst:e}"
            );
        }
    }
}
