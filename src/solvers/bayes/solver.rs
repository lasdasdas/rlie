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

pub struct BayesSolver<'a> {
    base: &'a mut Graph,
    tree: BayesTree,
    graph_generation: u64,
}

impl<'a> BayesSolver<'a> {
    /// Builds a solver over a validated graph.
    ///
    /// # Errors
    ///
    /// Returns [`GraphError`] if the graph is structurally invalid.
    pub fn new(base: &'a mut Graph) -> Result<Self, crate::solvers::graph::GraphError> {
        base.validate()?;
        let graph_generation = base.generation();
        Ok(Self {
            base,
            tree: BayesTree::default(),
            graph_generation,
        })
    }

    #[must_use]
    pub fn graph(&self) -> &Graph {
        self.base
    }

    pub fn set_relinearize_threshold(&mut self, threshold: f64) {
        self.tree.set_relinearize_threshold(threshold);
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
        let max_iter = opts.max_iter;
        let chi2_tol = opts.chi2_tol;
        let lambda_factor = if gn { 1.0 } else { opts.lambda_factor };
        let lambda_max = if gn { f64::MAX } else { opts.lambda_max };
        let lambda_init = if gn { 0.0 } else { opts.lambda_init };
        let lambda_min = opts.lambda_min;
        let step_tol = opts.step_tol;

        let mut prev_chi2 = self.base.chi2()?;
        let mut lambda = lambda_init.max(lambda_min);

        for _ in 0..max_iter {
            self.base.compute_all_jacobians()?;
            let mut scratch = self.base.without_linear_factors()?;
            let order = scratch.elimination_order();
            let mut tree = BayesTree::default();
            let _ = tree.eliminate_all(&mut scratch, &order, lambda)?;

            let saved = self.base.snapshot();
            let maxd = tree.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            let chi2_change = (prev_chi2 - chi2).abs();
            let chi2_converged = chi2_change < chi2_tol
                || chi2_change < chi2_tol * prev_chi2.abs().max(f64::MIN_POSITIVE);

            if chi2 <= prev_chi2 {
                lambda = (lambda / lambda_factor).max(opts.lambda_min);
                if maxd < step_tol || chi2_converged {
                    return self.result(chi2, StopReason::ChiThresh);
                }
                prev_chi2 = chi2;
            } else if chi2_converged {
                // Rejected, but only by rounding: this is the numerical minimum.
                self.base.restore(&saved);
                return self.result(prev_chi2, StopReason::ChiThresh);
            } else {
                self.base.restore(&saved);
                lambda *= lambda_factor;
                if lambda > lambda_max {
                    return self.result(prev_chi2, StopReason::MaxLambda);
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
        self.update_with_opts(new_vertices, new_factors, LMOpts::default())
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

        let mut lambda = lambda_start;
        // Only the factors still in the graph contribute here: a marginalized
        // factor carries its cost at its own (stale) linearization point, so it
        // cannot be compared across iterations.
        let mut prev_chi2 = self.base.chi2()?;
        let mut stop = StopReason::IterReached;

        for _ in 0..opts.max_iter {
            if self.tree.relinearize(self.base, &new_factor_vars, lambda)? == 0 {
                stop = StopReason::ChiThresh;
                break;
            }
            let saved = self.base.snapshot();
            let maxd = self.tree.apply_conditionals(self.base)?;
            let chi2 = self.base.chi2()?;
            let chi2_change = (prev_chi2 - chi2).abs();
            let chi2_converged = chi2_change < opts.chi2_tol
                || chi2_change < opts.chi2_tol * prev_chi2.abs().max(f64::MIN_POSITIVE);

            if chi2 <= prev_chi2 {
                lambda = (lambda / opts.lambda_factor).max(opts.lambda_min);
                if maxd < opts.step_tol || chi2_converged {
                    stop = StopReason::ChiThresh;
                    break;
                }
                prev_chi2 = chi2;
            } else if chi2_converged {
                self.base.restore(&saved);
                stop = StopReason::ChiThresh;
                break;
            } else {
                self.base.restore(&saved);
                lambda *= opts.lambda_factor;
                if lambda > opts.lambda_max {
                    stop = StopReason::MaxLambda;
                    break;
                }
            }
        }

        self.result(self.base.chi2()?, stop)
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
    use nalgebra as na;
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
            edges.push(Box::new(
                BetweenEdgeAnalytic::<SE2>::try_new(meas, [i - 1, i], info).unwrap(),
            ) as Box<dyn EdgeTrait>);
        }
        edges
    }

    fn loop_edge(n: usize) -> Box<dyn EdgeTrait> {
        let meas = TangentW::<SE2>::na_new([(n as f64) - 1.0 + 0.02, 0.0, 0.0]).eexp();
        let info = na::SMatrix::<f64, 3, 3>::identity();
        Box::new(BetweenEdgeAnalytic::<SE2>::try_new(meas, [0, n - 1], info).unwrap())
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

        let mut inc_graph = Graph::default();
        let mut inc = BayesSolver::new(&mut inc_graph).unwrap();
        let r_inc = inc.update(clone_verts(&verts), clone_edges(&odo)).unwrap();

        let mut batch_graph = Graph::default();
        let mut batch = BayesSolver::new(&mut batch_graph).unwrap();
        batch
            .update(clone_verts(&verts), clone_edges(&odo))
            .unwrap();
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).unwrap();

        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-2 * r_batch.chi.max(1.0),
            "inc chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = inc.update(vec![], vec![lc.clone_as_box_edge()]).unwrap();

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        batch.update(clone_verts(&verts), odo3).unwrap();
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).unwrap();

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

        let mut inc_graph = Graph::default();
        let mut inc = BayesSolver::new(&mut inc_graph).unwrap();
        inc.set_relinearize_threshold(threshold);
        let r_inc = inc.update(clone_verts(&verts), clone_edges(&odo)).unwrap();

        let mut batch_graph = Graph::default();
        let mut batch = BayesSolver::new(&mut batch_graph).unwrap();
        batch
            .update(clone_verts(&verts), clone_edges(&odo))
            .unwrap();
        let r_batch = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).unwrap();

        println!("inc chi {} batch chi {}", r_inc.chi, r_batch.chi);
        assert!(
            (r_inc.chi - r_batch.chi).abs() < 1e-3 * r_batch.chi.max(1.0),
            "initial incremental chi2 {} != batch chi2 {}",
            r_inc.chi,
            r_batch.chi
        );

        let lc = loop_edge(n);
        let r_inc2 = inc.update(vec![], vec![lc.clone_as_box_edge()]).unwrap();

        let mut odo3 = clone_edges(&odo);
        odo3.push(lc);
        batch.update(clone_verts(&verts), odo3).unwrap();
        let r_batch2 = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts()).unwrap();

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
        let mut incremental_graph = Graph::default();
        let mut incremental = BayesSolver::new(&mut incremental_graph).unwrap();
        incremental.set_relinearize_threshold(threshold);

        // Everything fed to the incremental solver, recorded so the batch solve
        // sees exactly the same problem.
        let mut fed_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut fed_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        fed_vertices.push((0, Box::new(gauge.clone())));
        incremental
            .update(vec![(0, Box::new(gauge))], vec![])
            .unwrap();

        for i in 1..n {
            let mut new_verts: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
            let mut new_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            new_verts.push((i, Box::new(LieVertex::new(init, true))));

            let rel = truths[i - 1].inverse() * truths[i];
            let meas = rel * noise_tangent(&mut rng, 0.02);
            new_edges.push(Box::new(
                BetweenEdgeAnalytic::<SE2>::try_new(meas, [i - 1, i], info).unwrap(),
            ) as Box<dyn EdgeTrait>);

            if i % loop_every == 0 {
                let rel_l = truths[0].inverse() * truths[i];
                let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
                new_edges.push(Box::new(
                    BetweenEdgeAnalytic::<SE2>::try_new(meas_l, [0, i], info).unwrap(),
                ) as Box<dyn EdgeTrait>);
            }

            fed_vertices.extend(new_verts.iter().map(|(i, v)| (*i, v.clone_as_box())));
            fed_edges.extend(new_edges.iter().map(|e| e.clone_as_box_edge()));
            incremental.update(new_verts, new_edges).unwrap();
        }

        let inc_chi = incremental.graph().chi2().unwrap();

        let mut batch_graph = Graph::default();
        for (id, v) in fed_vertices {
            batch_graph.insert_vertex(id, v).unwrap();
        }
        for (i, e) in fed_edges.into_iter().enumerate() {
            batch_graph.insert_edge(i + 1, e).unwrap();
        }
        let mut batch = BayesSolver::new(&mut batch_graph).unwrap();
        let batch_chi = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts())
            .unwrap()
            .chi;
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

        let mut incremental_graph = Graph::default();
        let mut incremental = BayesSolver::new(&mut incremental_graph).unwrap();
        incremental.set_relinearize_threshold(threshold);
        let mut fed_vertices: Vec<(usize, Box<dyn VertexTrait>)> = Vec::new();
        let mut fed_edges: Vec<Box<dyn EdgeTrait>> = Vec::new();

        let gauge = LieVertex::new(truths[0], false);
        fed_vertices.push((0, Box::new(gauge.clone())));
        incremental
            .update(vec![(0, Box::new(gauge))], vec![])
            .unwrap();

        for i in 1..n {
            let init = truths[i] * noise_tangent(&mut rng, 0.05);
            let meas = (truths[i - 1].inverse() * truths[i]) * noise_tangent(&mut rng, 0.02);
            let edge =
                Box::new(BetweenEdgeAnalytic::<SE2>::try_new(meas, [i - 1, i], info).unwrap())
                    as Box<dyn EdgeTrait>;
            fed_edges.push(edge.clone_as_box_edge());
            fed_vertices.push((i, Box::new(LieVertex::new(init, true))));
            incremental
                .update(
                    vec![(i, Box::new(LieVertex::new(truths[i], true)))],
                    vec![edge],
                )
                .unwrap();
        }

        let rel_l = truths[0].inverse() * truths[n - k];
        let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
        let loop_closure =
            Box::new(BetweenEdgeAnalytic::<SE2>::try_new(meas_l, [0, n - k], info).unwrap())
                as Box<dyn EdgeTrait>;
        fed_edges.push(loop_closure.clone_as_box_edge());
        incremental.update(vec![], vec![loop_closure]).unwrap();

        let inc_chi = incremental.graph().chi2().unwrap();

        let mut batch_graph = Graph::default();
        for (id, v) in fed_vertices {
            batch_graph.insert_vertex(id, v).unwrap();
        }
        for (i, e) in fed_edges.into_iter().enumerate() {
            batch_graph.insert_edge(i + 1, e).unwrap();
        }
        let mut batch = BayesSolver::new(&mut batch_graph).unwrap();
        let batch_chi = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, batch_opts())
            .unwrap()
            .chi;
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

    fn max_vertex_diff(a: &BayesSolver<'_>, b: &BayesSolver<'_>) -> f64 {
        let mut worst: f64 = 0.0;
        for (id, va) in a.graph().snapshot() {
            let Some(vb) = b.graph().vertex(id) else {
                continue;
            };
            worst = worst.max(va.as_ref().cmp(vb));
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
                g.insert_vertex(v.0, v.1).unwrap();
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
                g.add_edge(BetweenEdgeAnalytic::<SE3>::try_new(meas, [i - 1, i], info).unwrap())
                    .unwrap();
            }
            let m = (n - 1) as f64;
            let meas = TangentW::<SE3>::na_new([0.1, 0.0, 0.0, m, 0.0, 0.05 * m + noise]).eexp();
            g.add_edge(BetweenEdgeAnalytic::<SE3>::try_new(meas, [0, n - 1], info).unwrap())
                .unwrap();
            g
        }

        for n in 2..=6 {
            let g0 = se3_chain_graph(n, 0.02);
            let mut solver_graph = g0.clone();
            let mut solver = BayesSolver::new(&mut solver_graph).unwrap();
            let opts = LMOpts {
                max_iter: 1,
                lambda_init: 1e-6,
                // damping of the reference step below
                lambda_min: 1e-6,
                step_tol: 1e-14,
                chi2_tol: 1e-14,
                ..LMOpts::default()
            };
            let _ = solver.solve_lm(&opts, false).unwrap();

            // reference dense GN step
            let lambda = 1e-6;
            let mut g = g0.clone();
            g.compute_all_jacobians().unwrap();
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
            for (_, e) in g.factors() {
                let vs = e.get_vertices();
                let vvec = g.query_vertices(&vs).unwrap();
                let info = e.get_info();
                let r = e.try_get_residual(vvec.as_slice()).unwrap();
                let j: Vec<na::DMatrix<f64>> = (0..vs.len())
                    .map(|i| e.get_jacobian(i).into_owned())
                    .collect();
                for (i, &vi) in vs.iter().enumerate() {
                    let Some(&oi) = off.get(&vi) else {
                        continue;
                    };
                    let contrib = j[i].transpose() * info * r.clone();
                    let mut blk = b.view((oi, 0), (6, 1)).into_owned();
                    blk += contrib;
                    b.view_mut((oi, 0), (6, 1)).copy_from(&blk);
                    for (jj, &vj) in vs.iter().enumerate() {
                        let Some(&oj) = off.get(&vj) else {
                            continue;
                        };
                        let block = j[i].transpose() * info * &j[jj];
                        let mut cur = h.view((oi, oj), (6, 6)).into_owned();
                        cur += block;
                        h.view_mut((oi, oj), (6, 6)).copy_from(&cur);
                    }
                }
            }
            h += na::DMatrix::identity(total, total) * lambda;
            let delta = h.cholesky().unwrap().solve(&(-b));

            let mut worst: f64 = 0.0;
            for (id, v) in solver.graph().vertices() {
                let x = v.as_any().downcast_ref::<LieVertex<SE3>>().unwrap();
                let x0 = g0
                    .vertex(id)
                    .unwrap()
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
