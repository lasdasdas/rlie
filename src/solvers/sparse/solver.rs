// Targeted allows: math-variable names and crate-internal visibility are intentional.
#![allow(clippy::similar_names, clippy::redundant_pub_crate)]

use crate::solvers::graph::Graph;
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use crate::solvers::sparse::Ordering;
use crate::solvers::sparse::assembly::SparseAssembler;
use crate::utils::Timer;

#[cfg(test)]
use crate::solvers::graph::GraphError;
#[cfg(test)]
use crate::vertices::vertex::EdgeId;

pub use crate::solvers::sparse::error::SparseSolverError;

/// Batch sparse solver (Gauss-Newton / LM / Dogleg).
///
/// Supports ordinary nonlinear factors only. Linear separator/marginal factors
/// are rejected at construction (`UnsupportedFactorKind`).
///
/// Numeric factorization uses `faer::Par::Seq` (no internal rayon parallelism).
/// The solver mutably borrows the graph, so concurrent solver runs on the same
/// graph are prevented by the borrow checker.
pub struct SparseSolver<'a> {
    base: &'a mut Graph,
    ordering: Ordering,
}

impl<'a> SparseSolver<'a> {
    /// Builds a solver with METIS ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn new(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::with_ordering(base, Ordering::Metis)
    }

    /// Builds a solver for 2-D data (AMD ordering).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn new_2d(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::with_ordering(base, Ordering::Amd)
    }

    #[must_use]
    pub const fn graph(&self) -> &Graph {
        self.base
    }

    /// Solves with Gauss-Newton (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] on graph/linearization/factorization failures.
    pub fn solve_gn(&mut self, opts: GNOpts) -> Result<SolveResult, SparseSolverError> {
        <Self as SolverTraits<GN>>::solve(self, opts)
    }

    /// Solves with Levenberg-Marquardt (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] on graph/linearization/factorization failures.
    pub fn solve_lm(&mut self, opts: LMOpts) -> Result<SolveResult, SparseSolverError> {
        <Self as SolverTraits<LM>>::solve(self, opts)
    }

    /// Solves with Powell dogleg (inherent convenience, avoids UFCS).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] on graph/linearization/factorization failures.
    pub fn solve_dogleg(
        &mut self,
        opts: crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, SparseSolverError> {
        <Self as SolverTraits<crate::solvers::solver_traits::Dogleg>>::solve(self, opts)
    }

    /// Builds a solver with an explicit ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn with_ordering(
        base: &'a mut Graph,
        ordering: Ordering,
    ) -> Result<Self, SparseSolverError> {
        base.validate()?;
        for edge_id in base.factor_ids() {
            let Some(edge) = base.factor_raw(edge_id) else {
                continue;
            };
            if edge.is_linear_factor() {
                return Err(SparseSolverError::UnsupportedFactorKind { edge: edge_id });
            }
        }
        Ok(Self { base, ordering })
    }
}

impl SolverTraits<GN> for SparseSolver<'_> {
    type Error = SparseSolverError;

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

        let mut t = Timer::new("gn_setup");
        let mut assembler = SparseAssembler::try_new(self.base, self.ordering)?;
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.chi2()?;
        let mut vertex_backup = crate::solvers::graph::VertexStateBackup::default();

        for _ in 0..gn.max_iter {
            let max_abs_gradient = assembler.linearize(self.base)?;
            if crate::solvers::lm_policy::gradient_converged(max_abs_gradient, gn.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: self.base.residual()?.norm(),
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let delta = assembler.solve(self.base, None)?;
            self.base.backup_into(&mut vertex_backup);
            self.base.update_delta(&delta)?;
            let new_chi2 = self.base.chi2()?;
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during solve step: {new_chi2}"),
                });
            }
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during LM: {new_chi2}"),
                });
            }
            match crate::solvers::lm_policy::decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.norm()),
                0.0,
                &lm,
                true,
                None,
            ) {
                crate::solvers::lm_policy::StepDecision::Accept {
                    converged,
                    stop_reason,
                    ..
                } => {
                    curr_chi2 = new_chi2;
                    if converged {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: self.base.residual()?.norm(),
                            stop_reason,
                        });
                    }
                }
                crate::solvers::lm_policy::StepDecision::Reject { stop_reason, .. } => {
                    self.base.restore_from_backup(&vertex_backup);
                    if let Some(stop_reason) = stop_reason {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: self.base.residual()?.norm(),
                            stop_reason,
                        });
                    }
                    break;
                }
            }
        }

        if generation != self.base.generation() {
            return Err(SparseSolverError::Invariant {
                message: "graph topology changed during solve".to_string(),
            });
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: self.base.residual()?.norm(),
            stop_reason: StopReason::IterReached,
        })
    }
}

impl SolverTraits<LM> for SparseSolver<'_> {
    type Error = SparseSolverError;

    fn solve(&mut self, opts: LMOpts) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let lm = opts;
        let generation = self.base.generation();
        let mut lambda = lm.lambda_init.max(lm.lambda_min);

        let mut t = Timer::new("gn_setup");
        let mut assembler = SparseAssembler::try_new(self.base, self.ordering)?;
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.chi2()?;
        let mut vertex_backup = crate::solvers::graph::VertexStateBackup::default();

        for _ in 0..lm.max_iter {
            let max_abs_gradient = assembler.linearize(self.base)?;
            if crate::solvers::lm_policy::gradient_converged(max_abs_gradient, lm.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: self.base.residual()?.norm(),
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let delta = match assembler.solve(self.base, Some(lambda)) {
                Ok(d) => d,
                Err(SparseSolverError::FactorizationFailed { .. }) => {
                    // Damping recovery: increase lambda and retry instead of aborting.
                    lambda *= lm.lambda_factor.max(2.0);
                    if lambda > lm.lambda_max {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: self.base.residual()?.norm(),
                            stop_reason: StopReason::MaxLambda,
                        });
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };
            self.base.backup_into(&mut vertex_backup);
            self.base.update_delta(&delta)?;
            let new_chi2 = self.base.chi2()?;
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during solve step: {new_chi2}"),
                });
            }
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during LM: {new_chi2}"),
                });
            }
            match crate::solvers::lm_policy::decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.norm()),
                lambda,
                &lm,
                false,
                None,
            ) {
                crate::solvers::lm_policy::StepDecision::Accept {
                    converged,
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    curr_chi2 = new_chi2;
                    lambda = lambda_next;
                    if converged {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: self.base.residual()?.norm(),
                            stop_reason,
                        });
                    }
                }
                crate::solvers::lm_policy::StepDecision::Reject {
                    stop_reason,
                    lambda: lambda_next,
                } => {
                    self.base.restore_from_backup(&vertex_backup);
                    lambda = lambda_next;
                    if let Some(stop_reason) = stop_reason {
                        return Ok(SolveResult {
                            chi: curr_chi2,
                            err: self.base.residual()?.norm(),
                            stop_reason,
                        });
                    }
                }
            }
        }

        if generation != self.base.generation() {
            return Err(SparseSolverError::Invariant {
                message: "graph topology changed during solve".to_string(),
            });
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: self.base.residual()?.norm(),
            stop_reason: StopReason::IterReached,
        })
    }
}

impl SolverTraits<crate::solvers::solver_traits::Dogleg> for SparseSolver<'_> {
    type Error = SparseSolverError;

    #[allow(clippy::too_many_lines)] // Dogleg control flow is clearer as one state machine.
    fn solve(
        &mut self,
        opts: crate::solvers::solver_traits::DoglegOpts,
    ) -> Result<SolveResult, Self::Error> {
        opts.validate()?;
        let generation = self.base.generation();
        let mut assembler = SparseAssembler::try_new(self.base, self.ordering)?;
        let mut curr_chi2 = self.base.chi2()?;
        let mut vertex_backup = crate::solvers::graph::VertexStateBackup::default();
        let mut radius = opts.radius_init;

        for _ in 0..opts.max_iter {
            let max_abs_gradient = assembler.linearize(self.base)?;
            if crate::solvers::lm_policy::gradient_converged(max_abs_gradient, opts.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: self.base.residual()?.norm(),
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let b = assembler.gradient().clone(); // b = -g_f
            let g = -&b; // g_f
            let gg = g.dot(&g);
            if !gg.is_finite() || gg <= 0.0 {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: self.base.residual()?.norm(),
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

            let delta_gn = assembler.solve(self.base, None)?;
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
                    err: self.base.residual()?.norm(),
                    stop_reason: StopReason::ChiThresh,
                });
            }

            let pred_chi2 = pred_f;
            if !pred_chi2.is_finite() || pred_chi2 <= 0.0 {
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: self.base.residual()?.norm(),
                        stop_reason: StopReason::TrustRegionTooSmall,
                    });
                }
                continue;
            }

            self.base.backup_into(&mut vertex_backup);
            self.base.update_delta(&delta)?;
            let new_chi2 = self.base.chi2()?;
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during solve step: {new_chi2}"),
                });
            }
            if !new_chi2.is_finite() {
                self.base.restore_from_backup(&vertex_backup);
                return Err(SparseSolverError::Invariant {
                    message: format!("non-finite chi2 during LM: {new_chi2}"),
                });
            }
            let actual = curr_chi2 - new_chi2;
            let rho = actual / pred_chi2;

            if rho >= opts.eta && actual.is_finite() && actual > 0.0 {
                let prev = curr_chi2;
                curr_chi2 = new_chi2;
                if gn_norm <= radius + 1e-12 || rho > 0.75 {
                    radius = (radius * opts.grow).min(opts.radius_max);
                }
                if crate::solvers::lm_policy::chi2_converged(prev, curr_chi2, opts.chi2_tol) {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: self.base.residual()?.norm(),
                        stop_reason: StopReason::ChiThresh,
                    });
                }
            } else {
                self.base.restore_from_backup(&vertex_backup);
                radius *= opts.shrink;
                if radius < opts.radius_min {
                    return Ok(SolveResult {
                        chi: curr_chi2,
                        err: self.base.residual()?.norm(),
                        stop_reason: StopReason::MaxLambda,
                    });
                }
            }
        }

        if generation != self.base.generation() {
            return Err(SparseSolverError::Invariant {
                message: "graph topology changed during solve".to_string(),
            });
        }
        Ok(SolveResult {
            chi: curr_chi2,
            err: self.base.residual()?.norm(),
            stop_reason: StopReason::IterReached,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait};
    use crate::lie_types::se2::SE2;
    use crate::vertices::vertex::{SE2Vertex, VertexTrait};
    use nalgebra as na;

    #[test]
    fn assembler_incremental_structural_edits_keep_results() {
        use crate::solvers::sparse::assembly::SparseAssembler;
        use crate::solvers::sparse::workspace::Ordering;

        fn add_between(g: &mut Graph, a: usize, b: usize, dx: f64, dy: f64, dtheta: f64) -> usize {
            let e = BetweenSE2EdgeAnalytic::try_new_raw(
                TangentW::<SE2>::na_new([dx, dy, dtheta]).eexp(),
                [a, b],
                <SE2 as LieTrait>::JacobianT::identity(),
            )
            .unwrap();
            g.add_edge(e).unwrap().as_usize()
        }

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

        let mut assembler = SparseAssembler::try_new(&g, Ordering::Amd).unwrap();
        let g0 = assembler_linearize_chi2(&mut g, &mut assembler);
        assert!(g0.is_finite());

        // Structural addition introducing a new block (0-2 not present before): full rebuild fallback.
        let e02 = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let g1 = assembler_linearize_chi2(&mut g, &mut assembler);
        assert!(g1.is_finite());

        // Structural removal (layout unchanged): incremental LUT removal, symbolic kept as superset.
        g.remove_edge_raw(e02).unwrap();
        let g2 = assembler_linearize_chi2(&mut g, &mut assembler);
        assert!(g2.is_finite());

        // Structural addition with existing symbolic pattern covered (0-2 block existed before removal).
        let _e02b = add_between(&mut g, v0, v2, 2.0, 0.0, 0.0);
        let g3 = assembler_linearize_chi2(&mut g, &mut assembler);
        assert!(g3.is_finite());
    }

    fn assembler_linearize_chi2(
        g: &mut Graph,
        assembler: &mut crate::solvers::sparse::assembly::SparseAssembler,
    ) -> f64 {
        let max_grad = assembler.linearize(g).unwrap();
        assert!(max_grad.is_finite());
        let delta = assembler.solve(g, None).unwrap();
        assert!(delta.iter().all(|v| v.is_finite()));
        g.chi2().unwrap()
    }

    #[test]
    fn try_new_rejects_missing_vertex() {
        let mut g = Graph::default();
        let edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.insert_edge_unchecked(0, Box::new(edge));
        let Err(err) = SparseSolver::new(&mut g) else {
            panic!("expected missing-vertex error")
        };
        match err {
            SparseSolverError::Graph(GraphError::MissingVertex { edge: 0, .. }) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[derive(Clone)]
    struct FakeLinearFactor {
        vertices: Vec<usize>,
        hessian: na::DMatrix<f64>,
        jacobian: na::DMatrix<f64>,
    }

    impl EdgeEvaluateTrait for FakeLinearFactor {
        fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
            na::DVector::zeros(self.hessian.nrows())
        }

        fn get_linear_term(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
            na::DVector::zeros(self.hessian.nrows())
        }
    }

    impl ComputeJacobianTrait for FakeLinearFactor {
        fn try_compute_jacobians(
            &mut self,
            _v: &[&dyn VertexTrait],
        ) -> Result<(), crate::edges::edge::EdgeError> {
            Ok(())
        }
    }

    impl EdgeTraitBase for FakeLinearFactor {
        fn vertices(&self) -> &[usize] {
            &self.vertices
        }

        fn get_vertices_size(&self) -> usize {
            self.vertices.len()
        }

        fn get_residual_size(&self) -> usize {
            self.hessian.nrows()
        }

        fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
            self.jacobian.as_view()
        }

        fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
            self.jacobian.as_view()
        }

        fn try_get_jacobian(
            &self,
            _idx: usize,
        ) -> Result<DMatrixViewF64Dyn<'_>, crate::edges::edge::EdgeError> {
            Ok(self.jacobian.as_view())
        }

        fn get_hessian(&self) -> na::DMatrix<f64> {
            self.hessian.clone()
        }

        fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, crate::edges::edge::EdgeError> {
            Ok(self.hessian.clone())
        }

        fn is_linear_factor(&self) -> bool {
            true
        }

        fn is_linearized(&self) -> bool {
            true
        }
    }

    #[test]
    fn try_new_rejects_generic_linear_factor() {
        let mut g = Graph::default();
        let v0 = g
            .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), true))
            .unwrap();
        let factor = FakeLinearFactor {
            vertices: vec![v0.into()],
            hessian: na::DMatrix::identity(3, 3),
            jacobian: na::DMatrix::identity(3, 3),
        };
        g.insert_edge(EdgeId::<()>::from_raw(1), Box::new(factor))
            .unwrap();

        let Err(err) = SparseSolver::new(&mut g) else {
            panic!("expected unsupported-factor error")
        };
        assert_eq!(err, SparseSolverError::UnsupportedFactorKind { edge: 1 });
    }

    #[test]
    fn dogleg_solves_simple_se2_problem() {
        use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
        use crate::solvers::solver_traits::{Dogleg, DoglegOpts, SolverTraits};

        let mut graph = Graph::default();
        let v0 = graph
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
                false,
            ))
            .unwrap();
        let v1 = graph
            .add_vertex(SE2Vertex::new(
                TangentW::<SE2>::na_new([0.8, 0.2, 0.1]).eexp(),
                true,
            ))
            .unwrap();
        let measurement = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
        let info = <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity();
        graph
            .add_edge(BetweenSE2EdgeAnalytic::try_new(measurement, (v0, v1), info).unwrap())
            .unwrap();

        let chi_before = graph.chi2().unwrap();
        let mut solver = SparseSolver::new(&mut graph).unwrap();
        let result =
            <SparseSolver<'_> as SolverTraits<Dogleg>>::solve(&mut solver, DoglegOpts::default())
                .unwrap();
        let chi_after = graph.chi2().unwrap();

        assert!(chi_after < 1e-9, "chi_after={chi_after} result={result:?}");
        assert!(chi_after <= chi_before);
    }

    #[test]
    fn huber_kernel_downweights_outlier_end_to_end() {
        use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
        use crate::edges::unary_lie::UnarySE2EdgeAnalytic;
        use crate::edges::vertex_tuple::VertexSpec;
        use crate::kernels::huber::Huber;
        use crate::lie_types::lie::{LieTrait, TangentW};
        use crate::lie_types::se2::SE2;
        use crate::vertices::vertex::LieVertex;

        fn solve(use_huber: bool) -> f64 {
            let mut g = Graph::default();
            let x0 = g
                .add_vertex(LieVertex::<SE2>::new(
                    TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
                    true,
                ))
                .unwrap();
            let x1 = g
                .add_vertex(LieVertex::<SE2>::new(
                    TangentW::<SE2>::na_new([0.5, 0.0, 0.0]).eexp(),
                    true,
                ))
                .unwrap();
            g.add_edge(
                UnarySE2EdgeAnalytic::try_new_raw(
                    TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
                    [x0.into()],
                    <SE2 as LieTrait>::JacobianT::identity() * 100.0,
                )
                .unwrap(),
            )
            .unwrap();
            g.add_edge(
                BetweenSE2EdgeAnalytic::try_new_raw(
                    TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
                    [x0.into(), x1.into()],
                    <SE2 as LieTrait>::JacobianT::identity() * 100.0,
                )
                .unwrap(),
            )
            .unwrap();
            let mut outlier = BetweenSE2EdgeAnalytic::try_new_raw(
                TangentW::<SE2>::na_new([10.0, 0.0, 0.0]).eexp(),
                [x0.into(), x1.into()],
                <SE2 as LieTrait>::JacobianT::identity() * 100.0,
            )
            .unwrap();
            if use_huber {
                outlier.set_kernel(Some(std::sync::Arc::new(Huber::try_new(1.0).unwrap())));
            }
            g.add_edge(outlier).unwrap();
            let mut s = SparseSolver::new(&mut g).unwrap();
            <SparseSolver<'_> as crate::solvers::solver_traits::SolverTraits<
                crate::solvers::solver_traits::LM,
            >>::solve_default(&mut s)
            .unwrap();
            let v = g
                .vertex(x1)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<SE2>>()
                .unwrap();
            v.data().llog().as_inner()[0]
        }

        let t_l2 = solve(false);
        let t_huber = solve(true);
        assert!(
            t_huber < t_l2 - 0.5,
            "huber should downweight outlier: l2={t_l2} huber={t_huber}"
        );
        assert!(
            (t_huber - 1.0).abs() < 0.2,
            "huber should stay near inlier: {t_huber}"
        );
    }
}
