#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic, clippy::redundant_pub_crate)]

use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use crate::solvers::sparse::assembly::SparseAssembler;
use crate::solvers::sparse::workspace::Ordering;
use crate::utils::SillyTimer;

/// Error raised while validating or building a [`SparseSolver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseSolverError {
    /// Graph structure is invalid (missing/mistyped/duplicate/arity mismatch).
    Graph(GraphError),
    /// `SparseSolver` can only assemble ordinary nonlinear factors, not linear
    /// factors that carry already-linearized information.
    UnsupportedFactorKind { edge: usize },
    /// An edge references a vertex that has no entry in the graph vertex map.
    MissingVertexMap {
        edge: usize,
        slot: usize,
        vertex: usize,
    },
    /// A factor id referenced by graph layout was missing.
    MissingFactor { edge: usize },
    /// A Jacobian block does not fit in the graph's vertex layout.
    Topology {
        edge: usize,
        slot: usize,
        vertex: usize,
        offset: usize,
        dof: usize,
        vertex_acc: usize,
    },
    /// An edge failed structural/state validation during evaluation.
    EdgeEvaluation {
        edge: usize,
        source: crate::edges::edge::EdgeError,
    },
    /// Internal solver/workspace invariant was violated.
    Invariant { message: String },
}

impl std::fmt::Display for SparseSolverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Graph(err) => write!(f, "invalid graph: {err}"),
            Self::UnsupportedFactorKind { edge } => write!(
                f,
                "edge {edge} is a linear factor: solve the graph with BayesSolver instead"
            ),
            Self::MissingVertexMap { edge, slot, vertex } => write!(
                f,
                "edge {edge} vertex slot {slot} references vertex {vertex}, which is missing from the vertex map"
            ),
            Self::MissingFactor { edge } => write!(f, "factor id {edge} is missing from graph"),
            Self::Topology {
                edge,
                slot,
                vertex,
                offset,
                dof,
                vertex_acc,
            } => write!(
                f,
                "edge {edge} vertex slot {slot} (id {vertex}) has offset {offset} and dof {dof}, which exceeds graph vertex layout size {vertex_acc}"
            ),
            Self::EdgeEvaluation { edge, source } => {
                write!(f, "edge {edge} evaluation failed: {source}")
            }
            Self::Invariant { message } => {
                write!(f, "sparse solver invariant violated: {message}")
            }
        }
    }
}

impl std::error::Error for SparseSolverError {}

impl From<GraphError> for SparseSolverError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}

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

    fn with_ordering(base: &'a mut Graph, ordering: Ordering) -> Result<Self, SparseSolverError> {
        base.validate()?;
        for edge_id in base.factor_ids() {
            let Some(edge) = base.factor(edge_id) else {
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
        let gn = opts.sanitized();
        let generation = self.base.generation();
        let lm = LMOpts {
            max_iter: gn.max_iter,
            chi2_tol: gn.chi2_tol,
            grad_tol: gn.grad_tol,
            ..LMOpts::default()
        };

        let mut t = SillyTimer::new("gn_setup");
        let mut assembler = SparseAssembler::try_new(self.base, self.ordering)?;
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.chi2()?;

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
            let saved = self.base.snapshot();
            self.base.update_delta(&delta);
            let new_chi2 = self.base.chi2()?;
            match crate::solvers::lm_policy::decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.amax()),
                0.0,
                &lm,
                true,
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
                    self.base.restore(&saved);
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

        debug_assert_eq!(
            generation,
            self.base.generation(),
            "graph topology changed during solve"
        );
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
        let lm = opts.sanitized();
        let generation = self.base.generation();
        let mut lambda = lm.lambda_init.max(lm.lambda_min);

        let mut t = SillyTimer::new("gn_setup");
        let mut assembler = SparseAssembler::try_new(self.base, self.ordering)?;
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.chi2()?;

        for _ in 0..lm.max_iter {
            let max_abs_gradient = assembler.linearize(self.base)?;
            if crate::solvers::lm_policy::gradient_converged(max_abs_gradient, lm.grad_tol) {
                return Ok(SolveResult {
                    chi: curr_chi2,
                    err: self.base.residual()?.norm(),
                    stop_reason: StopReason::GradientThresh,
                });
            }

            let delta = assembler.solve(self.base, Some(lambda))?;
            let saved = self.base.snapshot();
            self.base.update_delta(&delta);
            let new_chi2 = self.base.chi2()?;
            match crate::solvers::lm_policy::decide_lm_step(
                curr_chi2,
                new_chi2,
                Some(delta.amax()),
                lambda,
                &lm,
                false,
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
                    self.base.restore(&saved);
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

        debug_assert_eq!(
            generation,
            self.base.generation(),
            "graph topology changed during solve"
        );
        Ok(SolveResult {
            chi: curr_chi2,
            err: self.base.residual()?.norm(),
            stop_reason: StopReason::IterReached,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait};
    use crate::lie_types::se2::SE2;
    use crate::vertices::vertex::{SE2Vertex, VertexTrait};
    use nalgebra as na;

    #[test]
    fn try_new_rejects_missing_vertex() {
        let mut g = Graph::default();
        let edge = BetweenSE2EdgeAnalytic::try_new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        g.insert_edge_unchecked(0, Box::new(edge));
        let err = match SparseSolver::new(&mut g) {
            Ok(_) => panic!("expected missing-vertex error"),
            Err(err) => err,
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
    }

    impl ComputeJacobianTrait for FakeLinearFactor {
        fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {}
    }

    impl EdgeTraitBase for FakeLinearFactor {
        fn get_vertices(&self) -> Vec<usize> {
            self.vertices.clone()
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
            vertices: vec![v0],
            hessian: na::DMatrix::identity(3, 3),
            jacobian: na::DMatrix::identity(3, 3),
        };
        g.insert_edge(1, Box::new(factor)).unwrap();

        let err = match SparseSolver::new(&mut g) {
            Ok(_) => panic!("expected unsupported-factor error"),
            Err(err) => err,
        };
        assert_eq!(err, SparseSolverError::UnsupportedFactorKind { edge: 1 });
    }
}
