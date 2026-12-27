#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::similar_names, clippy::pedantic, clippy::redundant_pub_crate)]

use crate::solvers::graph::{Graph, GraphError};
use crate::solvers::solver_traits::{
    GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason, chi2_decrease_below,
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
    /// A Jacobian block does not fit in the graph's vertex layout.
    Topology {
        edge: usize,
        slot: usize,
        vertex: usize,
        offset: usize,
        dof: usize,
        vertex_acc: usize,
    },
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
    assembler: Option<SparseAssembler>,
    ordering: Ordering,
}

impl<'a> SparseSolver<'a> {
    pub const fn new(base: &'a mut Graph) -> Self {
        Self::with_ordering(base, Ordering::Metis)
    }

    /// Solver for 2-D data: AMD orders these graphs better than METIS.
    pub const fn new_2d(base: &'a mut Graph) -> Self {
        Self::with_ordering(base, Ordering::Amd)
    }

    const fn with_ordering(base: &'a mut Graph, ordering: Ordering) -> Self {
        Self {
            base,
            assembler: None,
            ordering,
        }
    }

    /// Fallible constructor that validates graph structure and rejects linear
    /// factors, which this solver cannot assemble.
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if the graph is structurally invalid or
    /// contains a linear factor.
    pub fn try_new(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::try_with_ordering(base, Ordering::Metis)
    }

    /// Fallible 2-D constructor (`AMD` ordering).
    ///
    /// # Errors
    ///
    /// Returns [`SparseSolverError`] if graph validation fails.
    pub fn try_new_2d(base: &'a mut Graph) -> Result<Self, SparseSolverError> {
        Self::try_with_ordering(base, Ordering::Amd)
    }

    fn try_with_ordering(
        base: &'a mut Graph,
        ordering: Ordering,
    ) -> Result<Self, SparseSolverError> {
        Self::validate_graph(base)?;
        Ok(Self::with_ordering(base, ordering))
    }

    fn validate_graph(base: &Graph) -> Result<(), SparseSolverError> {
        base.validate()?;
        for edge_id in base.factor_ids() {
            let Some(edge) = base.factor(edge_id) else {
                continue;
            };
            if edge.is_linear_factor() {
                return Err(SparseSolverError::UnsupportedFactorKind { edge: edge_id });
            }
        }
        Ok(())
    }

    fn build_ws(&mut self) {
        self.assembler = Some(
            SparseAssembler::try_new(self.base, self.ordering)
                .unwrap_or_else(|err| crate::utils::fatal(format!("build_ws: {err}"))),
        );
    }

    pub const fn graph(&self) -> &Graph {
        self.base
    }

    pub const fn graph_mut(&mut self) -> &mut Graph {
        self.base
    }
}

impl SolverTraits<GN> for SparseSolver<'_> {
    fn solve(&mut self, opts: GNOpts) -> SolveResult {
        let gn = opts;

        let mut t = SillyTimer::new("gn_setup");
        self.build_ws();
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.get_chi2();

        for _ in 0..gn.max_iter {
            let max_abs_gradient = {
                let assembler = self.assembler.as_mut().expect("workspace must be built");
                assembler.reset();
                assembler.linearize(self.base);
                assembler.max_abs_gradient()
            };

            if max_abs_gradient < gn.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            let delta = {
                let assembler = self.assembler.as_mut().expect("workspace must be built");
                assembler.pin_fixed_vertices(self.base);
                assembler.solve()
            };

            self.base.update_delta(&delta);
            let new_chi2 = self.base.get_chi2();

            if new_chi2 < curr_chi2 {
                if curr_chi2 - new_chi2 < gn.chi2_tol {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }
                curr_chi2 = new_chi2;
            } else {
                self.base.update_delta(&-delta);
                break;
            }
        }

        SolveResult {
            chi: curr_chi2,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraits<LM> for SparseSolver<'_> {
    fn solve(&mut self, opts: LMOpts) -> SolveResult {
        let lm = opts;
        let mut lambda = lm.lambda_init;
        let lambda_factor = lm.lambda_factor;

        let mut t = SillyTimer::new("gn_setup");
        self.build_ws();
        t.now_and_reset("build_ws");
        let mut curr_chi2 = self.base.get_chi2();

        for _ in 0..lm.max_iter {
            let max_abs_gradient = {
                let assembler = self.assembler.as_mut().expect("workspace must be built");
                assembler.reset();
                assembler.linearize(self.base);
                assembler.max_abs_gradient()
            };

            if max_abs_gradient < lm.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            let delta = {
                let assembler = self.assembler.as_mut().expect("workspace must be built");
                assembler.add_damping(lambda);
                assembler.solve()
            };

            self.base.update_delta(&delta);
            let new_chi2 = self.base.get_chi2();

            if new_chi2 < curr_chi2 {
                lambda = (lambda / lambda_factor).max(lm.lambda_min);

                if delta.amax() < lm.step_tol
                    || chi2_decrease_below(curr_chi2, new_chi2, lm.chi2_tol)
                {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }

                curr_chi2 = new_chi2;
            } else if chi2_decrease_below(curr_chi2, new_chi2, lm.chi2_tol) {
                // Rejected, but only by rounding: this is the numerical minimum.
                return SolveResult {
                    chi: curr_chi2,
                    err: self.base.get_residual().norm(),
                    stop_reason: StopReason::ChiThresh,
                };
            } else {
                self.base.update_delta(&-delta);
                lambda *= lambda_factor;
                if lambda > lm.lambda_max {
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.base.get_residual().norm(),
                        stop_reason: StopReason::MaxLambda,
                    };
                }
            }
        }

        SolveResult {
            chi: curr_chi2,
            err: self.base.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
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
        let edge = BetweenSE2EdgeAnalytic::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as LieTrait>::JacobianT::identity(),
        );
        g.insert_edge_unchecked(0, Box::new(edge));
        let err = match SparseSolver::try_new(&mut g) {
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

        fn get_hessian(&self) -> na::DMatrix<f64> {
            self.hessian.clone()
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
        g.add_edge_i(1, Box::new(factor)).unwrap();

        let err = match SparseSolver::try_new(&mut g) {
            Ok(_) => panic!("expected unsupported-factor error"),
            Err(err) => err,
        };
        assert_eq!(err, SparseSolverError::UnsupportedFactorKind { edge: 1 });
    }
}
