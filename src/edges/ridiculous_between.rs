#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, DualAutodiffMarker, EdgeEvaluateTrait};
use crate::lie_types::lie::{JacobianW, ManifoldW, Residual, SqMatrixTrait, TangentW, ToDMatrix};
use crate::lie_types::scalar::LieScalar;
use crate::lie_types::se3::SE3;
use crate::na::types::OVectorf;
use crate::utils::{VertexCastError, try_downcast_vertex};
use crate::vertices::vertex::{LieVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct RidiculousBetweenTag;
pub type RidiculousBetweenMarker = DualAutodiffMarker<SE3, RidiculousBetweenTag>;

/// A Between edge whose residual is an invented nonlinearity of the relative
/// pose error, with no hand-written Jacobian: it is computed with forward-mode
/// dual numbers through the scalar-generic `SE3<Dual>` Lie implementation.
pub type RidiculousSE3BetweenEdge = BaseEdge<
    ManifoldW<SE3>,
    JacobianW<SE3>,
    2,
    (JacobianW<SE3>, JacobianW<SE3>),
    DualAutodiffMarker<SE3>,
>;

/// The invented error function: each component is mixed with its neighbours
/// and a saturating cubic, so the analytic Jacobian would be a page of chain
/// rule for no reason. Written over any scalar, so the dual instantiation
/// differentiates it automatically.
fn ridiculous<S: LieScalar>(r: &OVectorf<S, 6>) -> OVectorf<S, 6> {
    OVectorf::<S, 6>::from_fn(|i, _| {
        let a = r[i];
        let b = r[(i + 1) % 6];
        let c = r[(i + 2) % 6];
        a + S::from_f64(0.3) * b.sin() * c.cos()
            + S::from_f64(0.05) * a * a * a / (S::one() + a * a)
    })
}

/// One residual formula for the whole family: the f64 instantiation feeds the
/// solver, the dual one gives the Jacobian.
impl Residual<SE3> for RidiculousSE3BetweenEdge {
    fn residual<S: LieScalar>(&self, vs: &[ManifoldW<SE3<S>>]) -> TangentW<SE3<S>> {
        let z = ManifoldW::<SE3<S>>::new(self.data.as_inner().map(S::from_f64));
        let error = (z.inverse() * (vs[0].inverse() * vs[1])).llog();
        TangentW::<SE3<S>>::new(ridiculous(error.as_inner()))
    }
}

impl RidiculousSE3BetweenEdge {
    fn vertices<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a LieVertex<SE3>, &'a LieVertex<SE3>), VertexCastError> {
        Ok((
            try_downcast_vertex::<LieVertex<SE3>>(v[0].as_any())?,
            try_downcast_vertex::<LieVertex<SE3>>(v[1].as_any())?,
        ))
    }
}

impl EdgeEvaluateTrait for RidiculousSE3BetweenEdge {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let (v1, v2) = Self::vertices(v).unwrap_or_else(|e| panic!("{e}"));
        self.residual::<f64>(&[v1.data, v2.data]).to_dv()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::edge::ComputeJacobianTrait;
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::{FactorGraph, LM, SolverTraits};
    use crate::solvers::sparse_solver::SparseSolver;

    fn tangent(v: [f64; 6]) -> ManifoldW<SE3> {
        TangentW::<SE3>::na_new(v).eexp()
    }

    /// The dual Jacobian must match central finite differences of the residual.
    #[test]
    fn autodiff_matches_finite_differences() {
        let z = tangent([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]);
        let xi = tangent([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]);
        let xj = tangent([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]);

        let mut edge = RidiculousSE3BetweenEdge::new(z, [0, 1], JacobianW::<SE3>::identity());
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);
        edge.compute_jacobians(&[&v0, &v1]);

        let h = 1e-6;
        for k in 0..6 {
            let mut d = OVectorf::<f64, 6>::zeros();
            d[k] = h;

            for which in 0..2 {
                let (xp, xm) = if which == 0 {
                    (
                        LieVertex::<SE3>::new(xi * TangentW::<SE3>::new(d).eexp(), true),
                        LieVertex::<SE3>::new(xi * TangentW::<SE3>::new(-d).eexp(), true),
                    )
                } else {
                    (
                        LieVertex::<SE3>::new(xj * TangentW::<SE3>::new(d).eexp(), true),
                        LieVertex::<SE3>::new(xj * TangentW::<SE3>::new(-d).eexp(), true),
                    )
                };
                let (refs_p, refs_m): (Vec<&dyn VertexTrait>, Vec<&dyn VertexTrait>) = if which == 0
                {
                    (vec![&xp, &v1], vec![&xm, &v1])
                } else {
                    (vec![&v0, &xp], vec![&v0, &xm])
                };
                let rp = edge.get_residual(&refs_p);
                let rm = edge.get_residual(&refs_m);
                let fd = (rp - rm) / (2.0 * h);

                let j = if which == 0 {
                    edge.jacobians.0.as_inner()
                } else {
                    edge.jacobians.1.as_inner()
                };
                for row in 0..6 {
                    assert!(
                        (j[(row, k)] - fd[row]).abs() < 1e-6,
                        "vertex {which} [{row},{k}]: dual {} vs fd {}",
                        j[(row, k)],
                        fd[row]
                    );
                }
            }
        }
    }

    /// The solver runs in f64 (vertices, residuals, information) while the
    /// edge linearizes in dual: a mixed-precision pose graph that must
    /// converge to the planted trajectory.
    #[test]
    fn ridiculous_edge_solves() {
        let n = 6;
        let mut truth = ManifoldW::<SE3>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            truth *= tangent([0.2, -0.1, 0.3, 0.1, -0.05, 0.2]);
            truths.push(truth);
        }

        let info = JacobianW::<SE3>::identity();
        let mut graph = Graph::default();

        // Gauge pose fixed, the rest start from a perturbed guess.
        graph.add_vertex_i(0, Box::new(LieVertex::<SE3>::new(truths[0], false)));
        for i in 1..n {
            let init = truths[i] * tangent([0.05, -0.02, 0.03, 0.02, 0.01, -0.02]);
            graph.add_vertex_i(i, Box::new(LieVertex::<SE3>::new(init, true)));
        }
        for i in 1..n {
            let meas = truths[i - 1].inverse() * truths[i];
            graph.add_edge(RidiculousSE3BetweenEdge::new(meas, [i - 1, i], info));
        }

        let chi_before = graph.get_chi2();
        let mut solver = SparseSolver::new(&mut graph);
        let result = <SparseSolver as SolverTraits<LM>>::solve_default(&mut solver);

        println!(
            "ridiculous_edge_solves: chi2 {chi_before:.3e} -> {:.3e} ({:?})",
            result.chi, result.stop_reason
        );

        assert!(
            result.chi < 1e-6,
            "solver did not converge: chi2 {chi_before:.3e} -> {:.3e} ({:?})",
            result.chi,
            result.stop_reason
        );
    }
    /// A single graph with both analytic (`EdgeSE3SE3`) and dual-autodiff
    /// (`RidiculousSE3BetweenEdge`) factors: the solver is f64 throughout,
    /// each edge picks its own linearization strategy via ComputeJacobianTrait.
    #[test]
    fn mixed_analytic_and_autodiff_edges_solve() {
        use crate::edges::binary_lie_between::EdgeSE3SE3;

        let n = 7;
        let mut truth = ManifoldW::<SE3>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            truth *= tangent([0.2, -0.1, 0.3, 0.1, -0.05, 0.2]);
            truths.push(truth);
        }

        let info = JacobianW::<SE3>::identity();
        let mut graph = Graph::default();
        graph.add_vertex_i(0, Box::new(LieVertex::<SE3>::new(truths[0], false)));
        for i in 1..n {
            let init = truths[i] * tangent([0.05, -0.02, 0.03, 0.02, 0.01, -0.02]);
            graph.add_vertex_i(i, Box::new(LieVertex::<SE3>::new(init, true)));
        }

        // Alternate analytic and autodiff odometry factors, plus an analytic
        // loop closure and an autodiff one.
        for i in 1..n {
            let meas = truths[i - 1].inverse() * truths[i];
            if i % 2 == 0 {
                graph.add_edge(EdgeSE3SE3::new(meas, [i - 1, i], info));
            } else {
                graph.add_edge(RidiculousSE3BetweenEdge::new(meas, [i - 1, i], info));
            }
        }
        let closure = truths[0].inverse() * truths[n - 1];
        graph.add_edge(EdgeSE3SE3::new(closure, [0, n - 1], info));
        graph.add_edge(RidiculousSE3BetweenEdge::new(closure, [0, n - 1], info));

        let chi_before = graph.get_chi2();
        let mut solver = SparseSolver::new(&mut graph);
        let result = <SparseSolver as SolverTraits<LM>>::solve_default(&mut solver);
        println!(
            "mixed_analytic_and_autodiff_edges_solve: chi2 {chi_before:.3e} -> {:.3e} ({:?})",
            result.chi, result.stop_reason
        );
        assert!(
            result.chi < 1e-6,
            "mixed graph did not converge: {chi_before:.3e} -> {:.3e} ({:?})",
            result.chi,
            result.stop_reason
        );
    }
}

crate::impl_box_copy_edge!(RidiculousSE3BetweenEdge);
