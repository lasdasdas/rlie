#![allow(clippy::many_single_char_names)]
use nalgebra as na;

use crate::edges::binary_lie_between::{JacobianTypes, VertexTypes};
use crate::edges::edge::{Autodiff, EdgeOf, TypedEdge, VertexTuple};
use crate::lie_types::lie::ManifoldW;
use crate::lie_types::matrix::SqMatrixTrait;
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::lie_types::se3::SE3;
use crate::na::types::OVectorf;
#[cfg(test)]
use crate::vertices::vertex::VertexTrait;
use crate::vertices::vertex::{LieVertex, VertexId};

#[derive(Clone, Copy, Debug, Default)]
pub struct RidiculousBetweenKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat = <SE3 as crate::lie_types::lie::LieTrait>::JacobianT;

/// A Between edge whose residual is an invented nonlinearity of the relative
/// pose error, with no hand-written Jacobian.
///
/// Its Jacobians are computed with forward-mode dual numbers through the
/// scalar-generic `SE3<Dual>` Lie implementation.
pub type RidiculousBetweenSE3Edge<Mode> = EdgeOf<
    ManifoldW<SE3>,
    InfoMat,
    2,
    JacobianTypes<SE3>,
    VertexTypes<SE3>,
    Mode,
    RidiculousBetweenKind,
>;

/// Autodiff instantiation of [`RidiculousBetweenSE3Edge`].
pub type RidiculousBetweenSE3EdgeAutodiff = RidiculousBetweenSE3Edge<Autodiff>;

/// The invented error function: each component is mixed with its neighbours
/// and a saturating cubic, so the analytic Jacobian would be a page of chain
/// rule for no reason. Written over any scalar, so the dual instantiation
/// differentiates it automatically.
fn ridiculous<S: LieScalar + RealLift + RealPart + 'static>(r: &OVectorf<S, 6>) -> OVectorf<S, 6> {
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
impl TypedEdge<(LieVertex<SE3>, LieVertex<SE3>)> for RidiculousBetweenSE3EdgeAutodiff {
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (xi, xj): &(ManifoldW<SE3<S>>, ManifoldW<SE3<S>>),
        _refs: &<(LieVertex<SE3>, LieVertex<SE3>) as VertexTuple>::RefTuple<'_>,
    ) -> OVectorf<S, 6> {
        let z = (*self.data()).map_scalar(S::from_f64);
        let error = (z.inverse() * (xi.inverse() * *xj)).llog();
        ridiculous(error.as_inner())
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
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
    use crate::lie_types::lie::TangentW;
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::{LM, SolverTraits};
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

        let mut edge = RidiculousBetweenSE3EdgeAutodiff::try_new(
            z,
            (VertexId::from_raw(0usize), VertexId::from_raw(1usize)),
            na::SMatrix::<f64, 6, 6>::identity(),
        )
        .unwrap();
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
                    edge.jacobians().0.as_inner()
                } else {
                    edge.jacobians().1.as_inner()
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

        let info = na::SMatrix::<f64, 6, 6>::identity();
        let mut graph = Graph::default();

        // Gauge pose fixed, the rest start from a perturbed guess.
        graph
            .insert_vertex_raw(
                VertexId::<()>::from_raw(0),
                Box::new(LieVertex::<SE3>::new(truths[0], false)),
            )
            .unwrap();
        for i in 1..n {
            let init = truths[i] * tangent([0.05, -0.02, 0.03, 0.02, 0.01, -0.02]);
            graph
                .insert_vertex_raw(
                    VertexId::<()>::from_raw(i),
                    Box::new(LieVertex::<SE3>::new(init, true)),
                )
                .unwrap();
        }
        for i in 1..n {
            let meas = truths[i - 1].inverse() * truths[i];
            graph
                .add_edge(
                    RidiculousBetweenSE3EdgeAutodiff::try_new(
                        meas,
                        (VertexId::from_raw(i - 1), VertexId::from_raw(i)),
                        info,
                    )
                    .unwrap(),
                )
                .unwrap();
        }

        let chi_before = graph.chi2().unwrap();
        let mut solver = SparseSolver::new(&mut graph).unwrap();
        let result = <SparseSolver as SolverTraits<LM>>::solve_default(&mut solver).unwrap();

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
    /// A single graph with both analytic (`BetweenSE3EdgeAnalytic`) and dual-autodiff
    /// (`RidiculousBetweenSE3EdgeAutodiff`) factors: the solver is f64 throughout,
    /// each edge picks its own linearization strategy via `ComputeJacobianTrait`.
    #[test]
    fn mixed_analytic_and_autodiff_edges_solve() {
        use crate::edges::binary_lie_between::BetweenSE3EdgeAnalytic;

        let n = 7;
        let mut truth = ManifoldW::<SE3>::identity();
        let mut truths = vec![truth];
        for _ in 1..n {
            truth *= tangent([0.2, -0.1, 0.3, 0.1, -0.05, 0.2]);
            truths.push(truth);
        }

        let info = na::SMatrix::<f64, 6, 6>::identity();
        let mut graph = Graph::default();
        graph
            .insert_vertex_raw(
                VertexId::<()>::from_raw(0),
                Box::new(LieVertex::<SE3>::new(truths[0], false)),
            )
            .unwrap();
        for i in 1..n {
            let init = truths[i] * tangent([0.05, -0.02, 0.03, 0.02, 0.01, -0.02]);
            graph
                .insert_vertex_raw(
                    VertexId::<()>::from_raw(i),
                    Box::new(LieVertex::<SE3>::new(init, true)),
                )
                .unwrap();
        }

        // Alternate analytic and autodiff odometry factors, plus an analytic
        // loop closure and an autodiff one.
        for i in 1..n {
            let meas = truths[i - 1].inverse() * truths[i];
            if i % 2 == 0 {
                graph
                    .add_edge(
                        BetweenSE3EdgeAnalytic::try_new(
                            meas,
                            (VertexId::from_raw(i - 1), VertexId::from_raw(i)),
                            info,
                        )
                        .unwrap(),
                    )
                    .unwrap();
            } else {
                graph
                    .add_edge(
                        RidiculousBetweenSE3EdgeAutodiff::try_new(
                            meas,
                            (VertexId::from_raw(i - 1), VertexId::from_raw(i)),
                            info,
                        )
                        .unwrap(),
                    )
                    .unwrap();
            }
        }
        let closure = truths[0].inverse() * truths[n - 1];
        graph
            .add_edge(
                BetweenSE3EdgeAnalytic::try_new(
                    closure,
                    (VertexId::from_raw(0usize), VertexId::from_raw(n - 1)),
                    info,
                )
                .unwrap(),
            )
            .unwrap();
        graph
            .add_edge(
                RidiculousBetweenSE3EdgeAutodiff::try_new(
                    closure,
                    (VertexId::from_raw(0usize), VertexId::from_raw(n - 1)),
                    info,
                )
                .unwrap(),
            )
            .unwrap();

        let chi_before = graph.chi2().unwrap();
        let mut solver = SparseSolver::new(&mut graph).unwrap();
        let result = <SparseSolver as SolverTraits<LM>>::solve_default(&mut solver).unwrap();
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
