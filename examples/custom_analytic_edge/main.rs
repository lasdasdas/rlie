//! Custom edge with analytic Jacobians defined outside the library.
//!
//! Implements `EdgeFormula` for the scalar-generic residual and
//! `AnalyticEdgeFormula` for the hand-written Jacobians, verifies the analytic
//! Jacobians against the autodiff instantiation, and solves a small pose graph
//! using the analytic edge.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::items_after_statements,
    clippy::many_single_char_names
)]

use nalgebra as na;
use rsophus::edges::binary_lie_between::{JacobianTypes, VertexTypes};
use rsophus::edges::edge::{
    Analytic, AnalyticEdgeFormula, Autodiff, ComputeJacobianTrait, EdgeFormula, FormulaEdge,
    VertexTuple,
};
use rsophus::lie_types::lie::{JacobianW, LieScalar, LieTrait, ManifoldW, TangentW};
use rsophus::lie_types::matrix::SqMatrixTrait;
use rsophus::lie_types::scalar::{RealLift, RealPart};
use rsophus::lie_types::se3::SE3;
use rsophus::na::types::OVectorf;
use rsophus::solvers::graph::Graph;
use rsophus::solvers::solver_traits::{LM, SolverTraits};
use rsophus::solvers::sparse_solver::SparseSolver;
use rsophus::vertices::vertex::{LieVertex, VertexId};

#[derive(Clone, Copy, Debug, Default)]
pub struct CubicBetweenFormula;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat = <SE3 as LieTrait>::JacobianT;

/// Between edge applying `e_i + 0.2 * e_i^3` to each relative-pose residual
/// component.
pub type CubicBetweenEdge<Mode> = FormulaEdge<
    ManifoldW<SE3>,
    InfoMat,
    2,
    JacobianTypes<SE3>,
    VertexTypes<SE3>,
    Mode,
    CubicBetweenFormula,
>;

/// Analytic variant of [`CubicBetweenEdge`].
pub type CubicBetweenEdgeAnalytic = CubicBetweenEdge<Analytic>;

/// Autodiff variant of [`CubicBetweenEdge`].
pub type CubicBetweenEdgeAutodiff = CubicBetweenEdge<Autodiff>;

fn cubic<S: LieScalar + RealLift + RealPart + 'static>(e: &OVectorf<S, 6>) -> OVectorf<S, 6> {
    OVectorf::<S, 6>::from_fn(|i, _| {
        let x = e[i];
        x + S::from_f64(0.2) * x * x * x
    })
}

impl EdgeFormula<ManifoldW<SE3>, VertexTypes<SE3>> for CubicBetweenFormula {
    type Residual<S: LieScalar + RealLift + RealPart + 'static> = OVectorf<S, 6>;

    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        measurement: &ManifoldW<SE3>,
        (xi, xj): &(ManifoldW<SE3<S>>, ManifoldW<SE3<S>>),
        _refs: &<(LieVertex<SE3>, LieVertex<SE3>) as VertexTuple>::RefTuple<'_>,
    ) -> Self::Residual<S> {
        let z_inv = (*measurement).inverse().map_scalar(S::from_f64);
        let error = (z_inv * (xi.inverse() * *xj)).llog();
        cubic(error.as_inner())
    }
}

impl AnalyticEdgeFormula<ManifoldW<SE3>, VertexTypes<SE3>, JacobianTypes<SE3>>
    for CubicBetweenFormula
{
    fn compute_jacobians(
        measurement: &ManifoldW<SE3>,
        (xi, xj): &(ManifoldW<SE3>, ManifoldW<SE3>),
        _refs: &<(LieVertex<SE3>, LieVertex<SE3>) as VertexTuple>::RefTuple<'_>,
    ) -> JacobianTypes<SE3> {
        let z_inv = measurement.inverse();
        let m = z_inv * (xi.inverse() * *xj);
        let error = m.llog();
        let jl_inv = error.left_jacobian_inv();

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let j0 = -(jl_inv * z_inv.adjoint());
        let j1 = jl_inv * m.adjoint();

        // d/de_i (e_i + 0.2 * e_i^3) = 1 + 0.6 * e_i^2, diagonal.
        let mut d = na::Matrix6::<f64>::zeros();
        for i in 0..6 {
            let e = error.as_inner()[i];
            d[(i, i)] = (0.6 * e).mul_add(e, 1.0);
        }

        (
            JacobianW::<SE3>::new(d * j0.as_inner()),
            JacobianW::<SE3>::new(d * j1.as_inner()),
        )
    }
}

fn tangent(v: [f64; 6]) -> ManifoldW<SE3> {
    TangentW::<SE3>::na_new(v).eexp()
}

fn analytic_matches_autodiff() {
    let z = tangent([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]);
    let xi = tangent([0.5, 0.1, -0.2, 0.03, -0.02, 0.05]);
    let xj = tangent([0.2, -0.1, 0.4, -0.01, 0.04, 0.02]);
    let info = na::SMatrix::<f64, 6, 6>::identity();

    let mut analytic = CubicBetweenEdgeAnalytic::try_new(
        z,
        (VertexId::from_raw(0usize), VertexId::from_raw(1usize)),
        info,
    )
    .unwrap();
    let mut autodiff = CubicBetweenEdgeAutodiff::try_new(
        z,
        (VertexId::from_raw(0usize), VertexId::from_raw(1usize)),
        info,
    )
    .unwrap();

    let v0 = LieVertex::<SE3>::new(xi, true);
    let v1 = LieVertex::<SE3>::new(xj, true);
    analytic.compute_jacobians(&[&v0, &v1]);
    autodiff.compute_jacobians(&[&v0, &v1]);

    for slot in 0..2 {
        let a = analytic.jacobians();
        let b = autodiff.jacobians();
        let (a, b) = if slot == 0 {
            (a.0.as_inner(), b.0.as_inner())
        } else {
            (a.1.as_inner(), b.1.as_inner())
        };
        for row in 0..6 {
            for col in 0..6 {
                assert!(
                    (a[(row, col)] - b[(row, col)]).abs() < 1e-6,
                    "slot {slot} [{row},{col}]: analytic {} vs autodiff {}",
                    a[(row, col)],
                    b[(row, col)]
                );
            }
        }
    }
    println!("analytic_matches_autodiff: ok");
}

fn analytic_edge_solves() {
    let n = 6;
    let mut truth = ManifoldW::<SE3>::identity();
    let mut truths = vec![truth];
    for _ in 1..n {
        truth *= tangent([0.2, -0.1, 0.3, 0.1, -0.05, 0.2]);
        truths.push(truth);
    }

    let info = na::SMatrix::<f64, 6, 6>::identity();
    let mut graph = Graph::default();
    let mut ids = Vec::with_capacity(n);
    ids.push(
        graph
            .add_vertex(LieVertex::<SE3>::new(truths[0], false))
            .unwrap(),
    );
    for i in 1..n {
        let init = truths[i] * tangent([0.05, -0.02, 0.03, 0.02, 0.01, -0.02]);
        ids.push(graph.add_vertex(LieVertex::<SE3>::new(init, true)).unwrap());
    }
    for i in 1..n {
        let meas = truths[i - 1].inverse() * truths[i];
        graph
            .add_edge(CubicBetweenEdgeAnalytic::try_new(meas, (ids[i - 1], ids[i]), info).unwrap())
            .unwrap();
    }

    let chi_before = graph.chi2().unwrap();
    let mut solver = SparseSolver::new(&mut graph).unwrap();
    let result = <SparseSolver as SolverTraits<LM>>::solve_default(&mut solver).unwrap();
    println!(
        "analytic_edge_solves: chi2 {chi_before:.3e} -> {:.3e} ({:?})",
        result.chi, result.stop_reason
    );
    assert!(
        result.chi < 1e-6,
        "solver did not converge: chi2 {chi_before:.3e} -> {:.3e} ({:?})",
        result.chi,
        result.stop_reason
    );
}

fn main() {
    analytic_matches_autodiff();
    analytic_edge_solves();
}
