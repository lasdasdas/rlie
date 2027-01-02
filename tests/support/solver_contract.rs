#![allow(dead_code)]

use super::solver_contract_scope::rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
use super::solver_contract_scope::rlie::kernels::huber::Huber;
use super::solver_contract_scope::rlie::lie_types::groups::se2::SE2;
use super::solver_contract_scope::rlie::lie_types::lie::{LieTrait, ManifoldW, TangentW};
use super::solver_contract_scope::rlie::lie_types::matrix::SqMatrixTrait;
use super::solver_contract_scope::rlie::solvers::graph::Graph;
use super::solver_contract_scope::rlie::solvers::solver_traits::{
    Dogleg, DoglegOpts, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use super::solver_contract_scope::rlie::vertices::vertex::{LieVertex, SE2Vertex, VertexId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolverKind {
    Gn,
    Lm,
    Dogleg,
}

pub const ALL_SOLVER_KINDS: [SolverKind; 3] = [SolverKind::Gn, SolverKind::Lm, SolverKind::Dogleg];

pub fn solve_with_kind<S, E>(
    solver: &mut S,
    kind: SolverKind,
    gn: GNOpts,
    lm: LMOpts,
    dogleg: DoglegOpts,
) -> Result<SolveResult, E>
where
    S: SolverTraits<GN, Error = E> + SolverTraits<LM, Error = E> + SolverTraits<Dogleg, Error = E>,
{
    match kind {
        SolverKind::Gn => <S as SolverTraits<GN>>::solve(solver, gn),
        SolverKind::Lm => <S as SolverTraits<LM>>::solve(solver, lm),
        SolverKind::Dogleg => <S as SolverTraits<Dogleg>>::solve(solver, dogleg),
    }
}

pub fn assert_result_matches_graph(graph: &Graph, res: &SolveResult) {
    let chi = graph.chi2().unwrap();
    assert!(
        (res.chi - chi).abs() <= 1e-9,
        "result chi {} vs graph chi {chi}",
        res.chi
    );
    assert!(res.err.is_finite(), "result err is not finite: {}", res.err);
    assert!(res.err >= 0.0, "result err is negative: {}", res.err);
}

pub fn assert_stop_reason_valid(reason: StopReason) {
    assert!(matches!(
        reason,
        StopReason::IterReached
            | StopReason::GradientThresh
            | StopReason::MaxLambda
            | StopReason::ChiThresh
            | StopReason::StepThresh
            | StopReason::NoImprovement
            | StopReason::TrustRegionTooSmall
    ));
}

pub fn build_se2_robust_outlier_graph() -> Graph {
    let mut g = Graph::default();
    let v0 = g
        .add_vertex(SE2Vertex::new(ManifoldW::<SE2>::identity(), false))
        .unwrap();
    let v1 = g
        .add_vertex(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.8, 0.2, 0.1]).eexp(),
            true,
        ))
        .unwrap();
    let v2 = g
        .add_vertex(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([1.9, -0.1, 0.2]).eexp(),
            true,
        ))
        .unwrap();
    let info = <SE2 as LieTrait>::JacobianT::identity();
    let mut e1 = BetweenSE2EdgeAnalytic::try_new_raw(
        TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
        [v0.as_usize(), v1.as_usize()],
        info,
    )
    .unwrap();
    e1.set_kernel(Some(std::sync::Arc::new(Huber::try_new(0.5).unwrap())));
    g.add_edge(e1).unwrap();
    g.add_edge(
        BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
            [v1.as_usize(), v2.as_usize()],
            info,
        )
        .unwrap(),
    )
    .unwrap();
    g
}

pub fn build_se2_fixed_gauge_graph() -> Graph {
    let mut g = Graph::default();
    let mut truth = Vec::new();
    let mut p = ManifoldW::<SE2>::identity();
    for i in 0..4 {
        if i > 0 {
            p *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
        }
        truth.push(p);
    }
    for (i, &t) in truth.iter().enumerate() {
        let fixed = i == 0;
        let init = if i == 3 {
            t * TangentW::<SE2>::na_new([0.3, -0.2, 0.1]).eexp()
        } else {
            t
        };
        g.insert_vertex(
            VertexId::<()>::from_raw(i),
            Box::new(LieVertex::<SE2>::new(init, !fixed)),
        )
        .unwrap();
    }
    let info = <SE2 as LieTrait>::JacobianT::identity();
    for i in 1..4 {
        let meas = truth[i - 1].inverse() * truth[i];
        g.add_edge(BetweenSE2EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
            .unwrap();
    }
    g
}
