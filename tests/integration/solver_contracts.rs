use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::lie::ManifoldW;
use rlie::lie_types::matrix::ToDMatrix;
use rlie::solvers::bayes_solver::BayesSolver;
use rlie::solvers::graph::Graph;
use rlie::solvers::solver_traits::{
    DoglegOpts, GN, GNOpts, LM, LMOpts, SolveResult, SolverTraits, StopReason,
};
use rlie::solvers::sparse_solver::SparseSolver;
use rlie::vertices::vertex::LieVertex;

mod se2_chain_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, solvers, vertices};
    }
}
mod se3_chain_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, solvers, vertices};
    }
}
mod solver_contract_scope {
    pub mod rlie {
        pub use ::rlie::{edges, kernels, lie_types, solvers, vertices};
    }
}

#[path = "../support/se2_chain.rs"]
mod se2_chain;
#[path = "../support/se3_chain.rs"]
mod se3_chain;
#[path = "../support/solver_contract.rs"]
mod solver_contract;

fn gn_opts(max_iter: usize) -> GNOpts {
    GNOpts {
        max_iter,
        ..GNOpts::default()
    }
}

fn lm_opts(max_iter: usize) -> LMOpts {
    LMOpts {
        max_iter,
        ..LMOpts::default()
    }
}

fn dogleg_opts(max_iter: usize) -> DoglegOpts {
    DoglegOpts {
        max_iter,
        ..DoglegOpts::default()
    }
}

fn assert_non_increase(before: f64, after: f64) {
    assert!(
        after <= before + 1e-9,
        "chi2 increased: before={before} after={after}"
    );
}

fn run_sparse_kind(
    graph: &mut Graph,
    kind: solver_contract::SolverKind,
    max_iter: usize,
) -> SolveResult {
    let mut solver = SparseSolver::new(graph).unwrap();
    solver_contract::solve_with_kind::<SparseSolver<'_>, _>(
        &mut solver,
        kind,
        gn_opts(max_iter),
        lm_opts(max_iter),
        dogleg_opts(max_iter),
    )
    .unwrap()
}

fn run_bayes_kind(
    graph: &mut Graph,
    kind: solver_contract::SolverKind,
    max_iter: usize,
) -> SolveResult {
    let mut solver = BayesSolver::new(graph).unwrap();
    solver_contract::solve_with_kind::<BayesSolver<'_>, _>(
        &mut solver,
        kind,
        gn_opts(max_iter),
        lm_opts(max_iter),
        dogleg_opts(max_iter),
    )
    .unwrap()
}

fn check_backend_matrix<F>(name: &str, mut run: F)
where
    F: FnMut(&mut Graph, solver_contract::SolverKind, usize) -> SolveResult,
{
    for kind in solver_contract::ALL_SOLVER_KINDS {
        for (problem_name, mut graph, tol) in [
            ("se2", se2_chain::build_se2_problem(), 1e-6),
            ("se3", se3_chain::build_se3_problem(), 1e-5),
        ] {
            let initial = graph.chi2().unwrap();
            let res = run(&mut graph, kind, 30);
            let final_chi = graph.chi2().unwrap();
            eprintln!("{name} {problem_name} {kind:?} => {res:?} final_chi={final_chi}");
            solver_contract::assert_result_matches_graph(&graph, &res);
            assert_stop_reason_valid(res.stop_reason);
            assert!(res.chi.is_finite() && res.err.is_finite());
            assert_non_increase(initial, final_chi);
            assert!(
                final_chi < tol,
                "{name} {problem_name} {kind:?} did not converge: chi2={final_chi}"
            );
        }
    }
}

fn assert_stop_reason_valid(reason: StopReason) {
    solver_contract::assert_stop_reason_valid(reason);
}

#[test]
fn sparse_solver_matrix_contract() {
    check_backend_matrix("sparse", run_sparse_kind);
}

#[test]
fn bayes_solver_matrix_contract() {
    check_backend_matrix("bayes", run_bayes_kind);
}

type SolverSession<'a> = Box<dyn RepeatedSolver + 'a>;

trait RepeatedSolver {
    fn run_lm(&mut self, max_iter: usize) -> SolveResult;
    fn graph(&self) -> &Graph;
}

impl RepeatedSolver for SparseSolver<'_> {
    fn run_lm(&mut self, max_iter: usize) -> SolveResult {
        self.solve_lm(lm_opts(max_iter)).unwrap()
    }

    fn graph(&self) -> &Graph {
        SparseSolver::graph(self)
    }
}

impl RepeatedSolver for BayesSolver<'_> {
    fn run_lm(&mut self, max_iter: usize) -> SolveResult {
        <BayesSolver as SolverTraits<LM>>::solve(self, lm_opts(max_iter)).unwrap()
    }

    fn graph(&self) -> &Graph {
        BayesSolver::graph(self)
    }
}

fn check_zero_iter_reports_current_cost<F>(name: &str, mut run: F)
where
    F: FnMut(&mut Graph, solver_contract::SolverKind, usize) -> SolveResult,
{
    for kind in solver_contract::ALL_SOLVER_KINDS {
        let mut g = solver_contract::build_se2_robust_outlier_graph();
        let before_chi = g.chi2().unwrap();
        let res = run(&mut g, kind, 0);
        solver_contract::assert_result_matches_graph(&g, &res);
        assert_eq!(res.stop_reason, StopReason::IterReached, "{name} {kind:?}");
        assert!(
            (res.chi - before_chi).abs() <= 1e-9,
            "{name} {kind:?}: chi changed on zero iter"
        );
        assert!(res.err.is_finite(), "{name} {kind:?}: non-finite err");
    }
}

fn check_invalid_options_rejected<F>(field: &str, run: F)
where
    F: FnOnce(&mut Graph) -> String,
{
    let mut g = se2_chain::build_se2_problem();
    let msg = run(&mut g);
    assert!(
        msg.contains(field),
        "expected error mentioning {field}, got: {msg}"
    );
}

fn check_repeated_solves_stable<F>(name: &str, make: F)
where
    F: for<'a> FnOnce(&'a mut Graph) -> SolverSession<'a>,
{
    let mut g = se2_chain::build_se2_problem();
    let mut solver = make(&mut g);
    let first = solver.run_lm(10);
    solver_contract::assert_result_matches_graph(solver.graph(), &first);
    let second = solver.run_lm(10);
    solver_contract::assert_result_matches_graph(solver.graph(), &second);
    assert!(
        second.chi <= first.chi + 1e-9,
        "{name}: repeated solve increased chi: {} -> {}",
        first.chi,
        second.chi
    );
}

fn se2_fixed_vertex(graph: &Graph) -> (ManifoldW<SE2>, bool) {
    let v = graph
        .try_vertex::<LieVertex<SE2>>(rlie::vertices::vertex::VertexId::from_raw(0))
        .unwrap();
    (v.data, v.optimizable)
}

fn check_fixed_vertices_unchanged<F>(name: &str, make: F)
where
    F: for<'a> FnOnce(&'a mut Graph) -> SolverSession<'a>,
{
    let mut g = solver_contract::build_se2_fixed_gauge_graph();
    let (fixed_before, _) = se2_fixed_vertex(&g);
    let mut solver = make(&mut g);
    let _ = solver.run_lm(10);
    let (fixed_after, optimizable) = se2_fixed_vertex(solver.graph());
    let diff = (fixed_before.inverse() * fixed_after)
        .llog()
        .to_dmv()
        .norm();
    assert!(diff < 1e-12, "{name}: fixed vertex moved: {diff}");
    assert!(!optimizable, "{name}: fixed vertex became optimizable");
}

#[test]
fn sparse_zero_iter_reports_current_cost() {
    check_zero_iter_reports_current_cost("sparse", run_sparse_kind);
}

#[test]
fn bayes_zero_iter_reports_current_cost() {
    check_zero_iter_reports_current_cost("bayes", run_bayes_kind);
}

#[test]
fn sparse_invalid_options_rejected() {
    check_invalid_options_rejected("lambda_factor", |g| {
        let mut solver = SparseSolver::new(g).unwrap();
        let bad_lm = LMOpts {
            lambda_factor: 0.5,
            ..LMOpts::default()
        };
        solver.solve_lm(bad_lm).unwrap_err().to_string()
    });
}

#[test]
fn bayes_invalid_options_rejected() {
    check_invalid_options_rejected("grad_tol", |g| {
        let mut solver = BayesSolver::new(g).unwrap();
        let bad_gn = GNOpts {
            grad_tol: -1.0,
            ..GNOpts::default()
        };
        <BayesSolver as SolverTraits<GN>>::solve(&mut solver, bad_gn)
            .unwrap_err()
            .to_string()
    });
}

#[test]
fn sparse_repeated_solves_stable() {
    check_repeated_solves_stable("sparse", |g| Box::new(SparseSolver::new(g).unwrap()));
}

#[test]
fn bayes_repeated_solves_stable() {
    check_repeated_solves_stable("bayes", |g| Box::new(BayesSolver::new(g).unwrap()));
}

#[test]
fn fixed_vertices_unchanged_sparse() {
    check_fixed_vertices_unchanged("sparse", |g| Box::new(SparseSolver::new(g).unwrap()));
}

#[test]
fn fixed_vertices_unchanged_bayes() {
    check_fixed_vertices_unchanged("bayes", |g| Box::new(BayesSolver::new(g).unwrap()));
}

#[test]
fn robust_outlier_sparse_vs_bayes_parity() {
    let mut sparse_graph = solver_contract::build_se2_robust_outlier_graph();
    let mut bayes_graph = sparse_graph.clone();
    let mut sparse = SparseSolver::new(&mut sparse_graph).unwrap();
    let sparse_res = sparse.solve_lm(lm_opts(20)).unwrap();
    solver_contract::assert_result_matches_graph(sparse.graph(), &sparse_res);
    let mut bayes = BayesSolver::new(&mut bayes_graph).unwrap();
    let bayes_res = <BayesSolver as SolverTraits<LM>>::solve(&mut bayes, lm_opts(20)).unwrap();
    solver_contract::assert_result_matches_graph(bayes.graph(), &bayes_res);
    let s = sparse.graph().chi2().unwrap();
    let b = bayes.graph().chi2().unwrap();
    assert!((s - b).abs() < 1e-5, "sparse={s} bayes={b}");
}

#[test]
fn chi2_parity_after_solve() {
    let mut g = solver_contract::build_se2_robust_outlier_graph();
    let mut solver = SparseSolver::new(&mut g).unwrap();
    let res = solver.solve_lm(lm_opts(10)).unwrap();
    solver_contract::assert_result_matches_graph(solver.graph(), &res);
    let chi2 = solver.graph().chi2().unwrap();
    assert!((chi2 - res.chi).abs() <= 1e-9);
}

#[test]
fn sparse_vs_bayes_se2_parity() {
    let mut sparse_graph = se2_chain::build_se2_problem();
    let mut bayes_graph = sparse_graph.clone();
    let mut sparse = SparseSolver::new(&mut sparse_graph).unwrap();
    let _ = sparse.solve_lm(lm_opts(20)).unwrap();
    let mut bayes = BayesSolver::new(&mut bayes_graph).unwrap();
    let _ = <BayesSolver as SolverTraits<LM>>::solve(&mut bayes, lm_opts(20)).unwrap();
    let s = sparse.graph().chi2().unwrap();
    let b = bayes.graph().chi2().unwrap();
    assert!((s - b).abs() < 1e-5, "sparse={s} bayes={b}");
}

#[test]
fn bayes_incremental_vs_batch_parity() {
    use rlie::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use rlie::lie_types::groups::se2::SE2;
    use rlie::lie_types::lie::{LieTrait, TangentW};

    let opts = se2_chain::se2_problem_options();
    let (truth, odom) = se2_chain::se2_chain_truth_and_odometry(opts);
    let info = <SE2 as LieTrait>::JacobianT::identity();
    let noise = TangentW::<SE2>::na_new(opts.init_noise.unwrap()).eexp();

    let mut batch_graph = se2_chain::build_se2_problem();
    let mut batch = BayesSolver::new(&mut batch_graph).unwrap();
    let batch_res = <BayesSolver as SolverTraits<LM>>::solve(&mut batch, lm_opts(30)).unwrap();
    solver_contract::assert_result_matches_graph(batch.graph(), &batch_res);

    let mut inc_graph = Graph::default();
    let mut inc = BayesSolver::new(&mut inc_graph).unwrap();
    inc.update(
        vec![
            (
                0,
                Box::new(rlie::vertices::vertex::LieVertex::<SE2>::new(
                    truth[0], false,
                )),
            ),
            (
                1,
                Box::new(rlie::vertices::vertex::LieVertex::<SE2>::new(
                    truth[1] * noise,
                    true,
                )),
            ),
            (
                2,
                Box::new(rlie::vertices::vertex::LieVertex::<SE2>::new(
                    truth[2] * noise,
                    true,
                )),
            ),
        ],
        vec![
            Box::new(BetweenSE2EdgeAnalytic::try_new_raw(odom[0], [0, 1], info).unwrap()),
            Box::new(BetweenSE2EdgeAnalytic::try_new_raw(odom[1], [1, 2], info).unwrap()),
        ],
    )
    .unwrap();
    let _ = <BayesSolver as SolverTraits<LM>>::solve(&mut inc, lm_opts(10)).unwrap();

    let loop_meas = truth[0].inverse() * *truth.last().unwrap();
    let loop_info = info * opts.loop_closure.unwrap().info_scale;
    inc.update(
        vec![
            (
                3,
                Box::new(rlie::vertices::vertex::LieVertex::<SE2>::new(
                    truth[3] * noise,
                    true,
                )),
            ),
            (
                4,
                Box::new(rlie::vertices::vertex::LieVertex::<SE2>::new(
                    truth[4] * noise,
                    true,
                )),
            ),
        ],
        vec![
            Box::new(BetweenSE2EdgeAnalytic::try_new_raw(odom[2], [2, 3], info).unwrap()),
            Box::new(BetweenSE2EdgeAnalytic::try_new_raw(odom[3], [3, 4], info).unwrap()),
            Box::new(BetweenSE2EdgeAnalytic::try_new_raw(loop_meas, [0, 4], loop_info).unwrap()),
        ],
    )
    .unwrap();
    let inc_res = <BayesSolver as SolverTraits<LM>>::solve(&mut inc, lm_opts(30)).unwrap();
    solver_contract::assert_result_matches_graph(inc.graph(), &inc_res);

    let batch_chi = batch.graph().chi2().unwrap();
    let inc_chi = inc.graph().chi2().unwrap();
    assert!(
        (batch_chi - inc_chi).abs() < 1e-3 * batch_chi.max(1.0),
        "batch={batch_chi} incremental={inc_chi}"
    );
}
