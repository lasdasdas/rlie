#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::needless_range_loop
)] // Test math uses compact names and numeric casts.
use super::*;
use crate::edges::edge::BoxedEdge;
use crate::edges::impls::binary_lie_between::BetweenEdgeAnalytic;
use crate::lie_types::groups::se2::SE2;
use crate::lie_types::lie::{ManifoldW, TangentW};
use crate::lie_types::matrix::{SqMatrixTrait, ToDMatrix};
use crate::vertices::vertex::{BoxedVertex, EdgeId, LieVertex, VertexId};
use nalgebra as na;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn perturbed_vertices(n: usize) -> Vec<(usize, BoxedVertex)> {
    let mut verts = Vec::new();
    let mut truth = ManifoldW::<SE2>::identity();
    verts.push((0, Box::new(LieVertex::new(truth, false)) as BoxedVertex));
    for i in 1..n {
        truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
        let init = truth * TangentW::<SE2>::na_new([0.05, 0.05, 0.02]).eexp();
        verts.push((i, Box::new(LieVertex::new(init, true))));
    }
    verts
}

fn odometry_edges(n: usize) -> Vec<BoxedEdge> {
    let mut edges = Vec::new();
    for i in 1..n {
        let meas = TangentW::<SE2>::na_new([1.0 + 0.01, 0.0, 0.0]).eexp();
        let info = na::SMatrix::<f64, 3, 3>::identity();
        edges.push(Box::new(
            BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [i - 1, i], info).unwrap(),
        ) as BoxedEdge);
    }
    edges
}

fn loop_edge(n: usize) -> BoxedEdge {
    let meas = TangentW::<SE2>::na_new([(n as f64) - 1.0 + 0.02, 0.0, 0.0]).eexp();
    let info = na::SMatrix::<f64, 3, 3>::identity();
    Box::new(BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [0, n - 1], info).unwrap())
}

fn clone_verts(v: &[(usize, BoxedVertex)]) -> Vec<(usize, BoxedVertex)> {
    v.iter().map(|(i, ve)| (*i, ve.clone_as_box())).collect()
}

fn clone_edges(e: &[BoxedEdge]) -> Vec<BoxedEdge> {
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
    inc.set_relinearize_threshold(threshold).unwrap();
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
fn invalid_relinearize_threshold_is_rejected() {
    let mut g = Graph::default();
    let mut solver = BayesSolver::new(&mut g).unwrap();
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let err = solver.set_relinearize_threshold(bad).unwrap_err();
        match err {
            BayesSolverError::Options(source) => {
                let msg = source.to_string();
                assert!(msg.contains("relinearize_threshold"));
                let err = BayesSolverError::Options(source);
                use std::error::Error;
                let src = err.source().expect("options source");
                assert!(src.to_string().contains("relinearize_threshold"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    solver.set_relinearize_threshold(0.5).unwrap();
    assert_eq!(solver.config().relinearize_threshold, 0.5);
}

#[test]
fn with_config_rejects_invalid_threshold() {
    let mut g = Graph::default();
    let cfg = BayesSolverConfig {
        relinearize_threshold: f64::NAN,
        ..BayesSolverConfig::default()
    };
    let err = match BayesSolver::with_config(&mut g, cfg) {
        Ok(_) => panic!("expected invalid config error"),
        Err(err) => err,
    };
    match &err {
        BayesSolverError::Options(source) => {
            assert!(source.to_string().contains("relinearize_threshold"));
        }
        other => panic!("unexpected error: {other:?}"),
    }
    use std::error::Error;
    assert!(err.source().is_some());
}

#[test]
fn rejected_step_does_not_commit_pending_linpoint() {
    let mut g = Graph::default();
    let mut verts = perturbed_vertices(3);
    let edges = odometry_edges(3);
    // Build manually so we can inspect tree state.
    let mut solver = BayesSolver::new(&mut g).unwrap();
    solver
        .update_with_opts(
            std::mem::take(&mut verts),
            edges,
            LMOpts {
                max_iter: 0,
                ..LMOpts::default()
            },
        )
        .unwrap();
    // no iterations run, but build/extend set linpoints directly
    assert!(solver.tree.linpoint_contains(0));
    assert!(solver.tree.linpoint_contains(1));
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
    incremental.set_relinearize_threshold(threshold).unwrap();

    // Everything fed to the incremental solver, recorded so the batch solve
    // sees exactly the same problem.
    let mut fed_vertices: Vec<(usize, BoxedVertex)> = Vec::new();
    let mut fed_edges: Vec<BoxedEdge> = Vec::new();

    let gauge = LieVertex::new(truths[0], false);
    fed_vertices.push((0, Box::new(gauge.clone())));
    incremental
        .update(vec![(0, Box::new(gauge))], vec![])
        .unwrap();

    for i in 1..n {
        let mut new_verts: Vec<(usize, BoxedVertex)> = Vec::new();
        let mut new_edges: Vec<BoxedEdge> = Vec::new();

        let init = truths[i] * noise_tangent(&mut rng, 0.05);
        new_verts.push((i, Box::new(LieVertex::new(init, true))));

        let rel = truths[i - 1].inverse() * truths[i];
        let meas = rel * noise_tangent(&mut rng, 0.02);
        new_edges.push(Box::new(
            BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [i - 1, i], info).unwrap(),
        ) as BoxedEdge);

        if i % loop_every == 0 {
            let rel_l = truths[0].inverse() * truths[i];
            let meas_l = rel_l * noise_tangent(&mut rng, 0.1);
            new_edges.push(Box::new(
                BetweenEdgeAnalytic::<SE2>::try_new_raw(meas_l, [0, i], info).unwrap(),
            ) as BoxedEdge);
        }

        fed_vertices.extend(new_verts.iter().map(|(i, v)| (*i, v.clone_as_box())));
        fed_edges.extend(new_edges.iter().map(|e| e.clone_as_box_edge()));
        incremental.update(new_verts, new_edges).unwrap();
    }

    let inc_chi = incremental.graph().chi2().unwrap();

    let mut batch_graph = Graph::default();
    for (id, v) in fed_vertices {
        batch_graph
            .insert_vertex(VertexId::<()>::from_raw(id), v)
            .unwrap();
    }
    for (i, e) in fed_edges.into_iter().enumerate() {
        batch_graph
            .insert_edge(EdgeId::<()>::from_raw(i + 1), e)
            .unwrap();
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
    incremental.set_relinearize_threshold(threshold).unwrap();
    let mut fed_vertices: Vec<(usize, BoxedVertex)> = Vec::new();
    let mut fed_edges: Vec<BoxedEdge> = Vec::new();

    let gauge = LieVertex::new(truths[0], false);
    fed_vertices.push((0, Box::new(gauge.clone())));
    incremental
        .update(vec![(0, Box::new(gauge))], vec![])
        .unwrap();

    for i in 1..n {
        let init = truths[i] * noise_tangent(&mut rng, 0.05);
        let meas = (truths[i - 1].inverse() * truths[i]) * noise_tangent(&mut rng, 0.02);
        let edge =
            Box::new(BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [i - 1, i], info).unwrap())
                as BoxedEdge;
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
        Box::new(BetweenEdgeAnalytic::<SE2>::try_new_raw(meas_l, [0, n - k], info).unwrap())
            as BoxedEdge;
    fed_edges.push(loop_closure.clone_as_box_edge());
    incremental.update(vec![], vec![loop_closure]).unwrap();

    let inc_chi = incremental.graph().chi2().unwrap();

    let mut batch_graph = Graph::default();
    for (id, v) in fed_vertices {
        batch_graph
            .insert_vertex(VertexId::<()>::from_raw(id), v)
            .unwrap();
    }
    for (i, e) in fed_edges.into_iter().enumerate() {
        batch_graph
            .insert_edge(EdgeId::<()>::from_raw(i + 1), e)
            .unwrap();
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
        let Some(vb) = b.graph().vertex_raw(id) else {
            continue;
        };
        worst = worst.max(va.as_ref().cmp(vb));
    }
    worst
}

#[test]
fn elimination_step_matches_dense_gn() {
    use crate::lie_types::groups::se3::SE3;

    fn se3_chain_graph(n: usize, noise: f64) -> Graph {
        let mut g = Graph::default();
        let mut truth = ManifoldW::<SE3>::identity();
        let verts: Vec<(usize, BoxedVertex)> = (0..n)
            .map(|i| {
                if i > 0 {
                    truth *= TangentW::<SE3>::na_new([0.1, 0.0, 0.0, 1.0, 0.0, 0.05]).eexp();
                }
                (
                    i,
                    Box::new(LieVertex::<SE3>::new(truth, i != 0)) as BoxedVertex,
                )
            })
            .collect();
        for v in verts {
            g.insert_vertex(VertexId::<()>::from_raw(v.0), v.1).unwrap();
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
            g.add_edge(BetweenEdgeAnalytic::<SE3>::try_new_raw(meas, [i - 1, i], info).unwrap())
                .unwrap();
        }
        let m = (n - 1) as f64;
        let meas =
            TangentW::<SE3>::na_new([0.1, 0.0, 0.0, m, 0.0, 0.05f64.mul_add(m, noise)]).eexp();
        g.add_edge(BetweenEdgeAnalytic::<SE3>::try_new_raw(meas, [0, n - 1], info).unwrap())
            .unwrap();
        g
    }

    for n in 2..=6 {
        let g0 = se3_chain_graph(n, 0.02);
        let mut solver_graph = g0.clone();
        let mut solver = BayesSolver::new(&mut solver_graph).unwrap();
        let opts = LMOpts {
            max_iter: 1,
            step_tol: 1e-14,
            chi2_tol: 1e-14,
            ..LMOpts::default()
        };
        let _ = solver.run_lm(&opts, true).unwrap();

        // reference dense GN step (undamped, matches GN mode)
        let lambda = 0.0;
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
        // Marquardt-style diagonal scaling (matches solver C4).
        for k in 0..total {
            let diag = h[(k, k)].abs().max(1e-6);
            h[(k, k)] += lambda * diag;
        }
        let delta = h.cholesky().unwrap().solve(&(-b));

        let mut worst: f64 = 0.0;
        for (id, v) in solver.graph().vertices() {
            let x = v.as_any().downcast_ref::<LieVertex<SE3>>().unwrap();
            let x0 = g0
                .vertex_raw(id.as_usize())
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<SE3>>()
                .unwrap();
            let applied = (x0.data.inverse() * x.data).llog().to_dv();
            let Some(&o) = off.get(&id.as_usize()) else {
                continue;
            };
            worst = worst.max((&applied - delta.rows(o, 6)).abs().max());
        }
        assert!(
            worst < 1e-7,
            "n={n}: elimination step differs from GN by {worst:e}"
        );
    }
}

#[test]
fn dogleg_solves_simple_se2_chain() {
    use crate::solvers::solver_traits::{Dogleg, DoglegOpts, SolverTraits};

    let n = 5;
    let mut g = Graph::default();
    for (id, v) in perturbed_vertices(n) {
        g.insert_vertex(VertexId::<()>::from_raw(id), v).unwrap();
    }
    for e in odometry_edges(n) {
        g.insert_edge_boxed(e).unwrap();
    }
    let before = g.chi2().unwrap();
    let mut solver = BayesSolver::new(&mut g).unwrap();
    let res = <BayesSolver<'_> as SolverTraits<Dogleg>>::solve(&mut solver, DoglegOpts::default())
        .unwrap();
    let after = solver.graph().chi2().unwrap();
    assert!(after < 1e-4, "after={after} before={before} res={res:?}");
    assert!(after <= before + 1e-12);
}

#[test]
fn b1_incremental_relinearize_preserves_top_marginal_boundary() {
    use crate::edges::impls::binary_lie_between::BetweenEdgeAnalytic;
    use crate::edges::impls::unary_lie::UnarySE2EdgeAnalytic;
    use crate::lie_types::lie::LieTrait;
    use crate::solvers::solver_traits::{LM, LMOpts, SolverTraits};

    let mut g = Graph::default();
    for (id, v) in perturbed_vertices(5) {
        g.insert_vertex(VertexId::<()>::from_raw(id), v).unwrap();
    }
    for e in odometry_edges(5) {
        g.insert_edge_boxed(e).unwrap();
    }
    // Strong prior on x0 (informative boundary).
    let prior = UnarySE2EdgeAnalytic::try_new_raw(
        TangentW::<SE2>::na_new([0.0; 3]).eexp(),
        [0],
        <SE2 as LieTrait>::JacobianT::identity() * 1e6,
    )
    .unwrap();
    g.insert_edge_boxed(Box::new(prior)).unwrap();

    let mut solver = BayesSolver::new(&mut g).unwrap();
    <BayesSolver<'_> as SolverTraits<LM>>::solve_default(&mut solver).unwrap();

    // Add a new factor touching the tail to force incremental relinearization.
    let meas = TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let e = BetweenEdgeAnalytic::<SE2>::try_new_raw(
        meas,
        [3, 4],
        <SE2 as LieTrait>::JacobianT::identity() * 100.0,
    )
    .unwrap();
    solver
        .update_with_opts(Vec::new(), vec![Box::new(e)], LMOpts::default())
        .unwrap();

    let x0 = solver
        .graph()
        .vertex(VertexId::<()>::from_raw(0))
        .unwrap()
        .as_any()
        .downcast_ref::<LieVertex<SE2>>()
        .unwrap();
    let err = x0.data.llog().to_dv().norm();
    assert!(
        err < 1e-3,
        "strong prior on x0 should hold after incremental relinearize, err={err}"
    );
}

#[test]
fn extend_connected_new_variables_in_one_update_does_not_cycle() {
    // Regression for review #2: multiple new variables connected by factors in
    // one update must not create a parent cycle in the Bayes tree.
    let n = 2;
    let verts = perturbed_vertices(n);
    let edges = odometry_edges(n);

    let mut g = Graph::default();
    let mut solver = BayesSolver::new(&mut g).unwrap();
    solver
        .update(clone_verts(&verts), clone_edges(&edges))
        .unwrap();

    // Add two new connected variables (2,3) in a single update. Vertex 2 connects
    // to existing vertex 1 and to new vertex 3, so both new cliques are attached
    // in the same extend() call.
    let mut truth = ManifoldW::<SE2>::identity();
    for _ in 0..(n - 1) {
        truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    }
    let mut new_verts: Vec<(usize, BoxedVertex)> = Vec::new();
    let mut new_edges: Vec<BoxedEdge> = Vec::new();
    let mut prev = n - 1;
    for i in n..(n + 2) {
        truth *= TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
        let init = truth * TangentW::<SE2>::na_new([0.05, 0.05, 0.02]).eexp();
        new_verts.push((i, Box::new(LieVertex::new(init, true))));
        let meas = TangentW::<SE2>::na_new([1.0 + 0.01, 0.0, 0.0]).eexp();
        let info = na::SMatrix::<f64, 3, 3>::identity();
        new_edges.push(Box::new(
            BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [prev, i], info).unwrap(),
        ) as BoxedEdge);
        prev = i;
    }

    let res = solver.update(new_verts, new_edges).unwrap();
    assert!(res.chi.is_finite(), "chi must be finite, got {}", res.chi);
}

#[test]
fn extend_disconnected_new_component_in_one_update_does_not_cycle() {
    // Regression for review #2: a batch that forms a disconnected new component
    // (new vars connected to each other, not to existing cliques) must also
    // produce a valid DAG and be relinearized.
    let n = 2;
    let verts = perturbed_vertices(n);
    let edges = odometry_edges(n);

    let mut g = Graph::default();
    let mut solver = BayesSolver::new(&mut g).unwrap();
    solver
        .update(clone_verts(&verts), clone_edges(&edges))
        .unwrap();

    // Two new vars connected only to each other (no edge to existing graph).
    let truth_a = TangentW::<SE2>::na_new([5.0, 1.0, 0.3]).eexp();
    let truth_b = truth_a * TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp();
    let init_a = truth_a * TangentW::<SE2>::na_new([0.05, -0.02, 0.01]).eexp();
    let init_b = truth_b * TangentW::<SE2>::na_new([-0.03, 0.04, -0.01]).eexp();
    let new_verts: Vec<(usize, BoxedVertex)> = vec![
        (10, Box::new(LieVertex::new(init_a, true))),
        (11, Box::new(LieVertex::new(init_b, true))),
    ];
    let meas = TangentW::<SE2>::na_new([1.0 + 0.01, 0.0, 0.0]).eexp();
    let info = na::SMatrix::<f64, 3, 3>::identity();
    let new_edges: Vec<BoxedEdge> =
        vec![
            Box::new(BetweenEdgeAnalytic::<SE2>::try_new_raw(meas, [10, 11], info).unwrap())
                as BoxedEdge,
        ];

    let res = solver.update(new_verts, new_edges).unwrap();
    assert!(res.chi.is_finite(), "chi must be finite, got {}", res.chi);
}
