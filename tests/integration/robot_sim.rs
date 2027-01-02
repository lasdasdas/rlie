use rlie::lie_types::groups::se2::SE2;
use rlie::lie_types::groups::se3::SE3;
use rlie::solvers::graph::Graph;
use rlie::vertices::vertex::{EdgeId, VertexId};

mod robot_sim_scope {
    pub mod rlie {
        pub use ::rlie::{edges, lie_types, na, solvers, vertices};
    }
}

#[path = "../support/robot_sim.rs"]
mod robot_sim_support;

use robot_sim_support::SolverFactory;

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]

    use super::*;
    use rlie::solvers::bayes_solver::BayesSolver;
    use rlie::solvers::solver_traits::{GN, GNOpts, LM, SolverTraits};
    use rlie::solvers::sparse_solver::SparseSolver;

    #[test]
    fn robot_se3() {
        let mut sf = SolverFactory::<SE3>::new_trajectory(500);
        sf.add_random_loop_closures(10);
        sf.add_unary_for_all();
        sf.add_vertex_observations(10);
        println!("init noise is: {}", sf.sc.s.chi2().unwrap());

        // Sparse solver.
        let (chi2_sparse, graph_sparse) = {
            let mut graph = sf.sc.s.clone();
            robot_sim_support::pin_min_vertex_gauge(&mut graph).unwrap();
            let opt_res = <SparseSolver as SolverTraits<LM>>::solve_default(
                &mut SparseSolver::new(&mut graph).unwrap(),
            )
            .unwrap();
            (opt_res.chi, graph)
        };

        // Bayes solver.
        let (chi2_bayes, graph_bayes) = {
            let mut graph = sf.sc.s.clone();
            robot_sim_support::pin_min_vertex_gauge(&mut graph).unwrap();
            let mut bayes_solver = BayesSolver::new(&mut graph).unwrap();
            <BayesSolver as SolverTraits<GN>>::solve(
                &mut bayes_solver,
                GNOpts {
                    chi2_tol: 1e-10,
                    ..GNOpts::default()
                },
            )
            .unwrap();
            let chi2 = bayes_solver.graph().chi2().unwrap();
            let out = bayes_solver.graph().clone();
            drop(bayes_solver);
            (chi2, out)
        };

        println!("\n=== SE3 Results ===");
        println!("SparseSolver chi2: {chi2_sparse}");
        println!("BayesSolver chi2:  {chi2_bayes}");

        // Compare with ground truth.
        let gt = &sf.sc.sbr;
        let compare_graph = |name: &str, g: &Graph| {
            let mut total = 0.0;
            let mut max = 0.0;
            let mut max_id = 0usize;
            for (id, v) in g.vertices() {
                let id_usize = id.as_usize();
                if let Some(gt_v) = gt.vertex(id) {
                    let diff = gt_v.cmp(v);
                    total += diff;
                    if diff > max {
                        max = diff;
                        max_id = id_usize;
                    }
                }
            }
            println!("{name} GT diff: total={total}, max={max} at {max_id}");
        };

        compare_graph("SparseSolver", &graph_sparse);
        compare_graph("BayesSolver", &graph_bayes);
    }
    #[test]
    fn robot_se2() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(5000);
        sf.add_random_loop_closures(50);
        sf.add_unary_for_all();
        sf.add_vertex_observations(20);
        println!("init noise is: {}", sf.sc.s.chi2().unwrap());
        let opt_res = <SparseSolver as SolverTraits<LM>>::solve_default(
            &mut SparseSolver::new(&mut sf.sc.s).unwrap(),
        )
        .unwrap();
    }
    #[test]
    #[allow(clippy::too_many_lines)] // Integration scenario test keeps setup/assertions in one flow.
    fn incremental_update_vs_full_solve() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(200);
        sf.add_random_loop_closures(20);
        sf.add_unary_for_all();

        let split_threshold: usize = 100;
        let gauge_vertex = robot_sim_support::min_gauge_vertex_id(&sf.sc.s).unwrap();

        // Full Bayes solve.
        let (chi2_full_bayes, graph_full_bayes) = {
            let mut graph = sf.sc.s.clone();
            robot_sim_support::pin_min_vertex_gauge(&mut graph).unwrap();

            let chi2 = {
                let mut bayes_solver = BayesSolver::new(&mut graph).unwrap();
                for _ in 0..20 {
                    let _ = <BayesSolver as SolverTraits<GN>>::solve(
                        &mut bayes_solver,
                        GNOpts {
                            chi2_tol: 1e-10,
                            ..GNOpts::default()
                        },
                    );
                }
                bayes_solver.graph().chi2().unwrap()
            };
            (chi2, graph)
        };

        // Full sparse solve.
        let (chi2_full_sparse, graph_full_sparse) = {
            let mut graph = sf.sc.s.clone();
            robot_sim_support::pin_min_vertex_gauge(&mut graph).unwrap();

            let result = <SparseSolver as SolverTraits<LM>>::solve_default(
                &mut SparseSolver::new(&mut graph).unwrap(),
            )
            .unwrap();
            (result.chi, graph)
        };

        // Incremental Bayes solve.
        let (chi2_incremental_bayes, graph_incremental_bayes) = {
            let mut graph_split = sf.sc.s.clone();
            robot_sim_support::pin_min_vertex_gauge(&mut graph_split).unwrap();

            let above_edges: Vec<rlie::edges::edge::BoxedEdge> = graph_split
                .factors()
                .filter(|(_, e)| e.get_vertices().iter().any(|&v| v > split_threshold))
                .map(|(_, e)| e.clone_as_box_edge())
                .collect();

            let above_vertices: Vec<(usize, rlie::vertices::vertex::BoxedVertex)> = graph_split
                .vertices()
                .filter(|&(id, _)| id.as_usize() > split_threshold)
                .map(|(id, v)| (id.as_usize(), v.clone_as_box()))
                .collect();

            let mut graph_first_half = robot_sim_support::build_pinned_graph(
                graph_split
                    .vertices()
                    .filter(|&(id, _)| id.as_usize() <= split_threshold)
                    .map(|(id, v)| (VertexId::<()>::from_raw(id.as_usize()), v.clone_as_box())),
                graph_split
                    .factors()
                    .filter(|(_, e)| e.get_vertices().iter().all(|&v| v <= split_threshold))
                    .map(|(id, e)| (EdgeId::<()>::from_raw(id.as_usize()), e.clone_as_box_edge())),
            );

            let solved_vertices = {
                let mut bayes_solver = BayesSolver::new(&mut graph_first_half).unwrap();
                for _ in 0..10 {
                    let _ = <BayesSolver as SolverTraits<GN>>::solve(
                        &mut bayes_solver,
                        GNOpts {
                            chi2_tol: 1e-10,
                            ..GNOpts::default()
                        },
                    );
                }

                let _ = bayes_solver.update(above_vertices, above_edges);

                bayes_solver.graph().snapshot()
            };

            let mut graph_rebuilt = robot_sim_support::rebuild_graph_with_solved_vertices(
                &graph_split,
                &solved_vertices,
                gauge_vertex.as_usize(),
            );

            let mut bayes_solver = BayesSolver::new(&mut graph_rebuilt).unwrap();
            <BayesSolver as SolverTraits<GN>>::solve(
                &mut bayes_solver,
                GNOpts {
                    chi2_tol: 1e-10,
                    ..GNOpts::default()
                },
            )
            .unwrap();

            let chi2 = bayes_solver.graph().chi2().unwrap();
            let graph = bayes_solver.graph().clone();
            drop(bayes_solver);
            (chi2, graph)
        };

        // Results.
        println!("chi2 results ===");
        println!("full bayes:            {chi2_full_bayes}");
        println!("full sparse:           {chi2_full_sparse}");
        println!("incremental bayes:     {chi2_incremental_bayes}");

        let chi2_diff_bayes_vs_sparse = (chi2_full_bayes - chi2_full_sparse).abs();
        println!("\nchi2 diff -- full bayes vs full sparse -- : {chi2_diff_bayes_vs_sparse}");

        let chi2_diff_full_vs_incremental_bayes = (chi2_full_bayes - chi2_incremental_bayes).abs();
        println!(
            "-- chi2 diff (full bayes vs incremental bayes) -- : {chi2_diff_full_vs_incremental_bayes}"
        );

        let chi2_diff_full_sparse_vs_incremental_bayes =
            (chi2_full_sparse - chi2_incremental_bayes).abs();
        println!(
            "chi2 diff -- full sparse vs incremental bayes --: {chi2_diff_full_sparse_vs_incremental_bayes}"
        );

        // Vertex comparisons.
        let graph_vertex_cmp = |a: &Graph, b: &Graph| -> Option<f64> {
            if a.vertices().count() != b.vertices().count() {
                return None;
            }
            let mut total_diff = 0.0;
            for (id, vertex) in a.vertices() {
                let other = b.vertex(id)?;
                if !vertex.is_same_type(other) {
                    return None;
                }
                total_diff += vertex.cmp(other);
            }
            Some(total_diff)
        };
        let vertex_diff_full_sparse_vs_incremental =
            graph_vertex_cmp(&graph_full_sparse, &graph_incremental_bayes);
        println!(
            "\nsparse vertex cmp (full sparse vs incremental bayes): {vertex_diff_full_sparse_vs_incremental:?}"
        );

        let vertex_diff_full_bayes_vs_incremental =
            graph_vertex_cmp(&graph_full_bayes, &graph_incremental_bayes);
        println!(
            "graph vertex cmp (full bayes vs incremental bayes): {vertex_diff_full_bayes_vs_incremental:?}"
        );

        let mut max_vertex_diff = 0.0;
        let mut max_vertex_id = 0;
        let mut total_vertex_diff = 0.0;
        for (id, vertex) in graph_incremental_bayes.vertices() {
            if let Some(other) = graph_full_bayes.vertex(id) {
                let diff = other.cmp(vertex);
                total_vertex_diff += diff;
                if diff > max_vertex_diff {
                    max_vertex_diff = diff;
                    max_vertex_id = id.as_usize();
                }
            }
        }
        println!(
            "total vertex diff: {total_vertex_diff}, max vertex diff: {max_vertex_diff} at vertex {max_vertex_id}"
        );

        assert!(
            chi2_diff_full_vs_incremental_bayes < 1.0,
            "chi diverge: full={chi2_full_bayes}, incremental={chi2_incremental_bayes}"
        );
    }
}
