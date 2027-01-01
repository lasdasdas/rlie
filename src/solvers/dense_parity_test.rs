#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use nalgebra as na;

    use crate::edges::impls::binary_lie_between::{BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic};
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::groups::se3::SE3;
    use crate::lie_types::lie::{LieTrait, ManifoldW, TangentW};
    use crate::lie_types::matrix::SqMatrixTrait;
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
    use crate::solvers::sparse_solver::SparseSolver;
    use crate::vertices::vertex::{LieVertex, VertexId};

    fn dense_solve_step(graph: &mut Graph) -> na::DVector<f64> {
        graph.compute_all_jacobians().unwrap();
        let layout = graph.vertex_layout().unwrap();
        let n = layout.total_dof;
        let mut h = na::DMatrix::<f64>::zeros(n, n);
        let mut b = na::DVector::<f64>::zeros(n);

        for fid in graph.factor_ids() {
            let factor = graph.factor_raw(fid).unwrap();
            let vids = factor.get_vertices();
            let vvec = graph.query_vertices(&vids).unwrap();
            let local_h = factor.try_get_hessian().unwrap();
            let local_b = factor.try_get_linear_term(vvec.as_slice()).unwrap();
            let mut blocks = Vec::with_capacity(vids.len());
            let mut cursor = 0usize;
            for &vid in &vids {
                let dim = layout.dim(vid).unwrap();
                let go = layout.offset(vid).unwrap();
                blocks.push((go, dim, cursor));
                cursor += dim;
            }
            assert_eq!(cursor, local_h.nrows(), "local hessian size mismatch");
            assert_eq!(cursor, local_b.len(), "local gradient size mismatch");

            for &(go_i, di, lo_i) in &blocks {
                for r in 0..di {
                    b[go_i + r] += local_b[lo_i + r];
                }
                for &(go_j, dj, lo_j) in &blocks {
                    for r in 0..di {
                        for c in 0..dj {
                            h[(go_i + r, go_j + c)] += local_h[(lo_i + r, lo_j + c)];
                        }
                    }
                }
            }
        }

        // Pin fixed vertices (gauge/fixed priors).
        for (&id, &offset) in &layout.offsets {
            let v = graph.vertex_raw(id).unwrap();
            if v.is_optimizable() {
                continue;
            }
            let dim = layout.dim(id).unwrap();
            for k in 0..dim {
                let idx = offset + k;
                for c in 0..n {
                    h[(idx, c)] = 0.0;
                    h[(c, idx)] = 0.0;
                }
                h[(idx, idx)] = 1.0;
                b[idx] = 0.0;
            }
        }

        h.clone()
            .lu()
            .solve(&b)
            .unwrap_or_else(|| panic!("dense solve failed (singular system)"))
    }

    fn run_dense_gn(graph: &mut Graph, max_iter: usize) {
        for _ in 0..max_iter {
            let delta = dense_solve_step(graph);
            graph.update_delta(&delta).unwrap();
        }
    }

    fn build_se2_problem() -> Graph {
        let mut g = Graph::default();
        let mut truth = Vec::new();
        let mut p = ManifoldW::<SE2>::identity();
        truth.push(p);
        for _ in 1..5 {
            p *= TangentW::<SE2>::na_new([1.0, 0.1, 0.05]).eexp();
            truth.push(p);
        }

        g.insert_vertex(
            VertexId::<()>::from_raw(0),
            Box::new(LieVertex::<SE2>::new(truth[0], false)),
        )
        .unwrap();
        for i in 1..truth.len() {
            let noisy = truth[i] * TangentW::<SE2>::na_new([0.2, -0.1, 0.15]).eexp();
            g.insert_vertex(
                VertexId::<()>::from_raw(i),
                Box::new(LieVertex::<SE2>::new(noisy, true)),
            )
            .unwrap();
        }

        let info = <SE2 as LieTrait>::JacobianT::identity();
        for i in 1..truth.len() {
            let meas = truth[i - 1].inverse() * truth[i];
            g.add_edge(BetweenSE2EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
                .unwrap();
        }
        // loop closure
        let loop_meas = truth[0].inverse() * truth[4];
        g.add_edge(BetweenSE2EdgeAnalytic::try_new_raw(loop_meas, [0, 4], info * 10.0).unwrap())
            .unwrap();
        g
    }

    #[test]
    fn dense_vs_sparse_se2_gn_parity() {
        let mut dense_graph = build_se2_problem();
        let mut sparse_graph = dense_graph.clone();

        run_dense_gn(&mut dense_graph, 20);
        let mut solver = SparseSolver::new(&mut sparse_graph).unwrap();
        let res: SolveResult = <SparseSolver as SolverTraits<LM>>::solve(
            &mut solver,
            LMOpts {
                max_iter: 20,
                ..LMOpts::default()
            },
        )
        .unwrap();

        let dense_chi2 = dense_graph.chi2().unwrap();
        let sparse_chi2 = sparse_graph.chi2().unwrap();
        eprintln!("dense chi2={dense_chi2} sparse chi2={sparse_chi2} res={res:?}");
        assert!(
            dense_chi2 < 1e-8,
            "dense did not converge: chi2={dense_chi2}"
        );
        assert!(
            (dense_chi2 - sparse_chi2).abs() < 1e-6,
            "chi2 mismatch dense={dense_chi2} sparse={sparse_chi2}"
        );
    }

    #[test]
    fn dense_vs_bayes_se2_parity() {
        let mut dense_graph = build_se2_problem();
        let mut bayes_graph = dense_graph.clone();

        run_dense_gn(&mut dense_graph, 20);
        let mut solver = BayesSolver::new(&mut bayes_graph).unwrap();
        let res: SolveResult = <BayesSolver as SolverTraits<LM>>::solve(
            &mut solver,
            LMOpts {
                max_iter: 20,
                ..LMOpts::default()
            },
        )
        .unwrap();

        let dense_chi2 = dense_graph.chi2().unwrap();
        let bayes_chi2 = bayes_graph.chi2().unwrap();
        eprintln!("dense chi2={dense_chi2} bayes chi2={bayes_chi2} res={res:?}");
        assert!(
            dense_chi2 < 1e-8,
            "dense did not converge: chi2={dense_chi2}"
        );
        assert!(
            (dense_chi2 - bayes_chi2).abs() < 1e-5,
            "chi2 mismatch dense={dense_chi2} bayes={bayes_chi2}"
        );
    }

    fn build_se3_problem() -> Graph {
        let mut g = Graph::default();
        let mut truth = Vec::new();
        let mut p = ManifoldW::<SE3>::identity();
        truth.push(p);
        for _ in 1..4 {
            p *= TangentW::<SE3>::na_new([0.2, -0.1, 0.3, 0.05, 0.02, -0.03]).eexp();
            truth.push(p);
        }
        g.insert_vertex(
            VertexId::<()>::from_raw(0),
            Box::new(LieVertex::<SE3>::new(truth[0], false)),
        )
        .unwrap();
        for i in 1..truth.len() {
            let noisy =
                truth[i] * TangentW::<SE3>::na_new([0.05, -0.02, 0.03, 0.01, -0.01, 0.02]).eexp();
            g.insert_vertex(
                VertexId::<()>::from_raw(i),
                Box::new(LieVertex::<SE3>::new(noisy, true)),
            )
            .unwrap();
        }
        let info = <SE3 as LieTrait>::JacobianT::identity();
        for i in 1..truth.len() {
            let meas = truth[i - 1].inverse() * truth[i];
            g.add_edge(BetweenSE3EdgeAnalytic::try_new_raw(meas, [i - 1, i], info).unwrap())
                .unwrap();
        }
        let loop_meas = truth[0].inverse() * truth[3];
        g.add_edge(BetweenSE3EdgeAnalytic::try_new_raw(loop_meas, [0, 3], info).unwrap())
            .unwrap();
        g
    }

    #[test]
    fn dense_vs_sparse_se3_parity() {
        let mut dense_graph = build_se3_problem();
        let mut sparse_graph = dense_graph.clone();

        run_dense_gn(&mut dense_graph, 20);
        let mut solver = SparseSolver::new(&mut sparse_graph).unwrap();
        let res: SolveResult = <SparseSolver as SolverTraits<LM>>::solve(
            &mut solver,
            LMOpts {
                max_iter: 20,
                ..LMOpts::default()
            },
        )
        .unwrap();

        let dense_chi2 = dense_graph.chi2().unwrap();
        let sparse_chi2 = sparse_graph.chi2().unwrap();
        eprintln!("dense chi2={dense_chi2} sparse chi2={sparse_chi2} res={res:?}");
        assert!(
            dense_chi2 < 1e-8,
            "dense did not converge: chi2={dense_chi2}"
        );
        assert!(
            (dense_chi2 - sparse_chi2).abs() < 1e-6,
            "chi2 mismatch dense={dense_chi2} sparse={sparse_chi2}"
        );
    }
}
