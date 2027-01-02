mod se2_chain_scope {
    pub mod rlie {
        pub use crate::{edges, lie_types, solvers, vertices};
    }
}
mod se3_chain_scope {
    pub mod rlie {
        pub use crate::{edges, lie_types, solvers, vertices};
    }
}
mod solver_contract_scope {
    pub mod rlie {
        pub use crate::solvers;
    }
}

#[allow(clippy::duplicate_mod)]
#[path = "../../tests/support/dense_gn.rs"]
mod dense_gn_support;
#[path = "../../tests/support/se2_chain.rs"]
mod se2_chain_support;
#[path = "../../tests/support/se3_chain.rs"]
mod se3_chain_support;

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )]
    use crate::solvers::bayes_solver::BayesSolver;
    use crate::solvers::graph::Graph;
    use crate::solvers::solver_traits::{LM, LMOpts, SolveResult, SolverTraits};
    use crate::solvers::sparse_solver::SparseSolver;

    fn assert_dense_parity<F>(dense_graph: Graph, label: &str, tol: f64, solve_other: F)
    where
        F: FnOnce(&mut Graph) -> SolveResult,
    {
        let mut other = dense_graph.clone();
        let mut dense_graph = dense_graph;
        super::dense_gn_support::run_dense_gn(&mut dense_graph, 20);
        let res = solve_other(&mut other);

        let dense_chi2 = dense_graph.chi2().unwrap();
        let other_chi2 = other.chi2().unwrap();
        eprintln!("dense chi2={dense_chi2} {label} chi2={other_chi2} res={res:?}");
        assert!(
            dense_chi2 < 1e-8,
            "dense did not converge: chi2={dense_chi2}"
        );
        assert!(
            (dense_chi2 - other_chi2).abs() < tol,
            "chi2 mismatch dense={dense_chi2} {label}={other_chi2}"
        );
    }

    #[test]
    fn dense_vs_sparse_se2_gn_parity() {
        assert_dense_parity(
            super::se2_chain_support::build_se2_problem(),
            "sparse",
            1e-6,
            |graph| {
                let mut solver = SparseSolver::new(graph).unwrap();
                <SparseSolver as SolverTraits<LM>>::solve(
                    &mut solver,
                    LMOpts {
                        max_iter: 20,
                        ..LMOpts::default()
                    },
                )
                .unwrap()
            },
        );
    }

    #[test]
    fn dense_vs_bayes_se2_parity() {
        assert_dense_parity(
            super::se2_chain_support::build_se2_problem(),
            "bayes",
            1e-5,
            |graph| {
                let mut solver = BayesSolver::new(graph).unwrap();
                <BayesSolver as SolverTraits<LM>>::solve(
                    &mut solver,
                    LMOpts {
                        max_iter: 20,
                        ..LMOpts::default()
                    },
                )
                .unwrap()
            },
        );
    }

    #[test]
    fn dense_vs_sparse_se3_parity() {
        assert_dense_parity(
            super::se3_chain_support::build_se3_problem(),
            "sparse",
            1e-6,
            |graph| {
                let mut solver = SparseSolver::new(graph).unwrap();
                <SparseSolver as SolverTraits<LM>>::solve(
                    &mut solver,
                    LMOpts {
                        max_iter: 20,
                        ..LMOpts::default()
                    },
                )
                .unwrap()
            },
        );
    }
}
