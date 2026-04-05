#![allow(non_snake_case)]

use core::f64;

use crate::io::*;
use crate::solvers::graph::*;
use crate::solvers::sparse_solver::*;
use crate::solvers::solver_traits::*;

#[allow(dead_code)]
fn generic_test_exec<T: SolverAlgTrait>(path: String, chi_lt: f64, stop_reason: StopReason)
where
    for<'a> SparseSolver<'a>: SolverTraits<T>,
{
    let mut graph: Graph = parse_to_solver(path).unwrap();
    let gauge = *graph.vertices.keys().max().unwrap();
    let gauge_min = *graph.vertices.keys().min().unwrap();

    let v = graph.vertices.get_mut(&gauge).unwrap();
    v.optimizable(false);
    let v = graph.vertices.get_mut(&gauge_min).unwrap();
    v.optimizable(false);

    let initial_chi2 = graph.get_chi2();
    println!("initial chi2 = {:?}", initial_chi2);

    let mut s = SparseSolver::new(&mut graph);
    let opt_res = <SparseSolver as SolverTraits<T>>::solve_default(&mut s);

    println!("opt_res = {:?}", opt_res);

    assert!(opt_res.chi < chi_lt);
    assert!(opt_res.stop_reason == stop_reason);
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]

    use super::*;
    #[test]
    fn sparse_test_mit_full() {
        generic_test_exec::<LM>(
            "./src/io/data/MIT.g2o".to_string(),
            2000.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "never worked"]
    #[test]
    fn sparse_test_venice() {
        generic_test_exec::<LM>(
            "./src/io/data/venice_inc_sorted.txt".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_rim() {
        generic_test_exec::<LM>(
            "./src/io/data/rim.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "gotta fix"]
    #[test]
    fn sparse_test_sphere() {
        generic_test_exec::<LM>(
            "./src/io/data/sphere.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[test]
    fn sparse_test_sp2500() {
        generic_test_exec::<LM>(
            "./src/io/data/sphere2500.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_grid_3d() {
        generic_test_exec::<LM>(
            "./src/io/data/tinyGrid3D.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_intel() {
        generic_test_exec::<LM>(
            "./src/io/data/intel_h.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_city() {
        generic_test_exec::<LM>(
            "./src/io/data/city10000.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }
}
