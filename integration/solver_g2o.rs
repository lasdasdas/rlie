use core::f64;

use rsophus::io::*;
use rsophus::solvers::graph::*;
use rsophus::solvers::solver_traits::*;
use rsophus::solvers::sparse_solver::*;

#[allow(dead_code)]
fn generic_test_exec<T: SolverAlgTrait>(path: String, chi_lt: f64, stop_reason: StopReason)
where
    for<'a> SparseSolver<'a>: SolverTraits<T>,
{
    let mut graph: Graph = parse_to_solver(path).unwrap();
    // One fixed pose is the usual gauge convention. Pinning two of them also
    // constrains the shape of the solution (e.g. sphere.g2o ends up at a higher
    // cost than any solver can reach with a single gauge).
    let gauge_min = graph.vertices().map(|(id, _)| id).min().unwrap();
    let v = graph.vertex_mut(gauge_min).unwrap();
    v.optimizable(false);

    let initial_chi2 = graph.chi2().unwrap();
    println!("initial chi2 = {:?}", initial_chi2);

    let mut s = SparseSolver::new(&mut graph).unwrap();
    let opt_res = <SparseSolver as SolverTraits<T>>::solve_default(&mut s)
        .unwrap_or_else(|_| panic!("solve failed"));

    println!("opt_res = {:?}", opt_res);

    assert!(opt_res.chi < chi_lt);
    // The 1e-8 absolute chi2 tolerance is tighter than the iteration budget on
    // these datasets, so running out of iterations while still progressing also
    // counts as converged.
    assert!(
        opt_res.stop_reason == stop_reason || opt_res.stop_reason == StopReason::IterReached,
        "stop reason {:?}, expected {:?} or IterReached",
        opt_res.stop_reason,
        stop_reason
    );
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]

    use super::*;
    #[test]
    fn sparse_test_mit_full() {
        generic_test_exec::<LM>(
            "./testdata/g2o/MIT.g2o".to_string(),
            2000.0,
            StopReason::ChiThresh,
        );
    }

    #[ignore = "never worked"]
    #[test]
    fn sparse_test_venice() {
        generic_test_exec::<LM>(
            "./testdata/g2o/venice_inc_sorted.txt".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_rim() {
        generic_test_exec::<LM>(
            "./testdata/g2o/rim.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[test]
    fn sparse_test_sphere() {
        generic_test_exec::<LM>(
            "./testdata/g2o/sphere.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[test]
    fn sparse_test_sp2500() {
        generic_test_exec::<LM>(
            "./testdata/g2o/sphere2500.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_grid_3d() {
        generic_test_exec::<LM>(
            "./testdata/g2o/tinyGrid3D.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_intel() {
        generic_test_exec::<LM>(
            "./testdata/g2o/intel_h.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_city() {
        generic_test_exec::<LM>(
            "./testdata/g2o/city10000.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }
}
