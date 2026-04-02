#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

use nalgebra as na;

use crate::assert_no_nan;
use crate::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::edge::BaseEdge;
use crate::rsophus::io::*;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::solvers::graph_solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

fn generic_test_exec<T: SolverAlgTrait>(path: String, chi_lt: f64, stop_reason: StopReason)
where
    GraphSolver: SolverTraits<T>,
{
    let mut s: GraphSolver = parse_to_solver(path).unwrap().into();
    let gauge = *s.base.vertices.keys().max().unwrap();
    let gauge_min = *s.base.vertices.keys().min().unwrap();

    let v = s.base.vertices.get_mut(&gauge).unwrap();
    v.optimizable(false);
    let v = s.base.vertices.get_mut(&gauge_min).unwrap();
    v.optimizable(false);

    let initial_chi2 = s.base.get_chi2();
    println!("initial chi2 = {:?}", initial_chi2);

    let opt_res = <GraphSolver as SolverTraits<T>>::solve_default(&mut s);

    println!("opt_res = {:?}", opt_res);

    assert!(opt_res.chi < chi_lt);
    assert!(opt_res.stop_reason == stop_reason);
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn sparse_test_mit_full() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/MIT.g2o".to_string(),
            2000.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "never worked"]
    #[test]
    fn sparse_test_venice() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/venice_inc_sorted.txt".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_rim() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/rim.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "gotta fix"]
    #[test]
    fn sparse_test_sphere() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/sphere.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[test]
    fn sparse_test_sp2500() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/sphere2500.g2o".to_string(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_grid_3d() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/tinyGrid3D.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_intel() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/intel_h.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_city() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/city10000.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }
}
