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
use crate::rsophus::edges::rsophus_edge::BaseEdge;
use crate::rsophus::io::rsophus_io::*;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::solvers::rsophus_solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::rsophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

fn generic_test_exec<T: SolverAlgTrait>(
    path: String,
    params: T::Opts,
    chi_lt: f64,
    stop_reason: StopReason,
) where
    SolverBase: SolverTraits<T>,
{
    let mut s = parse_to_solver(path).unwrap();
    let v = s.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let opt_res = <SolverBase as SolverTraits<T>>::solve_default(&mut s);

    dbg!(&opt_res);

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
            LMparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }

    use super::*;
    #[test]
    fn sparse_test_mit_opti() {
        generic_test_exec::<GN>(
            "./src/rsophus/io/data/asfd.g2o".to_string(),
            GNparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_rim() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/rim.g2o".to_string(),
            LMparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[test]
    fn sparse_test_sphere() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/sphere.g2o".to_string(),
            LMparams::default(),
            64500.0,
            StopReason::ChiThresh,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_grid_3d() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/tinyGrid3D.g2o".to_string(),
            LMparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_intel() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/intel_h.g2o".to_string(),
            LMparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_city() {
        generic_test_exec::<LM>(
            "./src/rsophus/io/data/city10000.g2o".to_string(),
            LMparams::default(),
            790.0,
            StopReason::IterReached,
        );
    }
}
