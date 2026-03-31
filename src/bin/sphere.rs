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

use rsophus::edges::edge::BaseEdge;
use rsophus::io::*;
use rsophus::lie_types::se3::SE3;
use rsophus::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use rsophus::solvers::graph_solver::*;
use rsophus::solvers::solver_traits::*;
use rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use std::env;

fn generic_test_exec<T: SolverAlgTrait>(path: String, chi_lt: f64, stop_reason: StopReason)
where
    GraphSolver: SolverTraits<T>,
{
    let mut s: GraphSolver = parse_to_solver(path).unwrap().into();
    let v = s.base.vertices.get_mut(&0).unwrap();
    v.optimizable(false);

    let opt_res = <GraphSolver as SolverTraits<T>>::solve_default(&mut s);

    dbg!(&opt_res);

    assert!(opt_res.chi < chi_lt);
    assert!(opt_res.stop_reason == stop_reason);
}

fn main() {
    generic_test_exec::<LM>(
        "./src/rsophus/io/data/sphere.g2o".to_string(),
        64500.0,
        StopReason::ChiThresh,
    );
}
