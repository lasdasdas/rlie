#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]
#![feature(file_buffered)]

use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use crate::sophus_na::solvers::dense_traits::*;
use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::solvers::sparse_traits::*;

use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::io::sophus_io::*;

use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use crate::sophus_na::edges::se2_se2::EdgeSE2SE2;
use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
use crate::sophus_na::edges::sophus_edge::BaseEdge;

use regex::Regex;
#[cfg(test)]
mod test_io {

    use super::*;

    #[test]
    fn parse_test_grid() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/tinyGrid3D.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverTraitsNa::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }

    #[test]
    fn parse_test_sphere() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/sphere.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
    #[test]
    fn parse_test_ais2() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/ais2klinik.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            let v = s
                .vertices
                .get_mut(&5)
                .unwrap()
                .as_any()
                .downcast_ref::<SE2Vertex>()
                .expect("SE3 vertex failed to cast");
            println!("{}", v.data.data);
            if loss < 1e-3 {
                break;
            }
        }
    }

    #[test]
    fn parse_test_mit_dense() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..25 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverTraitsNa::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }

    #[test]
    fn parse_test_mit() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..25 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
    #[test]
    fn parse_test_city() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/city10000.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..120 {
            println!("--------------------------na{i}--------------------------");
            let l = SolverHessianTraitsFaer::solvestep(&mut s);
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
    #[test]
    fn parse_test_k00() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/kitti_05.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
    #[test]
    fn check_linearization() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");

            //let ldense = Solve
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
}
