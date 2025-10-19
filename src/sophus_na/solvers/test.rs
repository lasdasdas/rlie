#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use crate::sophus_na::solvers::dense_traits::*;
use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::solvers::sparse_traits::*;
use nalgebra as na;

use crate::sophus_na::io::sophus_io::*;

use crate::sophus_na::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use crate::sophus_na::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::sophus_na::edges::sophus_edge::BaseEdge;

use crate::sophus_na::lie_types::se3::SE3;

use crate::assert_no_nan;
use regex::Regex;
#[cfg(test)]
mod test_io {

    use crate::{
        assert_matrices_approx_eq,
        sophus_na::utils::{is_symetric, is_symetric_d},
    };

    use super::*;

    #[test]
    fn sparse_test_mit() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solve(&mut s);
            let chi2 = s.get_chi2();

            println!("local_loss {local_loss:.10}");
            println!("residual {:.4}", s.get_residual().norm());
            println!("chi {:.4}", chi2);

            if chi2 < 772.5 {
                break;
            }
        }
        println!("residual {:.4}", s.get_residual().norm());
    }

    #[test]
    fn sparse_test_rim() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/rim.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        println!("innitial chi2 {}", s.get_chi2());

        for i in 0..120 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solve(&mut s);
            let chi2 = s.get_chi2();

            println!("local_loss {local_loss:.10}");
            println!("residual {:.4}", s.get_residual().norm());
            println!("chi {:.4}", chi2);

            if chi2 < 772.5 {
                break;
            }
        }
    }
    use std::env;
    use std::path::PathBuf;
    #[test]
    pub fn sparse_test_sphere_f() {
        let current_dir: PathBuf =
            env::current_dir().expect("Failed to get the current working directory.");

        println!("The current folder is: {:?}", current_dir);
        let mut s = parse_to_solver("./src/sophus_na/io/data/sphere.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        println!("innitial chi2 {}", s.get_chi2());

        let local_loss = SolverHessianTraitsFaer::solve(&mut s);
        let chi2 = s.get_chi2();

        println!("local_loss {local_loss:.10}");
        println!("residual {:.4}", s.get_residual().norm());
        println!("chi {:.4}", chi2);
    }

    #[test]
    fn sparse_test_sphere_opti() {
        let mut s =
            parse_to_solver("./src/sophus_na/io/data/sphere_optim.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        println!("innitial chi2 {}", s.get_chi2());

        let local_loss = SolverHessianTraitsFaer::solve(&mut s);
        let chi2 = s.get_chi2();

        println!("local_loss {local_loss:.10}");
        println!("residual {:.4}", s.get_residual().norm());
        println!("chi {:.4}", chi2);
    }

    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_grid() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/tinyGrid3D.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solve(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }

    #[test]
    fn lin_cmp() {
        let s = parse_to_solver("./src/sophus_na/io/data/MIT_simple.g2o".to_string()).unwrap();

        let (h_sp, _r_sp) = SolverTraitsFaer::linearize(&s);
        let (h_na, _r_na) = SolverHessianTraitsNa::linearize(&s);

        print_sparse_mat(&h_sp);
        assert_matrices_approx_eq!(faer_to_na(&h_sp), h_na, 1e-2);
    }

    #[ignore = "expensive to run"]
    #[test]
    fn sparse_test_intel() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/intel_h.g2o".to_string()).unwrap();

        let num_vertices = 400;
        s.vertices.retain(|&key, _value| key < num_vertices);
        s.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < num_vertices
        });

        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solve(&mut s);
            println!("local_loss {local_loss:.10}");
            println!("residual {:.4}", s.get_residual().norm());

            println!("chi {:.4}", s.get_chi2());
            // s.print_info_extra();
            if loss < 1e-2
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
        println!("residual {:.4}", s.get_residual().norm());
    }

    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_mit_0() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();

        // {
        //     let v = s.vertices.get_mut(&0).unwrap();
        //     v.optimizable(false);
        //     assert!(!v.is_optimizable());
        // }
        let num_vertices = 10;
        s.vertices.retain(|&key, _value| key < num_vertices);
        s.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < num_vertices
        });

        // s.edges.retain(|&key, _value| key < 100);

        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..2000 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsNa::solvestep(&mut s);
            println!("local_loss {local_loss:.10}");
            // s.print_info_extra();
            if loss < 1e-2
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
        println!("residual {:.4}", s.get_residual())
    }
    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_mit_1() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT_simple.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        assert!(!v.is_optimizable());
        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsNa::solvestep(&mut s);
            println!("local_loss {local_loss:.10}");
            // s.print_info_extra();
            if loss < 1e-20
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
    }
    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_mit_2() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT_simple2.g2o".to_string()).unwrap();
        // let v = s.vertices.get_mut(&0).unwrap();
        // v.optimizable(false);
        // assert!(!v.is_optimizable());
        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..7 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsNa::solvestep(&mut s);
            println!("local_loss {local_loss:.10}");
            // s.print_info_extra();
            if loss < 1e-20
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
    }
    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_mit_4() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT4.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        assert!(!v.is_optimizable());
        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..7 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsNa::solvestep(&mut s);
            println!("local_loss {local_loss:.10}");
            // s.print_info_extra();
            if loss < 1e-20
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
    }

    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_sphere_s() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/sphere.g2o".to_string()).unwrap();
        // let v = s.vertices.get_mut(&0).unwrap();
        // v.optimizable(false);
        // assert!(!v.is_optimizable());
        let num_vertices = 300;
        s.vertices.retain(|&key, _value| key < num_vertices);
        s.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < num_vertices
        });
        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        let mut loss = 1e12;
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solve(&mut s);
            println!("local_loss {local_loss:.10}");
            s.print_info_extra();
            if loss < 1e-20
            /*|| local_loss > loss*/
            {
                break;
            } else {
                loss = local_loss;
            }
        }
    }

    #[ignore = "expensive to run"]
    #[test]
    fn mit_edge0() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT_simple.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        assert!(!v.is_optimizable());
        let ii = s.edges[&0].get_vertices();
        let vss = s.query_vertices(&ii);
        let m = s.edges[&0].get_hessian_i(&vss);
        println!("{}", m[0]);
    }

    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_city() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/city10000.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..120 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solve(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }
    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_k00() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/kitti_05.g2o".to_string()).unwrap();
        // let v = s.vertices.get_mut(&0).unwrap();
        // v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let loss = SolverHessianTraitsFaer::solve(&mut s);
            println!("loss {loss:.10}");
            if loss < 1e-3 {
                break;
            }
        }
    }

    #[ignore = "expensive to run"]
    #[test]
    fn check_linearization() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT_simple.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        let mut loss = 1e12;

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");

            let ldense = SolverTraitsNa::linearize(&s);
            let lsparse = SolverTraitsFaer::linearize(&s);

            let lsparse_na = faer_to_na(&lsparse.0);

            assert_matrices_approx_eq!(lsparse_na, ldense.0, 1e-5);
            let loss_local = SolverHessianTraitsFaer::solve(&mut s);
            if loss_local > loss {
                break;
            }
            loss = loss_local;
            println!("loss {loss:.10}");
        }
    }

    #[test]
    fn check_info_matrix() {
        let s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        // let v = s.vertices.get_mut(&0).unwrap();

        // v.optimizable(false);
        for (_key, edge) in s.edges.iter() {
            // Indices of the vertices reported by edge

            let info_i = edge.get_info_sqrt();
            let info = edge.get_info();

            assert_no_nan!(info);
            assert_matrices_approx_eq!(info, &info_i * &info_i, 1e-4);
            assert!(is_symetric_d(&info));
            println!("info{info}");
        }
    }
}
