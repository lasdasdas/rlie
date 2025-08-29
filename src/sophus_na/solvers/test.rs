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

use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::io::sophus_io::*;

use crate::sophus_na::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use crate::sophus_na::edges::se2_se2::EdgeSE2SE2;
use crate::sophus_na::edges::se3_se3::{EdgeSE3SE3, EdgeSE3SE3Marker};
use crate::sophus_na::edges::sophus_edge::BaseEdge;

use crate::sophus_na::lie_types::se3::SE3;

use crate::assert_no_nan;
use regex::Regex;
/// A 6x6 `SMatrix` representing the covariance matrix.
pub fn c_cov(sigma_t: f64, sigma_r: f64) -> na::SMatrix<f64, 6, 6> {
    // The translational covariance block is a 3x3 diagonal matrix.
    let cov_t = na::SMatrix::<f64, 3, 3>::from_diagonal_element(sigma_t.powi(2));

    // The rotational covariance block is a 3x3 diagonal matrix.
    let cov_r = na::SMatrix::<f64, 3, 3>::from_diagonal_element(sigma_r.powi(2));

    // Create the full 6x6 block-diagonal matrix.
    let mut covariance_matrix = na::SMatrix::<f64, 6, 6>::zeros();

    // Insert the translational covariance block.
    covariance_matrix.view_mut((0, 0), (3, 3)).copy_from(&cov_t);

    // Insert the rotational covariance block.
    covariance_matrix.view_mut((3, 3), (3, 3)).copy_from(&cov_r);

    covariance_matrix
}

fn get_robot_solver() -> (SolverBase, SolverBase) {
    let mut s_gt = SolverBase::default();
    let mut s = SolverBase::default();

    // First pose is "reference" and is:
    // 1. not optimizable
    // 2. The 0 position
    let mut xt0 = SE3::from_xyzrpy(0.0, 0.0, 0.0, f64::consts::PI, 0.0, 0.0);

    // Xt0 belief is the pose that the robot thinks iter
    // is, basically doing dead reckoning
    let mut xt0_belief = SE3::from_xyzrpy(0.0, 0.0, 0.0, f64::consts::PI, 0.0, 0.0);
    s_gt.add_vertex_i(0, Box::new(SE3Vertex::new(xt0, false)));
    s.add_vertex_i(0, Box::new(SE3Vertex::new(xt0, false)));

    let n_vertices = 50000;

    for i in 1..n_vertices {
        // -----------------------------------------------------------
        // ---------------------  Step 1: the robot moves.
        // -----------------------------------------------------------
        // Sample a random step:
        // with 0.5 with deviation of 0.1 in the translation component
        // with 0.1 with deviation of 0.1 in the rotational component.
        // The noise function is simply used for generating a random pose
        let x_true_arr = produceNoiseB(0.4, 0.01, 0.01, 0.01).transpose();
        let x_true = SE3::from_x(&SE3::Exp(&x_true_arr));

        //My position in t+1 will be:
        let xt1 = xt0 * x_true;

        // -----------------------------------------------------------
        // ---------------------  Step 2: record the "ideal" data.
        // -----------------------------------------------------------
        // Lets add it to the rerefence graph
        s_gt.add_vertex_i(i, Box::new(SE3Vertex::new(xt1, true)));

        // Also as a vertex:
        let xt0inv_xt1 = xt0.inverse() * xt1;
        // let xt0inv_xt1 = x_true; <- this also holds
        let meas = EdgeSE3SE3::new(xt0inv_xt1, vec![i - 1, i], na::Matrix6::<f64>::identity());
        s_gt.add_edge(meas);

        // -----------------------------------------------------------
        // ---------------------  Step 3: generate and recor "measurement" data.
        // -----------------------------------------------------------
        // No "real" data is used here. Only "robot" except for the simulation of
        // the measurement, in which we add noise to the real measurement, just like a sensor

        // x_noise is mean 0 sample with 0.2 noise on the transform and 1e-2 on the
        // rotation
        let sigma_t = 0.1;
        let sigma_r = 0.1;
        let x_noise = produceNoiseB(0.0, sigma_t, 0.0, sigma_r).transpose();

        // The "odometry" sensor reads the true pose + noise
        let x_meas = SE3::from_x(&SE3::Exp(&(x_true_arr + x_noise)));
        // The robot
        let xt1_belief = xt0_belief * x_meas;
        //also: xt
        // Lets add it to the rerefence graph
        s.add_vertex_i(i, Box::new(SE3Vertex::new(xt1_belief, true)));

        // Also as a vertex:
        let xt0inv_xt1 = xt0_belief.inverse() * xt1_belief;
        // let xt0inv_xt1 = x_meas; <- this also holds

        let info = c_cov(sigma_t, sigma_r).try_inverse().unwrap();

        let meas_noise = EdgeSE3SE3Exp::new(xt0inv_xt1, vec![i - 1, i], info);
        s.add_edge(meas_noise);

        // -----------------------------------------------------------
        // ---------------------  Step 4: update for next cycle
        // -----------------------------------------------------------
        xt0 = xt1;
        xt0_belief = xt1_belief;
    }

    // -----------------------------------------------------------
    // ---------------------  Step 5: Generate a loop closures
    // -----------------------------------------------------------

    let m_loop_closures = 15;
    let mut rng = rand::rng();
    // Collect a unique set of size m_loop_closures of indices in range of the
    // vertices (twice of them because we need a from_vertex and a to_vertex)
    let indices = rand::seq::index::sample(&mut rng, n_vertices, 2 * m_loop_closures);

    // converts the unique indices into pairs of indices (new length is lenght/2)
    let index_pairs = indices.iter().zip(indices.iter().skip(1));

    // -----------------------------------------------------------
    // ---------------------  Step 6: Generate data for loop closure
    // -----------------------------------------------------------
    //
    for (i, j) in index_pairs {
        // first we get the real measurement between the two vertices

        let vi = s_gt
            .vertices
            .get(&i)
            .unwrap()
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let vj = s_gt
            .vertices
            .get(&j)
            .unwrap()
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        // Generate a true measurement, also i am putting
        // it in the tangent space just like step 1.
        let x_true_arr = (vi.data.inverse() * vj.data).get_t();

        // Again, some sensor noise
        let sigma_t = 0.1;
        let sigma_r = 0.1;
        let x_noise = produceNoiseB(0.0, sigma_t, sigma_r, 0.1).transpose();
        // Put back from tangent into manifold
        let x_meas = SE3::from_x(&SE3::Exp(&(x_true_arr + x_noise)));

        let info = c_cov(sigma_t, sigma_r).try_inverse().unwrap();
        assert!(is_symetric(&info));
        // Create an edge from the optimization, notice the indices
        // are different.
        let meas_noise = EdgeSE3SE3::new(x_meas, vec![i, j], info);
        s.add_edge(meas_noise);
    }

    (s, s_gt)
}

#[cfg(test)]
mod test_io {

    use crate::{
        assert_matrices_approx_eq,
        sophus_na::utils::{is_symetric, is_symetric_d},
    };

    use super::*;

    #[test]
    fn sparse_test_sim() {
        let s_v = get_robot_solver();
        let mut s = s_v.0;

        let chi2 = s.get_chi2();
        println!("init chi {:.4e}", chi2);
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            SolverHessianTraitsFaer::solvestep(&mut s);
            let chi2 = s.get_chi2();
            println!("chi {:.4e}", chi2);
        }
        println!("residual {:.4}", s.get_residual().norm());
    }

    #[test]
    fn sparse_test_mit() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/MIT.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        let init_loss = s.get_residual().norm();
        println!("init loss {init_loss}");
        for i in 0..20 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solvestep(&mut s);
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
    fn sparse_test_sphere() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/sphere.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);
        println!("innitial chi2 {}", s.get_chi2());

        for i in 0..120 {
            println!("--------------------------na{i}--------------------------");
            let local_loss = SolverHessianTraitsFaer::solvestep(&mut s);
            let chi2 = s.get_chi2();

            println!("local_loss {local_loss:.10}");
            println!("residual {:.4}", s.get_residual().norm());
            println!("chi {:.4}", chi2);

            if chi2 < 772.5 {
                break;
            }
        }
    }

    #[ignore = "expensive to run"]
    #[test]
    fn parse_test_grid() {
        let mut s = parse_to_solver("./src/sophus_na/io/data/tinyGrid3D.g2o".to_string()).unwrap();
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
    fn lin_cmp() {
        let s = parse_to_solver("./src/sophus_na/io/data/MIT_simple.g2o".to_string()).unwrap();

        let (h_sp, _r_sp) = SolverTraitsFaer::linearize(&s);
        let (h_na, _r_na) = SolverHessianTraitsNa::linearize(&s);

        print_sparse_mat(&h_sp);
        assert_matrices_approx_eq!(faer_to_na(&h_sp), h_na, 1e-2);
    }

    #[cfg(test)]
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
                .get_mut(&0)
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
            let local_loss = SolverHessianTraitsFaer::solvestep(&mut s);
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
            let local_loss = SolverHessianTraitsFaer::solvestep(&mut s);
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
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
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
            let loss = SolverHessianTraitsFaer::solvestep(&mut s);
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
            let loss_local = SolverHessianTraitsFaer::solvestep(&mut s);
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
