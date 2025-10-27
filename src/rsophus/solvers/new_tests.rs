#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use crate::rsophus::solvers::dense_traits::*;
use crate::rsophus::solvers::solver_base::*;
use crate::rsophus::solvers::sparse_traits::*;
use nalgebra as na;

use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::rsophus_vertex::{BaseVertex, SE3Vertex};

use crate::rsophus::edges::binary_lie_between::EdgeSE3SE3;
use crate::rsophus::edges::rsophus_edge::BaseEdge;

use crate::rsophus::lie_types::se3::SE3;

use crate::rsophus::lie_types::rsophus_lie::*;

use crate::assert_no_nan;
use crate::rsophus::lie_types::so3::*;
use regex::Regex;

pub fn c_cov(sigma_t: f64, sigma_r: f64) -> na::SMatrix<f64, 6, 6> {
    let cov_t = na::SMatrix::<f64, 3, 3>::from_diagonal_element(sigma_t.powi(2));
    let cov_r = na::SMatrix::<f64, 3, 3>::from_diagonal_element(sigma_r.powi(2));

    let mut covariance_matrix = na::SMatrix::<f64, 6, 6>::zeros();

    covariance_matrix.view_mut((0, 0), (3, 3)).copy_from(&cov_t);
    covariance_matrix.view_mut((3, 3), (3, 3)).copy_from(&cov_r);
    // covariance_matrix
    na::SMatrix::<f64, 6, 6>::identity()
}

// fn get_robot_solver() -> (SolverBase, SolverBase) {
//     let mut s_gt = SolverBase::default();
//     let mut s = SolverBase::default();
//
//     // First pose is "reference" and is:
//     // 1. not optimizable
//     // 2. The 0 position
//     let mut xt0 = SE3::from_xyzrpy(0.0, 0.0, 0.0, f64::consts::PI, 0.0, 0.0);
//
//     // Xt0 belief is the pose that the robot thinks iter
//     // is, basically doing dead reckoning
//     let mut xt0_belief = SE3::from_xyzrpy(0.0, 0.0, 0.0, f64::consts::PI, 0.0, 0.0);
//     s_gt.add_vertex_i(0, Box::new(SE3Vertex::new(xt0, false)));
//     s.add_vertex_i(0, Box::new(SE3Vertex::new(xt0, false)));
//
//     let n_vertices = 500;
//     let sigma_scale = 1e0;
//
//     for i in 1..n_vertices {
//         // -----------------------------------------------------------
//         // ---------------------  Step 1: the robot moves.
//         // -----------------------------------------------------------
//         // Sample a random step:
//         // with 0.5 with deviation of 0.1 in the translation component
//         // with 0.1 with deviation of 0.1 in the rotational component.
//         // The noise function is simply used for generating a random pose
//         let x_true_arr = produceNoiseB(0.4, 0.01, 0.01, 0.01).transpose();
//         let x_true = SE3::new_t(x_true_arr).Exp();
//
//         //My position in t+1 will be:
//         let xt1 = xt0 * x_true;
//
//         // -----------------------------------------------------------
//         // ---------------------  Step 2: record the "ideal" data.
//         // -----------------------------------------------------------
//         // Lets add it to the rerefence graph
//         s_gt.add_vertex_i(i, Box::new(SE3Vertex::new(xt1, true)));
//
//         // Also as a vertex:
//         let xt0inv_xt1 = xt0.inverse() * xt1;
//         // let xt0inv_xt1 = x_true; <- this also holds
//         let meas = EdgeSE3SE3::new(
//             xt0inv_xt1,
//             [i - 1, i],
//             na::Matrix6::<f64>::identity().into(),
//         );
//         s_gt.add_edge(meas);
//
//         // -----------------------------------------------------------
//         // ---------------------  Step 3: generate and recor "measurement" data.
//         // -----------------------------------------------------------
//         // No "real" data is used here. Only "robot" except for the simulation of
//         // the measurement, in which we add noise to the real measurement, just like a sensor
//
//         // x_noise is mean 0 sample with 0.2 noise on the transform and 1e-2 on the
//         // rotation
//         let sigma_t = 0.1 * sigma_scale;
//         let sigma_r = 0.05 * sigma_scale;
//         let x_noise = produceNoiseB(0.0, sigma_t, 0.0, sigma_r).transpose();
//
//         // The "odometry" sensor reads the true pose + noise
//         let x_meas = SE3::new_t(x_true_arr + x_noise).Exp();
//         // The robot
//         let xt1_belief = xt0_belief * x_meas;
//         //also: xt
//         // Lets add it to the rerefence graph
//         s.add_vertex_i(i, Box::new(SE3Vertex::new(xt1_belief, true)));
//
//         // Also as a vertex:
//         let xt0inv_xt1 = xt0_belief.inverse() * xt1_belief;
//         // let xt0inv_xt1 = x_meas; <- this also holds
//
//         let info = c_cov(sigma_t, sigma_r).try_inverse().unwrap();
//
//         let meas_noise = EdgeSE3SE3::new(xt0inv_xt1, [i - 1, i], info.into());
//         s.add_edge(meas_noise);
//
//         // -----------------------------------------------------------
//         // ---------------------  Step 4: update for next cycle
//         // -----------------------------------------------------------
//         xt0 = xt1;
//         xt0_belief = xt1_belief;
//     }
//
//     // -----------------------------------------------------------
//     // ---------------------  Step 5: Generate a loop closures
//     // -----------------------------------------------------------
//
//     let m_loop_closures = 25;
//     let mut rng = rand::rng();
//     // Collect a unique set of size m_loop_closures of indices in range of the
//     // vertices (twice of them because we need a from_vertex and a to_vertex)
//     let indices = rand::seq::index::sample(&mut rng, n_vertices, 2 * m_loop_closures);
//
//     // converts the unique indices into pairs of indices (new length is lenght/2)
//     let index_pairs = indices.iter().zip(indices.iter().skip(1));
//
//     // -----------------------------------------------------------
//     // ---------------------  Step 6: Generate data for loop closure
//     // -----------------------------------------------------------
//     //
//     for (i, j) in index_pairs {
//         // first we get the real measurement between the two vertices
//
//         let vi = s_gt
//             .vertices
//             .get(&i)
//             .unwrap()
//             .as_any()
//             .downcast_ref::<SE3Vertex>()
//             .expect("SE3 vertex failed to cast");
//
//         let vj = s_gt
//             .vertices
//             .get(&j)
//             .unwrap()
//             .as_any()
//             .downcast_ref::<SE3Vertex>()
//             .expect("SE3 vertex failed to cast");
//
//         // Generate a true measurement, also i am putting
//         // it in the tangent space just like step 1.
//         let x_true_arr = (vi.data.inverse() * vj.data).Log().into_inner();
//
//         // Again, some sensor noise
//         let sigma_t = 0.1 * sigma_scale;
//         let sigma_r = 0.1 * sigma_scale;
//         let x_noise = produceNoiseB(0.0, sigma_t, 0.0, sigma_r).transpose();
//         // Put back from tangent into manifold
//         let x_meas = SE3::new_t(x_true_arr + x_noise).Exp();
//
//         let info = c_cov(sigma_t, sigma_r).try_inverse().unwrap();
//         assert!(is_symetric(&info));
//         // Create an edge from the optimization, notice the indices
//         // are different.
//         let meas_noise = EdgeSE3SE3::new(x_meas, [i, j], info.into());
//         s.add_edge(meas_noise);
//     }
//
//     (s, s_gt)
// }
//
// #[cfg(test)]
// mod test_io {
//
//     use crate::{
//         assert_matrices_approx_eq,
//         rsophus::utils::{is_symetric, is_symetric_d},
//     };
//
//     use super::*;
//
//     #[test]
//     fn sparse_test_sim() {
//         let s_v = get_robot_solver();
//         println!("past solver");
//         let mut s = s_v.0;
//
//         let chi2 = s.get_chi2();
//         println!("init chi {:.4e}", chi2);
//         SolverHessianTraitsFaer::solve(&mut s);
//         let chi2 = s.get_chi2();
//         println!("final chi {:.4e}", chi2);
//     }
// }
