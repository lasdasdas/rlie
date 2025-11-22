#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::collections::BTreeMap;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

use nalgebra as na;

use crate::assert_no_nan;
use crate::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::edge::BaseEdge;
use crate::rsophus::edges::unary_lie::*;
use crate::rsophus::io::io::*;
use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::solvers::solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use rand::Rng;
use rand::prelude::*;

pub fn get_rand_point() -> PointW<SE3> {
    let mut rng = StdRng::seed_from_u64(0);
    <SE3 as LieTrait>::PointT::new(
        rng.random_range(0.0..10.0),
        rng.random_range(0.0..10.0),
        rng.random_range(0.0..10.0),
        1.0,
    )
    .into()
}

struct SolverFactory {
    s: SolverBase,
    sbr: SolverBase,
}

impl SolverFactory {
    fn new_trajectory(num_poses: usize) -> Self {
        let mut s = SolverBase::default();
        // Base reference
        let mut sbr = SolverBase::default();

        let x0 = ManifoldW::<SE3>::identity();

        let mut state_s = x0;
        // Base reference
        let mut state_sbr = x0;
        let num_poses = 500;

        let start = s.add_vertex(SE3Vertex::new(x0, false)) + 1;
        sbr.add_vertex(SE3Vertex::new(x0, false));
        for i in start..(num_poses + start) {
            //Produce a random step in the robot.
            //x_meas will be the true pose of the robot.
            //x its SE3 representation in step
            //we update state_sbr
            let x_meas_true = produceNoise(1.4, 1e-1);
            let x_true: TangentW<SE3> = x_meas_true.transpose().into();
            let x_true = x_true.Exp();
            state_sbr = state_sbr * x_true;
            sbr.add_vertex(SE3Vertex::new(state_sbr, true));

            //We add noise to the noised measurement
            let x_meas = x_meas_true + produceNoise(0.1, 0.01);
            let x_meas: TangentW<SE3> = x_meas.transpose().into();
            let x_meas = x_meas.Exp();

            state_s = state_s * x_meas;
            s.add_vertex(SE3Vertex::new(state_s, true));
            let be = EdgeSE3SE3::new(
                x_meas,
                [i - 1, i],
                na::SMatrix::<f64, 6, 6>::identity().into(),
            );
            s.add_edge(be);
        }

        SolverFactory { s, sbr }
    }

    /// Add num_loop_closures of loop closure events
    fn add_random_loop_closures(&mut self, num_loop_closures: usize) {
        let mut rng = rand::rng();

        let vertex_ids: Vec<usize> = self.sbr.vertices.keys().cloned().collect();
        let n_vertices = vertex_ids.len();

        // Need at least more than 5 vertices to create the number of loops closures
        assert!(n_vertices > 5 + num_loop_closures);

        let mut inserted_lp_edges = 0;
        let max_attempts = num_loop_closures * 10;

        for _ in 0..max_attempts {
            if inserted_lp_edges >= num_loop_closures {
                break;
            }

            let idx_a = vertex_ids[rng.random_range(0..n_vertices)];
            let idx_b = vertex_ids[rng.random_range(0..n_vertices)];

            if (idx_a as isize - idx_b as isize).abs() < 5 {
                continue;
            }

            type LieVertex<LieTypeHere> = BaseVertex<ManifoldW<LieTypeHere>, LieTypeHere>;
            let pose_a = self
                .sbr
                .vertices
                .get(&idx_a)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<SE3>>()
                .expect("asdf")
                .data;
            let pose_b = self
                .sbr
                .vertices
                .get(&idx_b)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<SE3>>()
                .expect("asdf")
                .data;

            let relative_pose_true = pose_a.inverse() * pose_b;

            let noise_tangent: TangentW<SE3> = produceNoise(0.1, 0.01).transpose().into();
            let noise_exp = noise_tangent.Exp();
            let measurement = relative_pose_true * noise_exp;
            let information = na::SMatrix::<f64, 6, 6>::identity();

            let edge = EdgeSE3SE3::new(measurement, [idx_a, idx_b], information.into());

            self.s.add_edge(edge);
            inserted_lp_edges += 1;
        }
    }
    /// Add a INS measurement for all vertices in our trajetory.
    fn add_unary_for_all(&mut self) {
        let vertex_ids: Vec<usize> = self.sbr.vertices.keys().cloned().collect();

        type LieVertex<LieTypeHere> = BaseVertex<ManifoldW<LieTypeHere>, LieTypeHere>;

        for idx in vertex_ids {
            let true_pose = self
                .sbr
                .vertices
                .get(&idx)
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<SE3>>()
                .expect("Failed to downcast vertex to SE3 type")
                .data;

            let noise_tangent: TangentW<SE3> = produceNoise(0.1, 0.01).transpose().into();
            let noise_exp = noise_tangent.Exp();

            let measurement = true_pose * noise_exp;

            let information = na::SMatrix::<f64, 6, 6>::identity();
            let edge = EdgeSE3Unary::new(measurement, [idx], information.into());

            self.s.add_edge(edge);
        }
    }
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
    fn robot() {
        let mut sf = SolverFactory::new_trajectory(500);
        sf.add_random_loop_closures(5);
        sf.add_unary_for_all();
        let opt_res = <SolverBase as SolverTraits<LM>>::solve_default(&mut sf.s);
    }
}
