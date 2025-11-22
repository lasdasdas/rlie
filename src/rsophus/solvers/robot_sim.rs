#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use core::f64;
use std::collections::BTreeMap;
use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::marker::PhantomData;
use std::path::Path;

use rand::Rng;
use rand::prelude::*;
use rand_distr::{Distribution, Normal};
use regex::Regex;

use nalgebra as na;

use crate::assert_no_nan;
use crate::rsophus::edges::binary_lie_between::{BinaryLieEdge, EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::edge::*;
use crate::rsophus::edges::unary_lie::*;
use crate::rsophus::io::io::*;
use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::lie_types::so3::SO3;
use crate::rsophus::solvers::solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::vertex::{BaseVertex, LieVertex, SE2Vertex, SE3Vertex};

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

trait RandTangentProvider<T: LieTrait> {
    fn rand_tangent_0(sigma_t: f64, sigma_r: f64) -> TangentW<T> {
        Self::rand_tangent(0.0, 0.0, sigma_t, sigma_r)
    }
    fn rand_tangent(mean_t: f64, mean_t: f64, sigma_t: f64, sigma_r: f64) -> TangentW<T>;
}
impl RandTangentProvider<SE3> for SE3 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        na::SMatrix::<f64, 6, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
}

impl RandTangentProvider<SE2> for SE2 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        na::SMatrix::<f64, 3, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
}

impl RandTangentProvider<SO3> for SO3 {
    fn rand_tangent(_mean_t: f64, mean_r: f64, _sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        na::SMatrix::<f64, 3, 1>::new(
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
}

struct SolverContainer {
    s: SolverBase,
    sbr: SolverBase,
}

struct SolverFactory<T: LieTrait> {
    sc: SolverContainer,
    _ph: PhantomData<T>,
}
impl<LieType, const OSIZE: usize, const M: usize> SolverFactory<LieType>
where
    LieType: LieTrait<
            TangentT = na::SMatrix<f64, OSIZE, 1>,
            ManifoldT = na::SMatrix<f64, M, M>,
            AlgebraT = na::SMatrix<f64, M, M>,
            JacobianT = na::SMatrix<f64, OSIZE, OSIZE>,
        > + Clone
        + 'static,
    LieType: RandTangentProvider<LieType>, // MarkerT: 'static + Clone,
{
    fn new_trajectory(num_poses: usize) -> Self {
        // type LieVertex<U> = BaseVertex<ManifoldW<U>, U>;
        let mut s = SolverBase::default();
        // Base reference
        let mut sbr = SolverBase::default();

        let x0 = ManifoldW::<LieType>::identity();

        let mut state_s = x0;
        // Base reference
        let mut state_sbr = x0;
        let start = s.add_vertex(LieVertex::new(x0, false)) + 1;
        sbr.add_vertex(LieVertex::new(x0, false));
        for i in start..(num_poses + start) {
            //Produce a random step in the robot.
            //x_meas will be the true pose of the robot.
            //x its SE3 representation in step
            //we update state_sbr
            let x_true = LieType::rand_tangent_0(1.4, 1e-1).Exp();
            state_sbr = state_sbr * x_true;
            sbr.add_vertex(LieVertex::new(state_sbr, true));

            //We add noise to the noised measurement
            let x_meas = x_true * LieType::rand_tangent_0(0.1, 0.01).Exp();

            state_s = state_s * x_meas;
            s.add_vertex(LieVertex::new(state_s, true));
            let be = BinaryLieEdge::<LieType>::new(
                x_meas,
                [i - 1, i],
                LieType::JacobianT::identity().into(),
            );
            s.add_edge(be);
        }

        SolverFactory {
            sc: SolverContainer { s, sbr },
            _ph: PhantomData::<LieType>,
        }
    }

    /// Add num_loop_closures of loop closure events
    fn add_random_loop_closures(&mut self, num_loop_closures: usize) {
        let mut rng = rand::rng();

        let vertex_ids: Vec<usize> = self.sc.sbr.vertices.keys().cloned().collect();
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
                .sc
                .sbr
                .vertices
                .get(&idx_a)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("asdf")
                .data;
            let pose_b = self
                .sc
                .sbr
                .vertices
                .get(&idx_b)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("asdf")
                .data;

            let relative_pose_true = pose_a.inverse() * pose_b;

            let noise_exp = LieType::rand_tangent_0(0.1, 0.01).Exp();
            let measurement = relative_pose_true * noise_exp;
            let information = LieType::JacobianT::identity();

            let edge = BinaryLieEdge::new(measurement, [idx_a, idx_b], information.into());

            self.sc.s.add_edge(edge);
            inserted_lp_edges += 1;
        }
    }
    /// Add a INS measurement for all vertices in our trajetory.
    fn add_unary_for_all(&mut self) {
        let vertex_ids: Vec<usize> = self.sc.sbr.vertices.keys().cloned().collect();

        type LieVertex<LieTypeHere> = BaseVertex<ManifoldW<LieTypeHere>, LieTypeHere>;

        for idx in vertex_ids {
            let true_pose = self
                .sc
                .sbr
                .vertices
                .get(&idx)
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to downcast vertex to SE3 type")
                .data;

            let noise_exp = LieType::rand_tangent_0(0.1, 0.01).Exp();

            let measurement = true_pose * noise_exp;

            let information = LieType::JacobianT::identity();
            let edge = UnaryLieEdge::new(measurement, [idx], information.into());

            self.sc.s.add_edge(edge);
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
    fn robot_se3() {
        let mut sf = SolverFactory::<SE3>::new_trajectory(5000);
        sf.add_random_loop_closures(50);
        sf.add_unary_for_all();
        let opt_res = <SolverBase as SolverTraits<LM>>::solve_default(&mut sf.sc.s);
    }
    #[test]
    fn robot_se2() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(5000);
        sf.add_random_loop_closures(50);
        sf.add_unary_for_all();
        let opt_res = <SolverBase as SolverTraits<LM>>::solve_default(&mut sf.sc.s);
    }
}
