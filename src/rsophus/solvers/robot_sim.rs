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
use rand_distr::num_traits::Inv;
use rand_distr::{Distribution, Normal};
use regex::Regex;

use nalgebra as na;

use crate::assert_no_nan;
use crate::na::types::*;
use crate::rsophus::edges::binary_lie_between::{BinaryLieEdgeBetween, EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::edge::*;
use crate::rsophus::edges::pt_lie::*;
use crate::rsophus::edges::unary_lie::*;
use crate::rsophus::io::*;
use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::ops::*;
use crate::rsophus::lie_types::ops_na::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::lie_types::so3::SO3;
use crate::rsophus::solvers::solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::{is_symetric, produceNoise, produceNoiseB};
use crate::rsophus::vertices::vertex::{
    BaseVertex, LieVertex, PointLieVertex, SE2Vertex, SE3Vertex,
};

trait RandTangentProvider<T: LieTrait> {
    fn rand_tangent_0(sigma_t: f64, sigma_r: f64) -> TangentW<T> {
        Self::rand_tangent(0.0, 0.0, sigma_t, sigma_r)
    }
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<T>;
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<T>;
    fn info(mean_t: f64, sigma_t: f64) -> JacobianW<T>;
    fn info_pt(mean_t: f64, sigma_t: f64) -> ActJacobianPointW<T>;
}
impl RandTangentProvider<SE3> for SE3 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 6, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
        )
        .into()
    }

    fn info(sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let diagonal_elements = OVectorf::<f64, 6>::new(
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_t.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
            sigma_r.inv(),
        );
        let diagonal_matrix = OMatrixf::<f64, 6, 6>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
}

impl RandTangentProvider<SE2> for SE2 {
    fn rand_tangent(mean_t: f64, mean_r: f64, sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 2, 1>::new(normal_t.sample(&mut rng), normal_t.sample(&mut rng)).into()
    }
    fn info(sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_r.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements = OVectorf::<f64, 2>::new(sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 2, 2>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
}

impl RandTangentProvider<SO3> for SO3 {
    fn rand_tangent(_mean_t: f64, mean_r: f64, _sigma_t: f64, sigma_r: f64) -> TangentW<Self> {
        let mut rng = rand::rng();
        let normal_r = Normal::new(mean_r, sigma_r).unwrap();

        OMatrixf::<f64, 3, 1>::new(
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
            normal_r.sample(&mut rng),
        )
        .into()
    }
    fn rand_pt(mean_t: f64, sigma_t: f64) -> PointW<Self> {
        let mut rng = rand::rng();
        let normal_t = Normal::new(mean_t, sigma_t).unwrap();

        OMatrixf::<f64, 4, 1>::new(
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            normal_t.sample(&mut rng),
            1.0,
        )
        .into()
    }
    fn info(_sigma_t: f64, sigma_r: f64) -> JacobianW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_r.inv(), sigma_r.inv(), sigma_r.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
    }
    fn info_pt(sigma_t: f64, _sigma_r: f64) -> ActJacobianPointW<Self> {
        let diagonal_elements =
            OVectorf::<f64, 3>::new(sigma_t.inv(), sigma_t.inv(), sigma_t.inv());
        let diagonal_matrix = OMatrixf::<f64, 3, 3>::from_diagonal(&diagonal_elements);
        diagonal_matrix.into()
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

impl<LieType> SolverFactory<LieType>
where
    LieType: LieTrait,
    LieType: RandTangentProvider<LieType>,
    ManifoldW<LieType>: FromDMatrix,
    PointW<LieType>: FromDMatrix,
    TangentW<LieType>: FromDMatrix,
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
            state_sbr *= x_true;
            sbr.add_vertex(LieVertex::new(state_sbr, true));

            //We add noise to the noised measurement
            let x_meas = x_true * LieType::rand_tangent_0(1e-10, 1e-10).Exp();

            state_s *= x_meas;
            s.add_vertex(LieVertex::new(state_s, true));
            let be = BinaryLieEdgeBetween::<LieType>::new(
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
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

        let mut rng = rand::rng();

        let vertex_ids: Vec<usize> = self.sc.sbr.vertices.keys().cloned().collect();
        let n_vertices = vertex_ids.len();

        assert!(n_vertices > 2 * num_loop_closures);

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
                .expect("Failed to cast lie vertex")
                .data;
            let pose_b = self
                .sc
                .sbr
                .vertices
                .get(&idx_b)
                .unwrap()
                .as_any()
                .downcast_ref::<LieVertex<LieType>>()
                .expect("Failed to cast lie vertex")
                .data;

            let relative_pose_true = pose_a.inverse() * pose_b;

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).Exp();
            let measurement = relative_pose_true * noise_exp;
            let information = LieType::info(sigma_t, sigma_r);

            let edge = BinaryLieEdgeBetween::new(measurement, [idx_a, idx_b], information);

            self.sc.s.add_edge(edge);
            inserted_lp_edges += 1;
        }
    }
    /// Add a INS measurement for all vertices in our trajetory.
    fn add_unary_for_all(&mut self) {
        let scale = 4.0;
        let sigma_t = scale * 1e-1;
        let sigma_r = scale * 1e-2;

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

            let noise_exp = LieType::rand_tangent_0(sigma_t, sigma_r).Exp();

            let measurement = true_pose * noise_exp;

            let information = LieType::info(sigma_t, sigma_r);
            let edge = UnaryLieEdge::new(measurement, [idx], information);

            self.sc.s.add_edge(edge);
        }
    }
    fn get_pose_vertices(&self) -> Vec<usize> {
        let all_vertices: Vec<usize> = self.sc.sbr.vertices.keys().cloned().collect();
        let mut pose_vertices = Vec::<usize>::default();
        for idx in all_vertices {
            let v = self
                .sc
                .sbr
                .vertices
                .get(&idx)
                .expect("Vertex ID from keys must exist")
                .as_any()
                .downcast_ref::<LieVertex<LieType>>();

            if v.is_some() {
                pose_vertices.push(idx);
            }
        }
        pose_vertices
    }
    fn get_manifold(&self, id: usize) -> ManifoldW<LieType> {
        self.sc
            .sbr
            .vertices
            .get(&id)
            .expect("Vertex ID from keys must exist")
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .expect("Failed to downcast vertex to SE3 type")
            .data
    }
    fn add_vertex_observations(&mut self, n_landmarks: usize) {
        let sigma_t = 1e-1;
        let sigma_r = 1e-2;

        let pose_vertices = self.get_pose_vertices();
        let mut rng = rand::rng();

        for _ in 0..n_landmarks {
            let rand_i = rng.random_range(0..pose_vertices.len());
            let idx = pose_vertices[rand_i];

            let pt = LieType::rand_pt(10.0, 0.01);
            let pose = self.get_manifold(idx);
            let pt_global = pose * pt;

            // We insert the point as if we observed it
            let pt_global_meas = pt_global + LieType::rand_pt(sigma_t, sigma_r);

            // Insert ground truth to solver base reference
            self.sc.sbr.add_vertex(PointLieVertex::new(pt_global, true));
            // Insert simulated value in solver
            let vertex_id = self
                .sc
                .s
                .add_vertex(PointLieVertex::new(pt_global_meas, true));

            #[allow(clippy::needless_range_loop)] // I am not doing iterator magic for this
            for j in rand_i.saturating_sub(5)..(rand_i + 5).min(pose_vertices.len()) {
                let local_idx = pose_vertices[j];

                let pose_neighbor = self.get_manifold(local_idx);
                //TODO insert local measurement to base reference
                let pt_local = pose_neighbor.inverse() * pt_global;
                // We insert the point as if we observed it
                let pt_local_meas = pt_local + LieType::rand_pt(sigma_t, sigma_r);
                let information = LieType::info_pt(sigma_t, sigma_r);

                let be = PointLieEdge::<LieType>::new(
                    pt_local_meas,
                    [local_idx, vertex_id],
                    information,
                );

                self.sc.s.add_edge(be);
            }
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
        sf.add_vertex_observations(50);
        println!("init noise is: {}", sf.sc.s.get_chi2());
        let opt_res = <SolverBase as SolverTraits<LM>>::solve_default(&mut sf.sc.s);
    }
    #[test]
    fn robot_se2() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(5000);
        sf.add_random_loop_closures(50);
        sf.add_unary_for_all();
        sf.add_vertex_observations(20);
        println!("init noise is: {}", sf.sc.s.get_chi2());
        let opt_res = <SolverBase as SolverTraits<LM>>::solve_default(&mut sf.sc.s);
    }
    #[test]
    fn constructest() {}

    #[test]
    fn matrix_view() {
        let mut sf = SolverFactory::<SE2>::new_trajectory(4);
        sf.add_random_loop_closures(1);
        sf.sc.s.compute_vertex_map();
        sf.sc.s.compute_edge_map();
        sf.sc.s.build_ws();

        let mat = sf.sc.s.sparse_ws.unwrap().mat;
        dbg!(&mat);
        for t in mat.triplet_iter() {
            assert!(t.row >= t.col)
        }
    }
}
