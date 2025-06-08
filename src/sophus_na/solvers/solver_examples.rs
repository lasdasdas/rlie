#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
extern crate nalgebra;
use crate::sophus::sophus_base::*;
use crate::sophus_na::edges::se3_pointxyz::EdgeSE3PointXYZ;
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus_na::lie_types::se3::*;
use rand::Rng;
use rand::prelude::*;
// use crate::sophus_na::solvers::dense_traits::*;
use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::utils::produceNoise;
use crate::sophus_na::utils::*;
// use crate::sophus_na::solvers::solver_base::*;
// use crate::sophus_na::solvers::sparse_traits::*;
// use crate::sophus_na::utils::produceNoiseGen;
use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};
use nalgebra as na;

fn robot_sim() -> (SolverBase, SolverBase) {
    let mut s = SolverBase::default();
    let mut sbr = SolverBase::default();

    let x0 = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

    let mut state_s = x0.get_x();
    let mut state_sbr = x0.get_x();

    let N = 30;
    let Npts = 50;
    let (pts, _pts_trans) = getsamplepointcloud(Npts, x0, 0);

    for i in 0..Npts {
        let a1 = s.add_vertex(PointXYZVertex::new(
            pts.fixed_view::<1, 3>(i, 0).transpose(),
            false,
        ));
        let a1 = sbr.add_vertex(PointXYZVertex::new(
            pts.fixed_view::<1, 3>(i, 0).transpose(),
            false,
        ));
    }

    let start = s.add_vertex(SE3Vertex::new(x0, false)) + 1;
    sbr.add_vertex(SE3Vertex::new(x0, false));
    for i in start..(N + start) {
        //Produce a random step in the robot.
        //x_meas will be the true pose of the robot.
        //x its SE3 representation in step
        //we update state_sbr
        let x_meas_true = produceNoise(0.4, 0.1);
        let x_true = SE3::from_xyzrpy_v(&x_meas_true);
        state_sbr = SE3::inner_composition(&state_sbr, &x_true.get_x());
        sbr.add_vertex(SE3Vertex::new(SE3::from_x(&state_sbr), true));

        //We add noise to the noised measurement
        let x_meas = x_meas_true + produceNoise(0.01, 0.001);
        let x = SE3::from_xyzrpy_v(&x_meas);
        state_s = SE3::inner_composition(&state_s, &x.get_x());
        s.add_vertex(SE3Vertex::new(SE3::from_x(&state_s), true));
        let be = EdgeSE3SE3::new(
            x.get_t(),
            vec![i - 1, i],
            na::SMatrix::<f64, 6, 6>::from_diagonal(&na::SVector::<f64, 6>::new(
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            )),
        );

        // Sample 3 random points
        let local_pts = x_true.apply_n(&pts);

        let mut rng = StdRng::seed_from_u64(0);
        let sample_size = 35;
        let results = rand::seq::index::sample(&mut rng, Npts, sample_size);
        for j in results {
            let be = EdgeSE3PointXYZ::new(
                pts.fixed_view::<1, 3>(j, 0).transpose() + produceNoiseGen::<3, 1>(0.001),
                vec![i, j],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be);
        }
    }

    (s, sbr)
}

#[cfg(test)]
mod test2 {

    use crate::sophus_na::edges::se3_pointxyz::EdgeSE3PointXYZ;
    use crate::sophus_na::lie_types::se3::SE3;

    use crate::sophus_na::lie_types::se3::*;
    use crate::sophus_na::solvers::dense_traits::*;
    use crate::sophus_na::solvers::solver_base::*;
    use crate::sophus_na::solvers::sparse_traits::*;
    use crate::sophus_na::utils::produceNoiseGen;
    use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};
    use nalgebra as na;

    use super::robot_sim;

    fn get_solver() -> SolverBase {
        let mut s = SolverBase::default();

        let x0 = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);

        let x0_vertex = SE3Vertex::new(x0, false);

        let x1_initialguess = SE3::from_xyzrpy(1.0, 1.1, 0.1, 1.0, 1.0, 0.2);
        let x1_vertex_initialguess = SE3Vertex::new(x1_initialguess, true);

        // Dataset creation
        let x1_true = SE3::from_xyzrpy(1.0, 1.1, 0.1, 1.0, 1.0, 0.2);

        let n = 40;

        let (pts, pts_trans) = getsamplepointcloud(n, x1_true, 0);

        // Optimization starts here
        // SE3 pose 0 (identity) and pose 1
        s.add_vertex(x0_vertex);
        s.add_vertex(x1_vertex_initialguess);

        for i in 0..n {
            // An optimizable vertex for each point

            let a1 = s.add_vertex(PointXYZVertex::new(
                pts.fixed_view::<1, 3>(i, 0).transpose(),
                true,
            ));
            // s.add_edge(EdgePointXYZ::new(
            //     pts.fixed_view::<1, 3>(i, 0).transpose(),
            //     vec![a1],
            //     1.0 * na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(
            //         1.0, 1.0, 1.0,
            //     )),
            // ));

            let be = EdgeSE3PointXYZ::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.2),
                vec![0, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be);

            // Point seen from edge1
            let be2 = EdgeSE3PointXYZ::new(
                pts_trans.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.3),
                vec![1, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be2);
        }
        s
    }
    #[test]
    fn solversample_all() {
        solversample_na();
        solversample_h_na();
        solversample_faer();
    }

    #[test]
    fn solversim_na() {
        let (mut s, sbr) = robot_sim();
        let mut noise = 0.0;
        for i in 0..30 {
            println!("--------------------------na{i}--------------------------");
            noise = SolverTraitsNa::solvestep(&mut s);
        }
        s.print_info();
        println!("--------------------------other--------------------------");
        sbr.print_info();
    }

    #[test]
    fn solversim_faer() {
        let (mut s, sbr) = robot_sim();
        //let mut noise = 0.0;
        for i in 0..30 {
            println!("--------------------------na{i}--------------------------");
            let noise = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("{noise}");
        }
        // s.print_info();
        println!("--------------------------other--------------------------");
        // sbr.print_info();
    }

    #[test]
    fn solversample_na() {
        let mut s = get_solver();
        let mut noise = 0.0;
        for i in 0..30 {
            println!("--------------------------na{i}--------------------------");
            noise = SolverTraitsNa::solvestep(&mut s);
        }
        s.print_info();
    }
    #[test]
    fn solversample_h_na() {
        let mut s = get_solver();
        for i in 0..30 {
            println!("--------------------------nah{i}--------------------------");
            SolverHessianTraitsNa::solvestep(&mut s);
        }
        //s.print_info();
    }

    #[test]
    fn solversample_faer() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------fa{i}--------------------------");
            SolverHessianTraitsFaer::solvestep(&mut s);
        }
        //s.print_info();
    }
}
