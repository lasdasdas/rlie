extern crate nalgebra;
use faer::mat::AsMatMut;
use timed::timed;

use faer::linalg::solvers::{SolveCore, SolveLstsq};
//use faer::sparse::linalg::solvers::Llt;
use faer::sparse::*;

//use faer::traits::pulp::bytemuck::offset_of;
use itertools::izip;
use nalgebra as na;
use std::collections::BTreeMap;

use crate::sophus_na::edges::sophus_edge::EdgeTrait;
use crate::sophus_na::vertices::sophus_vertex::VertexTrait;

use crate::sophus_na::solvers::solver_base::*;
#[cfg(test)]

mod test2 {

    //use faer::linalg::qr::no_pivoting::inverse;
    // use crate::sophus_na::edges::pointxyz_prior::EdgePointXYZ;
    //use crate::sophus_na::edges::se3_prior::EdgeSE3;
    //use crate::sophus_na::edges::pointxyz_pointxyz::EdgePointXYZPointXYZ;
    // use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
    use crate::sophus_na::edges::se3_pointxyz::EdgeSE3Point;
    use crate::sophus_na::lie_types::se3::SE3;
    use crate::sophus_na::lie_types::se3::getsamplepointcloud;
    use crate::sophus_na::utils::produceNoiseGen;
    use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex};

    use super::*;
    fn get_solver() -> SolverBase {
        let mut s = SolverBase::default();

        let x0 = SE3 {
            data: na::Vector6::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };
        let x0_vertex = SE3Vertex::new(x0, false);

        let x1_initialguess = SE3 {
            data: na::Vector6::new(1.0, 1.1, 0.1, 1.0, 1.0, 0.2),
        };
        let x1_vertex_initialguess = SE3Vertex::new(x1_initialguess, true);

        // Dataset creation
        let x1_true = SE3 {
            data: na::Vector6::new(1.0, 1.0, 0.1, 0.1, 0.1, 0.1),
        };

        let Nofpoints = 40;

        let (pts, _pts_trans) = getsamplepointcloud(Nofpoints, x1_true, 0);

        // Optimization starts here
        // SE3 pose 0 (identity) and pose 1
        s.add_vertex(x0_vertex);
        s.add_vertex(x1_vertex_initialguess);

        for i in 0..Nofpoints {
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

            let be = EdgeSE3Point::new(
                pts.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.02),
                vec![0, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be);

            // Point seen from edge1
            let be2 = EdgeSE3Point::new(
                _pts_trans.fixed_view::<1, 3>(i, 0).transpose() + produceNoiseGen::<3, 1>(0.03),
                vec![1, a1],
                na::SMatrix::<f64, 3, 3>::from_diagonal(&na::SVector::<f64, 3>::new(1.0, 1.0, 1.0)),
            );
            s.add_edge(be2);
        }
        s
    }
    #[test]
    fn solversample_both() {
        solversample_na();
        solversample_h_na();
        // solversample_faer();
    }

    #[test]
    fn solversample_na() {
        let mut s = get_solver();
        for i in 0..30 {
            println!("--------------------------na{i}--------------------------");
            //SolverTraitsNa::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.4}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
    }
    #[test]
    fn solversample_h_na() {
        let mut s = get_solver();
        for i in 0..30 {
            println!("--------------------------nah{i}--------------------------");
            //SolverHessianTraitsNa::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.2}", x.view((0, 0), (12, 1)));
        //println!("{:.2}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
    }

    #[test]
    fn solversample_faer() {
        let mut s = get_solver();
        for i in 0..6 {
            println!("--------------------------fa{i}--------------------------");
            //SolverHessianTraitsFaer::solvestep(&mut s);
        }
        let x = s.get_x();
        println!("{:.2}", x.view((0, 0), (12, 1)));
        //println!("{:.2}", s.get_x());
        println!("{:.2}    {:.2}", x.shape().0, x.shape().1);
    }

    #[test]
    fn postest() {
        let prt_pre = SE3 {
            data: na::Vector6::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        };

        let N = 3;

        let (pts, pts_trans) = getsamplepointcloud(N, prt_pre, 1);

        println!("{pts}");
        println!("{pts_trans}");
    }
}
