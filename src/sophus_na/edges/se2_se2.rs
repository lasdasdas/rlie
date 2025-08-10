#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE2Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus::sophus_functor::*;
use crate::sophus_na::lie_types::se2::SE2;
use nalgebra::dvector;
use std::rc::Rc;

#[derive(Clone)]
pub struct EdgeSE2SE2Marker;
pub type EdgeSE2SE2 = BaseEdge<SE2, 3, 3, 2, EdgeSE2SE2Marker>;
impl EdgeTrait for EdgeSE2SE2 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let Z = self.data; // 3x3
        let Xi = v1.data; // 3x3
        let Xj = v2.data; // 3x3

        let Ri = Xi.get_rotation();
        let Rij = Z.get_rotation();

        let ti = Xi.get_translation();
        let tj = Xj.get_translation();

        let Rij_t = Rij.transpose();
        let Ri_t = Ri.transpose();

        let top_left = Rij_t * Ri_t;

        // Is this correct?
        let S = na::Matrix2::<f64>::new(0.0, -1.0, 1.0, 0.0);
        let dRiT_dtheta = -S * Ri_t;

        let dt = tj - ti;

        let top_right_A = Rij_t * (dRiT_dtheta * dt);

        let mut A = na::DMatrix::<f64>::zeros(3, 3);

        A.fixed_view_mut::<2, 2>(0, 0).copy_from(&-top_left);
        A.fixed_view_mut::<2, 1>(0, 2).copy_from(&top_right_A);
        A[(2, 2)] = -1.0;

        let mut B = na::DMatrix::<f64>::zeros(3, 3);

        B.fixed_view_mut::<2, 2>(0, 0).copy_from(&top_left);
        B[(2, 2)] = 1.0;

        vec![A, B]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");
        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let Z = self.data;
        let Xi = v1.data;
        let Xj = v2.data;

        let mut e = SE2::default();

        e.data = Z.data.inverse() * Xi.data.inverse() * Xj.data;

        svec_to_dvec(&e.get_t())
    }
}
