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

        let Z = self.data;
        let Zinv = self.data.inverse();
        let Xi = v1.data; // Pose i
        let Xj = v2.data; // Pose j
        let mut e = SE2::default();
        e.data = Z.data.inverse() * Xi.data.inverse() * Xj.data;

        let A = -Zinv.adjoint_matrix();
        let B = e.adjoint_matrix();

        let Xi = v1.data; // Pose i
        let Xj = v2.data; // Pose j
        //
        // Jacobian with respect to Xi is -Ad(Z^-1)
        let T_intermediate_A = Z.inverse();
        let A = -T_intermediate_A.adjoint_matrix();

        // Jacobian with respect to Xj is Ad(Z^-1 * Xi^-1 * Xj)
        let T_intermediate_B = T_intermediate_A * Xi.inverse() * Xj;
        let B = T_intermediate_B.adjoint_matrix();

        vec![smatrix_to_dmatrix(&A), smatrix_to_dmatrix(&B)]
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
