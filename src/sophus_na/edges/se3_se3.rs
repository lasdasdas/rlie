#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus::sophus_functor::*;
use std::rc::Rc;

#[derive(Clone)]
pub struct EdgeSE3SE3Marker;
pub type EdgeSE3SE3 = BaseEdge<SE3, 6, 7, 2, EdgeSE3SE3Marker>;
impl EdgeTrait for EdgeSE3SE3 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let Z = self.data;
        let z_inv = Z.inverse();
        let Xi = v1.data;
        let Xj = v2.data;

        let E = self.data.inverse() * v1.data.inverse() * v2.data;
        let Jr_inv = E.right_jacobian_inv(); // maps perturbation in SE3 to linearized residual

        // Jacobians w.r.t. vertex i and j
        let A = -Jr_inv * (Xj.inverse() * Xi.inverse()).adjoint_matrix();
        let B = Jr_inv * (Xj.inverse()).adjoint_matrix();

        let A = -z_inv.adjoint_matrix();
        let B = (z_inv * Xi.inverse() * Xj).adjoint_matrix();
        vec![smatrix_to_dmatrix(&A), smatrix_to_dmatrix(&B)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("PointVertex failed to cast");

        let E = self.data.inverse() * v1.data.inverse() * v2.data;

        svec_to_dvec(&E.get_t())
    }
}
