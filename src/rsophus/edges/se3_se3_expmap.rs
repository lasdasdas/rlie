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

#[derive(Clone)]
pub struct EdgeSE3SE3ExpMarker;
pub type EdgeSE3SE3Exp = BaseEdge<SE3, 6, 7, 2, EdgeSE3SE3ExpMarker>;
impl EdgeTrait for EdgeSE3SE3Exp {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let zi = self.data.inverse();

        let Xi = v1.data;
        let Xj = v2.data;
        let E = v2.data.inverse() * zi * v1.data;

        let A = (Xj.inverse() * zi).adjoint_matrix();
        let B = -(Xi.inverse() * zi.inverse()).adjoint_matrix();

        assert_no_nan!(A);
        assert_no_nan!(B);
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

        let zi = self.data.inverse();

        let E = v2.data.inverse() * zi * v1.data;
        let e = E.LogD();
        svec_to_dvec(&e)
    }
}
