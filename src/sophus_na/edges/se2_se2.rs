#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
// use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE2Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieAdjointTrait, LieCommon, LieTypes};
use crate::sophus_na::lie_types::se2::SE2;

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
        let z_inv = Z.inverse();
        let Xi = v1.data;
        let Xj = v2.data;

        let A = -z_inv.adjoint_matrix();
        let B = (z_inv * Xi.inverse() * Xj).adjoint_matrix();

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

        let e = SE2 {
            data: Z.data.inverse() * Xi.data.inverse() * Xj.data,
        };
        svec_to_dvec(&e.get_t())
    }
}
