#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{c3to4, c4to3, smatrix_to_dmatrix, svec_to_dvec};
use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, SE3Vertex, VertexTrait};

use crate::sophus_na::lie_types::se3::SE3;

#[derive(Clone)]
pub struct EdgeSE3PointXYZMarker;
pub type EdgeSE3PointXYZ = BaseEdge<na::SMatrix<f64, 3, 1>, 3, 3, 2, EdgeSE3PointXYZMarker>;
impl EdgeTrait for EdgeSE3PointXYZ {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let se3_vertex = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        //TODO, maybe this is wrong because jacobian sould depend
        //on the PointVertex
        //
        let _pt_vertex = v[1]
            .as_any()
            .downcast_ref::<PointXYZVertex>()
            .expect("PointVertex failed to cast");

        let j1 = se3_vertex.data.app_jacobian(&c3to4(&self.data));
        let j2 = se3_vertex.data.get_rotation();

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
    }
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let se3_vertex = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");
        let pt_vertex = v[1]
            .as_any()
            .downcast_ref::<PointXYZVertex>()
            .expect("PointVertex failed to cast");

        let pt_vertex_4 = c3to4(&pt_vertex.data);
        let x = se3_vertex.data.get_x();
        let r = c4to3(&(x * pt_vertex_4)) - self.data;

        svec_to_dvec(&r)
    }
}
