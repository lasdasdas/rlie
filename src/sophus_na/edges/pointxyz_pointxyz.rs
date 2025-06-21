#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::svec_to_dvec;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{PointXYZVertex, VertexTrait};

#[derive(Clone)]
pub struct EdgePointXYZPointXYZMarker;
pub type EdgePointXYZPointXYZ =
    BaseEdge<na::SMatrix<f64, 3, 1>, 3, 2, 3, EdgePointXYZPointXYZMarker>;
impl EdgeTrait for EdgePointXYZPointXYZ {
    fn get_jacobians(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let j1 = na::DMatrix::<f64>::identity(3, 3);
        vec![j1.clone(), j1]
    }
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let pt_vertex1 = v[0]
            .as_any()
            .downcast_ref::<PointXYZVertex>()
            .expect("PointVertex failed to cast");

        let pt_vertex2 = v[0]
            .as_any()
            .downcast_ref::<PointXYZVertex>()
            .expect("PointVertex failed to cast");

        let r = (pt_vertex1.data - pt_vertex2.data) - self.data;
        svec_to_dvec(&r)
    }
}
