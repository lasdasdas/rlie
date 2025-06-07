#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::svec_to_dvec;
use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::lie_types::se3::SE3;
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

#[derive(Clone)]
pub struct EdgeSE3Marker;
pub type EdgeSE3 = BaseEdge<na::SMatrix<f64, 6, 1>, 6, EdgeSE3Marker>;
impl EdgeTrait for EdgeSE3 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let _se3_vertex = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        // // Eqn  177 from "AMicroLietheory"
        // Rb =
        // let j1 = na::SMatrix::<f64, 6, 6>::zeros();
        //
        // // Eqn  178 from "AMicroLietheory"
        // let j2 = na::DMatrix::identity(6, 6);

        // vec![smatrix_to_dmatrix(&j1), j2]
        unimplemented!();
    }
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let se3_vertex = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");
        //Previous implementation
        //let r = se3_vertex.data.get_t() - self.data;
        //Not sure if correct tbh
        let r = SE3::Log(&se3_vertex.data.get_x()) - self.data;

        svec_to_dvec(&r)
    }
}
