#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::lie_types::se3::SE3;

use crate::sophus_na::io::sophus_io::IOtag;

#[derive(Clone)]
pub struct EdgeSE3SE3Marker;
pub type EdgeSE3SE3 = BaseEdge<SE3, 6, 7, 2, EdgeSE3SE3Marker>;
impl EdgeTrait for EdgeSE3SE3 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let se3_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let se3_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let E = SE3::from_x(
            &(self.data.inverse().get_x()
                * (se3_vertex1.data.inverse().get_x() * se3_vertex2.data.get_x())),
        );

        let d = SE3::from_x(&(se3_vertex2.data.inverse().get_x() * se3_vertex1.data.get_x()));
        let Erjinv = E.right_jacobian_inv();
        assert_no_nan!(E.get_x());
        assert_no_nan!(d.get_x());
        assert_no_nan!(Erjinv);
        assert_no_nan!(d.adjoint_matrix());

        let j1 = -d.adjoint_matrix() * E.right_jacobian_inv();
        let j2 = E.right_jacobian_inv();

        assert_no_nan!(j1);
        assert_no_nan!(j2);

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let se3_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let se3_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("PointVertex failed to cast");

        let E = SE3::Log(
            &(self.data.inverse().get_x()
                * (se3_vertex1.data.inverse().get_x() * se3_vertex2.data.get_x())),
        );
        svec_to_dvec(&E)
    }
}
impl IOtag for EdgeSE3SE3 {
    fn get_tag() -> String {
        "EDGE_SE3:QUAT".to_string()
    }
}
