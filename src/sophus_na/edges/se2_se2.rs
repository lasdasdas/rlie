#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE2Vertex, VertexTrait};

use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::lie_types::se2::SE2;

#[derive(Clone)]
pub struct EdgeSE2SE2Marker;
pub type EdgeSE2SE2 = BaseEdge<SE2, 3, 3, 2, EdgeSE2SE2Marker>;
impl EdgeTrait for EdgeSE2SE2 {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let se2_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let se2_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let E = SE2::from_x(
            &(self.data.inverse().get_x()
                * (se2_vertex1.data.inverse().get_x() * se2_vertex2.data.get_x())),
        );

        let d = SE2::from_x(
            &(se2_vertex1.data.inverse().get_x()
                * se2_vertex2.data.get_x()
                * self.data.inverse().get_x()),
        );
        // let Erjinv = E.right_jacobian_inv();
        assert_no_nan!(E.get_x());
        assert_no_nan!(d.get_x());
        // assert_no_nan!(Erjinv);
        assert_no_nan!(d.adjoint_matrix());

        let j1 = -d.right_jacobian_inv();
        let j2 = E.right_jacobian_inv();

        assert_no_nan!(j1);
        assert_no_nan!(j2);

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let se3_vertex1 = v[0]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("SE2 vertex failed to cast");

        let se3_vertex2 = v[1]
            .as_any()
            .downcast_ref::<SE2Vertex>()
            .expect("PointVertex failed to cast");

        let E = SE2::Log(
            &(self.data.inverse().get_x()
                * (se3_vertex1.data.inverse().get_x() * se3_vertex2.data.get_x())),
        );
        svec_to_dvec(&E)
    }
}
