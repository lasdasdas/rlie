#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::vertices::sophus_vertex::{SE3Vertex, VertexTrait};

use crate::sophus_na::lie_types::core::*;
use crate::sophus_na::lie_types::se3::SE3;

#[derive(Copy, Clone)]
pub struct EdgeSE3SE3Marker;
pub type EdgeSE3SE3 = BaseEdge<ManifoldW<SE3>, 6, 7, 2, EdgeSE3SE3Marker>;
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
        let Xi = v1.data;
        let Xj = v2.data;

        let E = Z.inverse() * Xi.inverse() * Xj;
        let e = E.Log();
        let Jr_inv = e.right_jacobian_inv();

        // TODO: adjoint().inverse() =! inverse.adjoint() due to stability issues
        let A = -Jr_inv * (Xi.inverse() * Xj).adjoint().inverse();
        let B = Jr_inv;

        assert_no_nan!(A.as_inner());
        assert_no_nan!(B.as_inner());

        vec![
            smatrix_to_dmatrix(&A.into_inner()),
            smatrix_to_dmatrix(&B.into_inner()),
        ]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 Vertex failed to cast");

        let E = self.data.inverse() * v1.data.inverse() * v2.data;
        let e = E.Log();
        svec_to_dvec(&e.as_inner())
    }
}
