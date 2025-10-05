#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
// use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::{BaseEdge, EdgeTrait};
use crate::sophus_na::lie_types::core::*;
use crate::sophus_na::vertices::sophus_vertex::{SE2Vertex, VertexTrait};

use crate::sophus_na::lie_types::se2::SE2;

#[derive(Copy, Clone)]
pub struct EdgeSE2SE2Marker;
pub type EdgeSE2SE2 = BaseEdge<ManifoldW<SE2>, 3, 3, 2, EdgeSE2SE2Marker>;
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

        let A = -z_inv.adjoint();
        let B = (z_inv * Xi.inverse() * Xj).adjoint();

        vec![
            smatrix_to_dmatrix(&A.as_inner()),
            smatrix_to_dmatrix(&B.as_inner()),
        ]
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

        let e = (Z.inverse() * Xi.inverse() * Xj).Log();

        svec_to_dvec(&e.into_inner())
    }
}
