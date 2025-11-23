#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::rsophus::edges::edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::vertex::{BaseVertex, LieVertex, PointLieVertex, VertexTrait};

use crate::rsophus::lie_types::lie::*;

#[derive(Clone, Copy)]
pub struct PointLieEdgeMarker;
pub type PointLieEdge<T> = BaseEdge<PointW<T>, ActJacobianPointW<T>, 2, PointLieEdgeMarker>;

impl<LieType, const S1: usize, const S2: usize, const S3: usize, const S4: usize, const S5: usize>
    EdgeTrait for BaseEdge<PointW<LieType>, ActJacobianPointW<LieType>, 2, PointLieEdgeMarker>
where
    LieType: LieTrait<
            ManifoldT = na::SMatrix<f64, S1, S1>,
            JacobianT = na::SMatrix<f64, S2, S2>,
            ActJacobianManifoldT = na::SMatrix<f64, S2, S5>,
            ActJacobianPointT = na::SMatrix<f64, S5, S5>,
            TangentT = na::SVector<f64, S3>,
            PointT = na::SVector<f64, S4>,
        > + 'static,
    BaseVertex<ManifoldW<LieType>, LieType>: VertexTrait,
{
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .expect("Vertex 0 cast failed");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<PointLieVertex<LieType>>()
            .expect("Vertex 1 cast failed");

        let pose_inv = v1.data.inverse();
        let pt_global = v2.data;
        let pt_local = pose_inv * pt_global;

        let j1 = v1.data.point_jacobian_wrt_manifold(&pt_local);
        let j2 = v1.data.point_jacobian_wrt_point();

        vec![
            smatrix_to_dmatrix(j1.as_inner()),
            smatrix_to_dmatrix(j2.as_inner()),
        ]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .expect("Vertex 0 cast failed");

        let v2 = v[1]
            .as_any()
            .downcast_ref::<PointLieVertex<LieType>>()
            .expect("Vertex 1 cast failed");

        let prediction = v1.data.inverse() * v2.data;
        let error = (prediction.into_inner() - self.data.into_inner())
            .fixed_view::<S5, 1>(0, 0)
            .into_owned();
        svec_to_dvec(&error)
    }
}
