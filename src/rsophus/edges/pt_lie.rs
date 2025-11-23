#![allow(dead_code)]
#![allow(non_snake_case)]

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
            ActJacobianManifoldT = na::SMatrix<f64, S5, S3>,
            ActJacobianPointT = na::SMatrix<f64, S5, S5>,
            JacobianT = na::SMatrix<f64, S2, S2>,
            ManifoldT = na::SMatrix<f64, S1, S1>,
            PointT = na::SVector<f64, S4>,
            TangentT = na::SVector<f64, S3>,
        > + 'static,
    BaseVertex<ManifoldW<LieType>, LieType>: VertexTrait,
{
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        // let v2 = v[1]
        //     .as_any()
        //     .downcast_ref::<PointLieVertex<LieType>>()
        //     .unwrap_or_else(|| {
        //         panic!(
        //             "{} vertex failed to cast",
        //             type_name::<LieVertex<LieType>>()
        //         )
        //     });

        let j1 = -v1.data.point_jacobian_wrt_manifold(&self.data).into_inner();
        let j2 = LieType::ActJacobianPointT::identity();

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let v2 = v[1]
            .as_any()
            .downcast_ref::<PointLieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let prediction = v1.data * self.data;
        let error = (v2.data.into_inner() - prediction.into_inner())
            .fixed_view::<S5, 1>(0, 0)
            .into_owned();
        svec_to_dvec(&error)
    }
}
