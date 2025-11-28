#![allow(dead_code)]
#![allow(non_snake_case)]

use std::any::type_name;
extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::edges::edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::vertex::{LieVertex, PointLieVertex, VertexTrait};

use crate::rsophus::lie_types::lie::*;

#[derive(Clone, Copy)]
pub struct PointLieEdgeMarker;
pub type PointLieEdge<T> = BaseEdge<PointW<T>, ActJacobianPointW<T>, 2, PointLieEdgeMarker>;

impl<LieType: LieTrait> EdgeTrait
    for BaseEdge<PointW<LieType>, ActJacobianPointW<LieType>, 2, PointLieEdgeMarker>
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

        vec![j1.to_dm(), j2.to_dm()]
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
        let error = (v2.data - prediction).to_dv();

        dbg!(&error);
        dbg!(LieType::PTOSIZE);
        let e = error
            .view((0, 0), (LieType::PTOSIZE, 1))
            .column(0)
            .into_owned();
        dbg!(&e);
        e.into()
        // svec_to_dvec(&error)
    }
}
