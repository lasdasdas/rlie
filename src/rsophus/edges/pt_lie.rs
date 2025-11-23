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
pub type PointLieEdge<T> = BaseEdge<PointW<T>, JacobianW<T>, 2, PointLieEdgeMarker>;

impl<LieType, const S1: usize, const S2: usize, const S3: usize, const S4: usize> EdgeTrait
    for BaseEdge<PointW<LieType>, JacobianW<LieType>, 2, PointLieEdgeMarker>
where
    LieType: LieTrait<
            ManifoldT = na::SMatrix<f64, S1, S1>,
            JacobianT = na::SMatrix<f64, S2, S2>,
            TangentT = na::SVector<f64, S3>,
            PointT = na::SVector<f64, S4>,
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

        let v2 = v[1]
            .as_any()
            .downcast_ref::<PointLieVertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<PointW<LieType>>()));

        // let Z = self.data;
        // let z_inv = Z.inverse();
        // let Xi = v1.data;
        // let Xj = v2.data;
        //
        // let A = -z_inv.adjoint();
        // let B = (z_inv * Xi.inverse() * Xj).adjoint();
        //
        // vec![
        //     smatrix_to_dmatrix(A.as_inner()),
        //     smatrix_to_dmatrix(B.as_inner()),
        // ]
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
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<PointW<LieType>>()));

        // let E = self.data.inverse() * v1.data.inverse() * v2.data;
        // let e = E.Log();
        // svec_to_dvec(e.as_inner())
    }
}
