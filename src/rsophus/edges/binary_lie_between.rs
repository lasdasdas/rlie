#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::edges::edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::vertex::{LieVertex, VertexTrait};

use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;

#[derive(Clone, Copy)]
pub struct BinaryEdgeMarker;

pub type BinaryLieEdgeBetween<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 2, (JacobianW<T>, JacobianW<T>), BinaryEdgeMarker>;
pub type EdgeSE3SE3 = BinaryLieEdgeBetween<SE3>;
pub type EdgeSE2SE2 = BinaryLieEdgeBetween<SE2>;

// Blanket implementation for all Edges 'alla' BetweenJacobian on using manifolds as their internal
// representation
impl<LieType: LieTrait> EdgeTrait for BinaryLieEdgeBetween<LieType> {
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
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let Z = self.data;
        let z_inv = Z.inverse();
        let Xi = v1.data;
        let Xj = v2.data;

        let A = -z_inv.adjoint();
        let B = (z_inv * Xi.inverse() * Xj).adjoint();

        vec![A.to_dm(), B.to_dm()]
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
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let E = self.data.inverse() * (v1.data.inverse() * v2.data);
        // medicion.inv() * X = I
        // SE3 -> 4x4
        // [ 0
        //
        // ]
        let e = E.Log();
        e.to_dv()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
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
            .downcast_ref::<LieVertex<LieType>>()
            .unwrap_or_else(|| {
                panic!(
                    "{} vertex failed to cast",
                    type_name::<LieVertex<LieType>>()
                )
            });

        let Z = self.data;
        let z_inv = Z.inverse();
        let Xi = v1.data;
        let Xj = v2.data;

        let A = -z_inv.adjoint();
        let B = (z_inv * Xi.inverse() * Xj).adjoint();

        self.jacobians.0 = A.into();
        self.jacobians.1 = B.into();
    }
}
