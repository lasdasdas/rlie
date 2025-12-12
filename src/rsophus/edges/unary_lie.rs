#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::edges::edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::vertex::{BaseVertex, VertexTrait};

use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;

#[derive(Clone, Copy)]
pub struct UnaryEdgeMarker;

pub type UnaryLieEdge<T> =
    BaseEdge<ManifoldW<T>, JacobianW<T>, 1, (JacobianW<T>,), UnaryEdgeMarker>;
pub type EdgeSE3Unary = UnaryLieEdge<SE3>;
pub type EdgeSE2Unary = UnaryLieEdge<SE2>;

type Vertex<LieTypeHere> = BaseVertex<ManifoldW<LieTypeHere>, LieTypeHere>;
impl<LieType: LieTrait> EdgeTrait for UnaryLieEdge<LieType> {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let Z = self.data;
        let Xi = v1.data;

        let E = Z.inverse() * Xi;
        let e = E.Log();
        let Jr_inv = e.right_jacobian_inv();

        let B = Jr_inv;

        vec![B.to_dm()]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let E = self.data.inverse() * v1.data;
        let e = E.Log();

        e.to_dv()
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let Z = self.data;
        let Xi = v1.data;

        let E = Z.inverse() * Xi;
        let e = E.Log();
        let Jr_inv = e.right_jacobian_inv();

        let B = Jr_inv;
        self.jacobians.0 = B;
    }
}
