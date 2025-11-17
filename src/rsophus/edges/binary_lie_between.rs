#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use std::any::type_name;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{smatrix_to_dmatrix, svec_to_dvec};
use crate::assert_no_nan;
use crate::rsophus::edges::rsophus_edge::{BaseEdge, EdgeTrait};
use crate::rsophus::vertices::rsophus_vertex::{BaseVertex, VertexTrait};

use crate::rsophus::lie_types::rsophus_lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;

#[derive(Clone, Copy)]
pub struct BinaryLieEdgeBetween;

pub type EdgeSE3SE3 = BaseEdge<ManifoldW<SE3>, JacobianW<SE3>, 2, BinaryLieEdgeBetween>;
pub type EdgeSE2SE2 = BaseEdge<ManifoldW<SE2>, JacobianW<SE2>, 2, BinaryLieEdgeBetween>;

// Blanket implementation for all Edges 'alla' BetweenJacobian on using manifolds as their internal
// representation
type Vertex<LieTypeHere> = BaseVertex<ManifoldW<LieTypeHere>, LieTypeHere>;

impl<LieType, const S1: usize, const S2: usize, const S3: usize> EdgeTrait
    for BaseEdge<ManifoldW<LieType>, JacobianW<LieType>, 2, BinaryLieEdgeBetween>
where
    LieType: LieTrait<
            ManifoldT = na::SMatrix<f64, S1, S1>,
            JacobianT = na::SMatrix<f64, S2, S2>,
            TangentT = na::SVector<f64, S3>,
        > + 'static,
    BaseVertex<ManifoldW<LieType>, LieType>: VertexTrait,
{
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let v2 = v[1]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let Z = self.data;
        let z_inv = Z.inverse();
        let Xi = v1.data;
        let Xj = v2.data;

        let A = -z_inv.adjoint();
        let B = (z_inv * Xi.inverse() * Xj).adjoint();

        // if self.vertices[0] == 0 && self.vertices[1] == 1 {
        //     println!("Xi{}", Xi.into_inner());
        //     println!("Xj{}", Xj.into_inner());
        //     println!("zinv{}", z_inv.into_inner());
        //     println!("z_inv-adj{}", z_inv.adjoint().into_inner());
        //     let r = self.get_residual(v);
        //     println!("r{}", r);
        //     println!("A{}", A.into_inner());
        //     println!("B{}", B.into_inner());
        //
        //     panic!();
        // }

        vec![
            smatrix_to_dmatrix(&A.as_inner()),
            smatrix_to_dmatrix(&B.as_inner()),
        ]

        // // TODO: adjoint().inverse() =! inverse.adjoint() due to stability issues
        // let A = -Jr_inv * (Xi.inverse() * Xj).adjoint().inverse();
        // let B = Jr_inv;
        //
        // assert_no_nan!(A.as_inner());
        // assert_no_nan!(B.as_inner());
        //
        // vec![
        //     smatrix_to_dmatrix(A.as_inner()),
        //     smatrix_to_dmatrix(B.as_inner()),
        // ]
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let v2 = v[1]
            .as_any()
            .downcast_ref::<Vertex<LieType>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<LieType>>()));

        let E = self.data.inverse() * v1.data.inverse() * v2.data;
        let e = E.Log();
        svec_to_dvec(e.as_inner())
    }
}

impl EdgeTrait for BaseEdge<ManifoldW<SE2>, JacobianW<SE2>, 2, BinaryLieEdgeBetween>
where
    BaseVertex<ManifoldW<SE2>, SE2>: VertexTrait,
{
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        let v1 = v[0]
            .as_any()
            .downcast_ref::<Vertex<SE2>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<SE2>>()));

        let v2 = v[1]
            .as_any()
            .downcast_ref::<Vertex<SE2>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<SE2>>()));

        // TODO: adjoint().inverse() =! inverse.adjoint() due to stability issues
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
            .downcast_ref::<Vertex<SE2>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<SE2>>()));

        let v2 = v[1]
            .as_any()
            .downcast_ref::<Vertex<SE2>>()
            .unwrap_or_else(|| panic!("{} vertex failed to cast", type_name::<Vertex<SE2>>()));

        let E = self.data.inverse() * v1.data.inverse() * v2.data;
        let e = E.Log();
        svec_to_dvec(e.as_inner())
    }
}
