#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, EdgeTrait};
use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::se3::SE3;
use crate::utils::{VertexCastError, try_downcast_vertex};
use crate::vertices::vertex::{CamVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct CamRelativeEdgeMarker;

/// Relative pose constraint between two camera vertices.
///
/// Same residual as [`crate::edges::binary_lie_between::EdgeSE3SE3`],
/// `log(z^-1 * xi^-1 * xj)`, but over [`CamVertex`] rather than
/// `LieVertex<SE3>`: a camera vertex also carries the intrinsics the
/// reprojection edges need, and a graph cannot mix the two vertex types in one
/// edge.
pub type CamRelativeEdge = BaseEdge<
    ManifoldW<SE3>,
    JacobianW<SE3>,
    2,
    (JacobianW<SE3>, JacobianW<SE3>),
    CamRelativeEdgeMarker,
>;

impl CamRelativeEdge {
    fn cameras<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a CamVertex, &'a CamVertex), VertexCastError> {
        Ok((
            try_downcast_vertex::<CamVertex>(v[0].as_any())?,
            try_downcast_vertex::<CamVertex>(v[1].as_any())?,
        ))
    }
}

impl EdgeTrait for CamRelativeEdge {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v).unwrap_or_else(|e| panic!("{}", e))
    }

    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;
        let error = (self.data.inverse() * (xi.data.inverse() * xj.data)).llog();
        Ok(error.to_dv())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|e| panic!("{}", e));
    }

    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let z = self.data;
        let error = (z.inverse() * (xi.data.inverse() * xj.data)).llog();
        self.jacobians.0 = -(error.left_jacobian_inv() * z.inverse().adjoint());
        self.jacobians.1 = error.right_jacobian_inv();
        Ok(())
    }
}
