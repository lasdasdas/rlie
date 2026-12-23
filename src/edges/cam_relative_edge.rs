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
/// Camera vertices store `T_cw`, so the relative pose from keyframe `i` into
/// keyframe `j` is `T_j_i = xj * xi^-1`, and the residual is
/// `log(z^-1 * xj * xi^-1)`. This is the `T_cw` counterpart of the `T_wc`
/// between residual in [`crate::edges::binary_lie_between::EdgeSE3SE3`]; a
/// camera vertex also carries the intrinsics the reprojection edges need, and
/// a graph cannot mix the two vertex types in one edge.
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
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        (idx < 2).then(|| std::any::TypeId::of::<CamVertex>())
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v).unwrap_or_else(|e| panic!("{}", e))
    }

    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;
        let error = (self.data.inverse() * (xj.data * xi.data.inverse())).llog();
        Ok(error.to_dv())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|e| panic!("{}", e));
    }

    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), VertexCastError> {
        let (xi, xj) = Self::cameras(v)?;

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xj * xi^-1):
        // both perturbations act on the left of the relative transform through
        // exp(+-Ad_{z^-1 * xj} dx).
        let z = self.data;
        let z_inverse = z.inverse();
        let error = (z_inverse * (xj.data * xi.data.inverse())).llog();
        let jac = error.left_jacobian_inv() * (z_inverse * xj.data).adjoint();
        self.jacobians.0 = -jac;
        self.jacobians.1 = jac;
        Ok(())
    }
}
