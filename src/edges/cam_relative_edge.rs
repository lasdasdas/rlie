#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{AnalyticJacobian, AnalyticMarker, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{JacobianW, LieScalar, ManifoldW, SqMatrixTrait, ToDMatrix};
use crate::lie_types::ops_na::ToDVector;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::CamVertex;

pub type CamRelativeEdgeMarker = AnalyticMarker;

pub type JTypes = (JacobianW<SE3>, JacobianW<SE3>);
pub type VTypes = (CamVertex, CamVertex);

/// Relative pose constraint between two camera vertices.
///
/// Camera vertices store `T_cw`, so the relative pose from keyframe `i` into
/// keyframe `j` is `T_j_i = xj * xi^-1`, and the residual is
/// `log(z^-1 * xj * xi^-1)`. This is the `T_cw` counterpart of the `T_wc`
/// between residual in [`crate::edges::binary_lie_between::BetweenSE3Edge`]; a
/// camera vertex also carries the intrinsics the reprojection edges need, and
/// a graph cannot mix the two vertex types in one edge.
pub type CamRelativeSE3Edge =
    BaseEdge<ManifoldW<SE3>, JacobianW<SE3>, 2, JTypes, VTypes, CamRelativeEdgeMarker>;

impl TypedEdge<VTypes> for CamRelativeSE3Edge {
    fn eval<S: LieScalar>(
        &self,
        (xi, xj): &(ManifoldW<SE3<S>>, ManifoldW<SE3<S>>),
        _storage: &<VTypes as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let z = ManifoldW::<SE3<S>>::new(self.data.as_inner().map(S::from_f64));
        (z.inverse() * (*xj * xi.inverse()))
            .llog()
            .as_inner()
            .to_dvector_s()
    }
}

impl AnalyticJacobian<VTypes> for CamRelativeSE3Edge {
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<SE3>, ManifoldW<SE3>),
        _storage: &<VTypes as VertexTuple>::StorageTuple<'_>,
    ) {
        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xj * xi^-1):
        // both perturbations act on the left of the relative transform through
        // exp(+-Ad_{z^-1 * xj} dx).
        let z = self.data;
        let z_inverse = z.inverse();
        let error = (z_inverse * (*xj * xi.inverse())).llog();
        let jac = error.left_jacobian_inv() * (z_inverse * *xj).adjoint();
        self.jacobians.0 = -jac;
        self.jacobians.1 = jac;
    }
}

crate::impl_box_copy_edge!(CamRelativeSE3Edge);
