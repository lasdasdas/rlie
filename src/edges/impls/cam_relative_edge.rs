#![allow(clippy::many_single_char_names)]
use nalgebra as na;

use crate::edges::edge::{Analytic, AnalyticJacobian, Autodiff, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{JacobianW, LieScalar, ManifoldW, RealLift, RealPart};
use crate::lie_types::matrix::ToDVector;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::CamVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct CamRelativeKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat = <SE3 as crate::lie_types::lie::LieTrait>::JacobianT;
pub type JacobianTypes = (JacobianW<SE3>, JacobianW<SE3>);
pub type VertexTypes = (CamVertex, CamVertex);

/// Relative pose constraint between two camera vertices.
///
/// Camera vertices store `T_cw`, so the relative pose from keyframe `i` into
/// keyframe `j` is `T_j_i = xj * xi^-1`, and the residual is
/// `log(z^-1 * xj * xi^-1)`. This is the `T_cw` counterpart of the `T_wc`
/// between residual in [`crate::edges::binary_lie_between::BetweenSE3EdgeAnalytic`]; a
/// camera vertex also carries the intrinsics the reprojection edges need, and
/// a graph cannot mix the two vertex types in one edge.
pub type CamRelativeSE3EdgeAnalytic =
    BaseEdge<ManifoldW<SE3>, InfoMat, 2, JacobianTypes, VertexTypes, (Analytic, CamRelativeKind)>;

/// Autodiff variant of [`CamRelativeSE3EdgeAnalytic`].
pub type CamRelativeSE3EdgeAutodiff =
    BaseEdge<ManifoldW<SE3>, InfoMat, 2, JacobianTypes, VertexTypes, (Autodiff, CamRelativeKind)>;

impl<Mode> TypedEdge<VertexTypes>
    for BaseEdge<ManifoldW<SE3>, InfoMat, 2, JacobianTypes, VertexTypes, (Mode, CamRelativeKind)>
where
    Mode: crate::edges::edge::JacobianMode,
{
    fn eval<S: LieScalar + RealLift + RealPart>(
        &self,
        (xi, xj): &(ManifoldW<SE3<S>>, ManifoldW<SE3<S>>),
        _refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let z = (*self.data()).map_scalar(S::from_f64);
        (z.inverse() * (*xj * xi.inverse()))
            .llog()
            .as_inner()
            .to_dvector_s()
    }
}

impl AnalyticJacobian<VertexTypes> for CamRelativeSE3EdgeAnalytic {
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<SE3>, ManifoldW<SE3>),
        _refs: &<VertexTypes as VertexTuple>::RefTuple<'_>,
    ) {
        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xj * xi^-1):
        // both perturbations act on the left of the relative transform through
        // exp(+-Ad_{z^-1 * xj} dx).
        let z = *self.data();
        let z_inverse = z.inverse();
        let error = (z_inverse * (*xj * xi.inverse())).llog();
        let jac = error.left_jacobian_inv() * (z_inverse * *xj).adjoint();
        let jacobians = self.jacobians_mut();
        jacobians.0 = -jac;
        jacobians.1 = jac;
    }
}
