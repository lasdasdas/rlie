use nalgebra as na;

use crate::edges::edge::{Analytic, AnalyticJacobian, Autodiff, BaseEdge, TypedEdge, VertexTuple};
use crate::lie_types::lie::{
    JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, RealLift, RealPart,
};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnaryKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat<T> = <T as LieTrait>::JacobianT;
pub type JacobianTypes<T> = (JacobianW<T>,);
pub type VertexTypes<T> = (LieVertex<T>,);

/// Represents the constraint a pose in N-space against its global position.
pub type UnaryEdgeAnalytic<T> =
    BaseEdge<ManifoldW<T>, InfoMat<T>, 1, JacobianTypes<T>, VertexTypes<T>, (Analytic, UnaryKind)>;

/// Autodiff variant of [`UnaryEdgeAnalytic`].
pub type UnaryEdgeAutodiff<T> =
    BaseEdge<ManifoldW<T>, InfoMat<T>, 1, JacobianTypes<T>, VertexTypes<T>, (Autodiff, UnaryKind)>;

/// SE3 unary edge constraint
pub type UnarySE3EdgeAnalytic = UnaryEdgeAnalytic<SE3>;

/// SE2 unary edge constraint
pub type UnarySE2EdgeAnalytic = UnaryEdgeAnalytic<SE2>;

impl<T, Mode> TypedEdge<VertexTypes<T>>
    for BaseEdge<ManifoldW<T>, InfoMat<T>, 1, JacobianTypes<T>, VertexTypes<T>, (Mode, UnaryKind)>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
    Mode: crate::edges::edge::JacobianMode,
{
    fn eval<S: LieScalar + RealLift + RealPart>(
        &self,
        (xi,): &(ManifoldOf<T, S>,),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let z = (*self.data()).map_scalar(S::from_f64);
        (z.inverse() * *xi).llog().to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for UnaryEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    T::ActJacobianManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::ActJacobianPointT: crate::lie_types::matrix::ToDMatrix,
    T::AlgebraT: crate::lie_types::matrix::ToDMatrix,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix,
    T::ManifoldT: crate::lie_types::matrix::ToDMatrix,
    T::PointT: crate::lie_types::matrix::ToDMatrix,
    T::TangentT: crate::lie_types::matrix::ToDMatrix,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi,): &(ManifoldW<T>,),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let data = *self.data();
        let e = (data.inverse() * *xi).llog();
        self.jacobians_mut().0 = e.right_jacobian_inv();
    }
}
