use crate::edges::edge::{AnalyticJacobian, EdgeOf, JacobianMode, TypedEdge, VertexTuple};
use crate::lie_types::lie::{
    JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, RealLift, RealPart, TangentOf,
};
use crate::lie_types::matrix::ToDMatrix;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct UnaryKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat<T> = <T as LieTrait>::JacobianT;
pub type JacobianTypes<T> = (JacobianW<T>,);
pub type VertexTypes<T> = (LieVertex<T>,);

/// Represents the constraint a pose in N-space against its global position.
pub type UnaryEdge<T, Mode> =
    EdgeOf<ManifoldW<T>, InfoMat<T>, 1, JacobianTypes<T>, VertexTypes<T>, Mode, UnaryKind>;

super::common::lie_edge_mode_aliases!(
    UnaryEdge<T, Mode>,
    analytic: UnaryEdgeAnalytic, "Analytic variant of [`UnaryEdge`].",
    autodiff: UnaryEdgeAutodiff, "Autodiff variant of [`UnaryEdge`].",
    se3: UnarySE3EdgeAnalytic, "SE3 unary edge constraint",
    UnarySE3EdgeAutodiff, "SE3 unary edge constraint (autodiff Jacobians).",
    se2: UnarySE2EdgeAnalytic, "SE2 unary edge constraint",
    UnarySE2EdgeAutodiff, "SE2 unary edge constraint (autodiff Jacobians).",
);

impl<T, Mode> TypedEdge<VertexTypes<T>> for UnaryEdge<T, Mode>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + 'static,
    T::JacobianT: ToDMatrix,
    Mode: JacobianMode,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (xi,): &(ManifoldOf<T, S>,),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> TangentOf<T, S> {
        let z = (*self.meas()).map_scalar(S::from_f64);
        (z.inverse() * *xi).llog()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for UnaryEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + 'static,
    T::JacobianT: ToDMatrix,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi,): &(ManifoldW<T>,),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let data = *self.meas();
        let e = (data.inverse() * *xi).llog();
        self.jacobians_mut().0 = e.right_jacobian_inv();
    }
}
