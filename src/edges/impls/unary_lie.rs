use crate::edges::edge::{Analytic, AnalyticJacobian, Autodiff, EdgeOf, TypedEdge, VertexTuple};
use crate::lie_types::lie::{
    JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, RealLift, RealPart, TangentOf,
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
pub type UnaryEdge<T, Mode> =
    EdgeOf<ManifoldW<T>, InfoMat<T>, 1, JacobianTypes<T>, VertexTypes<T>, Mode, UnaryKind>;

/// Analytic variant of [`UnaryEdge`].
pub type UnaryEdgeAnalytic<T> = UnaryEdge<T, Analytic>;

/// Autodiff variant of [`UnaryEdge`].
pub type UnaryEdgeAutodiff<T> = UnaryEdge<T, Autodiff>;

/// SE3 unary edge constraint
pub type UnarySE3EdgeAnalytic = UnaryEdge<SE3, Analytic>;

/// SE3 unary edge constraint (autodiff Jacobians).
pub type UnarySE3EdgeAutodiff = UnaryEdge<SE3, Autodiff>;

/// SE2 unary edge constraint
pub type UnarySE2EdgeAnalytic = UnaryEdge<SE2, Analytic>;

/// SE2 unary edge constraint (autodiff Jacobians).
pub type UnarySE2EdgeAutodiff = UnaryEdge<SE2, Autodiff>;

impl<T, Mode> TypedEdge<VertexTypes<T>> for UnaryEdge<T, Mode>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + Send + Sync + 'static,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix + Send + Sync + 'static,
    T::ManifoldT: Send + Sync + 'static,
    T::TangentT: Send + Sync + 'static,
    T::AlgebraT: Send + Sync + 'static,
    Mode: crate::edges::edge::JacobianMode,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (xi,): &(ManifoldOf<T, S>,),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> TangentOf<T, S> {
        let z = (*self.data()).map_scalar(S::from_f64);
        (z.inverse() * *xi).llog()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for UnaryEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + Send + Sync + 'static,
    T::JacobianT: crate::lie_types::matrix::ToDMatrix + Send + Sync + 'static,
    T::ManifoldT: Send + Sync + 'static,
    T::TangentT: Send + Sync + 'static,
    T::AlgebraT: Send + Sync + 'static,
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
