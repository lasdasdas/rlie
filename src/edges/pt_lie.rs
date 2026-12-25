#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{
    AnalyticJacobian, AnalyticMarker, BaseEdge, ResidualKind, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, LieScalar, LieTrait, ManifoldOf, ManifoldW, PointOf,
    PointW, SqMatrixTrait,
};
use crate::lie_types::scalar::Dual;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::{LieVertex, PointLieVertex};

pub type PointLieEdgeMarker = AnalyticMarker<2>;

pub type JTypes<T> = (ActJacobianManifoldW<T>, ActJacobianPointW<T>);
pub type VTypes<T> = (LieVertex<T>, PointLieVertex<T>);

pub type PointLieSE3Edge = PointLieEdge<SE3>;
pub type PointLieSE2Edge = PointLieEdge<SE2>;

/// Represents the constraint of a pose in N-space and a point in N-space
pub type PointLieEdge<T> =
    BaseEdge<PointW<T>, ActJacobianPointW<T>, 2, JTypes<T>, VTypes<T>, PointLieEdgeMarker>;

impl<T, const ID: usize> ResidualKind<VTypes<T>> for AnalyticMarker<ID> where
    T: LieTrait<Of<f64> = T, Scalar = f64>
{
}
impl ResidualKind<VTypes<SE3>> for SE3<Dual> {}
impl ResidualKind<VTypes<SE2>> for SE2<Dual> {}

impl<T, M> TypedEdge<VTypes<T>>
    for BaseEdge<PointW<T>, ActJacobianPointW<T>, 2, JTypes<T>, VTypes<T>, M>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    M: ResidualKind<VTypes<T>>,
{
    fn eval<S: LieScalar>(
        &self,
        (pose, point): &(ManifoldOf<T, S>, PointOf<T, S>),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let offset = self.data.map_scalar(S::from_f64);
        (*point - (*pose * offset)).to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VTypes<T>> for PointLieEdge<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn compute_jacobians_typed(
        &mut self,
        (pose, _point): &(ManifoldW<T>, PointW<T>),
        _storage: &<VTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) {
        self.jacobians.0 = -pose.point_jacobian_wrt_manifold(&self.data);
        self.jacobians.1 = T::ActJacobianPointT::identity().into();
    }
}

impl<T> crate::edges::edge::BoxCopyEdge for PointLieEdge<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + 'static,
{
    fn clone_as_box_edge(&self) -> Box<dyn crate::edges::edge::EdgeTrait> {
        Box::new(self.clone())
    }
}

/// Heterogeneous dual edge: pose vertex (right-perturbed, 6 DoF) plus point
/// vertex (additively perturbed, 3 DoF), producing rectangular 3x6 and 3x3
/// Jacobian blocks via the blanket `AutodiffMarker` impl.
pub type PointLieSE3EdgeAdiff =
    BaseEdge<PointW<SE3>, ActJacobianPointW<SE3>, 2, JTypes<SE3>, VTypes<SE3>, SE3<Dual>>;

crate::impl_box_copy_edge!(PointLieSE3EdgeAdiff);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::lie_types::lie::TangentW;
    use crate::na::types::OVectorf;
    use crate::vertices::vertex::VertexTrait;

    /// Analytic and heterogeneous dual linearizations must agree on both the
    /// 3x6 pose block and the 3x3 point block.
    #[test]
    fn heterogeneous_dual_matches_analytic() {
        let pose = TangentW::<SE3>::na_new([0.3, -0.2, 0.5, 0.1, -0.05, 0.07]).eexp()
            * TangentW::<SE3>::na_new([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).eexp();
        let point = PointW::<SE3>::new(OVectorf::<f64, 3>::new(2.0, -1.5, 4.0));
        let offset = PointW::<SE3>::new(OVectorf::<f64, 3>::new(0.2, 0.1, -0.3));

        let v0 = LieVertex::<SE3>::new(pose, true);
        let v1 = PointLieVertex::<SE3>::new(point, true);
        let vs: [&dyn VertexTrait; 2] = [&v0, &v1];

        let info = ActJacobianPointW::<SE3>::identity();
        let mut analytic = PointLieSE3Edge::new(offset, [0, 1], info);
        let mut autodiff = PointLieSE3EdgeAdiff::new(offset, [0, 1], info);
        analytic.compute_jacobians(&vs);
        autodiff.compute_jacobians(&vs);

        assert!(
            (analytic.get_residual(&vs) - autodiff.get_residual(&vs)).norm() < 1e-10,
            "residual mismatch"
        );
        let a0 = analytic.get_jacobian(0);
        let b0 = autodiff.get_jacobian(0);
        let a1 = analytic.get_jacobian(1);
        let b1 = autodiff.get_jacobian(1);
        assert_eq!(a0.shape(), (3, 6));
        assert_eq!(a1.shape(), (3, 3));
        assert!((&a0 - &b0).abs().max() < 1e-6, "pose block: {a0} vs {b0}");
        assert!((&a1 - &b1).abs().max() < 1e-6, "point block: {a1} vs {b1}");
    }
}
