#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, BaseEdge, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, LieScalar, LieTrait, ManifoldOf, ManifoldW, PointOf,
    PointW,
};
use crate::lie_types::matrix::SqMatrixTrait;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::{LieVertex, PointLieVertex};

#[derive(Clone, Copy, Debug, Default)]
pub struct PointLieKind;

pub type JacobianTypes<T> = (ActJacobianManifoldW<T>, ActJacobianPointW<T>);
pub type VertexTypes<T> = (LieVertex<T>, PointLieVertex<T>);

pub type PointLieSE3EdgeAnalytic = PointLieEdgeAnalytic<SE3>;
pub type PointLieSE2EdgeAnalytic = PointLieEdgeAnalytic<SE2>;

/// Represents the constraint of a pose in N-space and a point in N-space
pub type PointLieEdgeAnalytic<T> = BaseEdge<
    PointW<T>,
    ActJacobianPointW<T>,
    2,
    JacobianTypes<T>,
    VertexTypes<T>,
    Analytic,
    PointLieKind,
>;

impl<T, Mode> TypedEdge<VertexTypes<T>>
    for BaseEdge<
        PointW<T>,
        ActJacobianPointW<T>,
        2,
        JacobianTypes<T>,
        VertexTypes<T>,
        Mode,
        PointLieKind,
    >
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
    Mode: JacobianMode,
{
    fn eval<S: LieScalar>(
        &self,
        (pose, point): &(ManifoldOf<T, S>, PointOf<T, S>),
        _storage: &<VertexTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) -> na::DVector<S> {
        let offset = (*self.data()).map_scalar(S::from_f64);
        (*point - (*pose * offset)).to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for PointLieEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    fn compute_jacobians_typed(
        &mut self,
        (pose, _point): &(ManifoldW<T>, PointW<T>),
        _storage: &<VertexTypes<T> as VertexTuple>::StorageTuple<'_>,
    ) {
        let data = *self.data();
        let jacobian_0 = -pose.point_jacobian_wrt_manifold(&data);
        let jacobian_1 = T::ActJacobianPointT::identity().into();
        let jacobians = self.jacobians_mut();
        jacobians.0 = jacobian_0;
        jacobians.1 = jacobian_1;
    }
}

/// Heterogeneous dual edge for a right-perturbed pose and an additive point.
///
/// The pose vertex is right-perturbed (6 degrees of freedom) and the point
/// vertex is additively perturbed (3 degrees of freedom), producing
/// rectangular 3x6 and 3x3 Jacobian blocks via the `Autodiff` impl.
pub type PointLieSE3EdgeAutodiff = BaseEdge<
    PointW<SE3>,
    ActJacobianPointW<SE3>,
    2,
    JacobianTypes<SE3>,
    VertexTypes<SE3>,
    Autodiff,
    PointLieKind,
>;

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
        let mut analytic = PointLieSE3EdgeAnalytic::new(offset, [0, 1], info);
        let mut autodiff = PointLieSE3EdgeAutodiff::new(offset, [0, 1], info);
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
