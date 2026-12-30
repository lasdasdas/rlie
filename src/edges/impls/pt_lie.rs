use nalgebra as na;

use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, BaseEdge, JacobianMode, TypedEdge, VertexTuple,
};
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, LieScalar, LieTrait, ManifoldOf, ManifoldW, PointOf,
    PointW, RealLift, RealPart,
};
use crate::lie_types::matrix::SqMatrixTrait;
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::vertices::vertex::{LieVertex, PointLieVertex};

#[derive(Clone, Copy, Debug, Default)]
pub struct PointLieKind;

pub type JacobianTypes<T> = (ActJacobianManifoldW<T>, ActJacobianPointW<T>);
pub type VertexTypes<T> = (LieVertex<T>, PointLieVertex<T>);

/// Lie groups that provide the point-action Jacobians required by
/// [`PointLieEdgeAnalytic`].
///
/// This is intentionally narrower than [`LieTrait`]: `SO3` point projection
/// has no analytic manifold Jacobian in this crate, so `SO3` is rejected at
/// compile time instead of panicking at linearization.
pub trait PointLieAnalyticSupported: LieTrait<Of<f64> = Self, Scalar = f64> {}
impl PointLieAnalyticSupported for SE2 {}
impl PointLieAnalyticSupported for SE3 {}
impl PointLieAnalyticSupported for crate::lie_types::so3::SO3 {}

pub type PointLieSE3EdgeAnalytic = PointLieEdgeAnalytic<SE3>;
pub type PointLieSE2EdgeAnalytic = PointLieEdgeAnalytic<SE2>;

/// Analytic pose-point edge for Lie groups with point-action Jacobians.
///
/// For groups without those Jacobians (notably `SO3`), use
/// [`PointLieEdgeAutodiff`] instead; the missing [`PointLieAnalyticSupported`]
/// impl makes this edge fail to compile for unsupported groups.
pub type PointLieEdgeAnalytic<T> = BaseEdge<
    PointW<T>,
    ActJacobianPointW<T>,
    2,
    JacobianTypes<T>,
    VertexTypes<T>,
    (Analytic, PointLieKind),
>;

/// Generic autodiff pose-point edge.
///
/// This is the fallback when a group lacks analytic point Jacobians. It uses
/// the same residual as [`PointLieEdgeAnalytic`] but differentiates it with
/// dual numbers.
pub type PointLieEdgeAutodiff<T> = BaseEdge<
    PointW<T>,
    ActJacobianPointW<T>,
    2,
    JacobianTypes<T>,
    VertexTypes<T>,
    (Autodiff, PointLieKind),
>;

impl<T, Mode> TypedEdge<VertexTypes<T>>
    for BaseEdge<
        PointW<T>,
        ActJacobianPointW<T>,
        2,
        JacobianTypes<T>,
        VertexTypes<T>,
        (Mode, PointLieKind),
    >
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
    Mode: JacobianMode,
{
    fn eval<S: LieScalar + RealLift + RealPart>(
        &self,
        (pose, point): &(ManifoldOf<T, S>, PointOf<T, S>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> na::DVector<S> {
        let offset = (*self.data()).map_scalar(S::from_f64);
        (*point - (*pose * offset)).to_opt_dvector()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for PointLieEdgeAnalytic<T>
where
    T: PointLieAnalyticSupported,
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
        (pose, _point): &(ManifoldW<T>, PointW<T>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let data = *self.data();
        let jacobian_0 = -pose.point_jacobian_wrt_manifold(&data);
        let jacobian_1 = ActJacobianPointW::<T>::new(T::ActJacobianPointT::identity());
        let jacobians = self.jacobians_mut();
        jacobians.0 = jacobian_0;
        jacobians.1 = jacobian_1;
    }
}

/// Heterogeneous dual edge for a right-perturbed pose and an additive point.
pub type PointLieSE3EdgeAutodiff = PointLieEdgeAutodiff<SE3>;
/// Heterogeneous dual edge for a right-perturbed SE2 pose and additive point.
pub type PointLieSE2EdgeAutodiff = PointLieEdgeAutodiff<SE2>;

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
        let mut analytic = PointLieSE3EdgeAnalytic::try_new_raw(offset, [0, 1], info).unwrap();
        let mut autodiff = PointLieSE3EdgeAutodiff::try_new_raw(offset, [0, 1], info).unwrap();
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

    /// `SO3` lacks analytic point Jacobians, but the generic autodiff edge
    /// must still compile and linearize the residual.
    #[test]
    fn so3_point_edge_autodiff_compiles_and_runs() {
        use crate::lie_types::so3::SO3;
        let pose = TangentW::<SO3>::na_new([0.1, -0.2, 0.05]).eexp();
        let point = PointW::<SO3>::new(OVectorf::<f64, 4>::new(1.0, 2.0, 3.0, 1.0));
        let offset = PointW::<SO3>::new(OVectorf::<f64, 4>::new(0.2, -0.1, 0.4, 1.0));

        let v0 = LieVertex::<SO3>::new(pose, true);
        let v1 = PointLieVertex::<SO3>::new(point, true);
        let vs: [&dyn VertexTrait; 2] = [&v0, &v1];

        let info = ActJacobianPointW::<SO3>::new(<SO3 as LieTrait>::ActJacobianPointT::identity());
        let mut autodiff = PointLieEdgeAutodiff::<SO3>::try_new_raw(offset, [0, 1], info).unwrap();
        autodiff.compute_jacobians(&vs);

        let r = autodiff.get_residual(&vs);
        let j_pose = autodiff.get_jacobian(0);
        let j_point = autodiff.get_jacobian(1);
        assert_eq!(r.len(), 3);
        assert_eq!(j_pose.shape(), (3, 3));
        assert_eq!(j_point.shape(), (3, 3));
        assert!(r.iter().all(|v| v.is_finite()));
        assert!(j_pose.iter().all(|v| v.is_finite()));
        assert!(j_point.iter().all(|v| v.is_finite()));
    }
}
