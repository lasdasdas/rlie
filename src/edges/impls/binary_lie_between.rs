use crate::edges::dual_measurement::DualMeasurement;
use crate::edges::edge::{
    Analytic, AnalyticJacobian, Autodiff, EdgeOf, JacobianMode, ResidualSlice, TypedEdge,
    VertexTuple,
};
use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::lie::{
    JacobianW, LieScalar, LieTrait, ManifoldOf, ManifoldW, RealLift, RealPart, TangentOf,
};
use crate::lie_types::matrix::ToDMatrix;
use crate::vertices::vertex::LieVertex;

#[derive(Clone, Copy, Debug, Default)]
pub struct BetweenKind;

/// Tangent-residual info matrix (`OSIZE x OSIZE`).
pub type InfoMat<T> = <T as LieTrait>::JacobianT;
pub type JacobianTypes<T> = (JacobianW<T>, JacobianW<T>);
pub type VertexTypes<T> = (LieVertex<T>, LieVertex<T>);

/// Represents Manifold-Manifold binary constraints.
pub type BetweenEdge<T, Mode> = EdgeOf<
    DualMeasurement<ManifoldW<T>, JacobianW<T>>,
    InfoMat<T>,
    2,
    JacobianTypes<T>,
    VertexTypes<T>,
    Mode,
    BetweenKind,
>;

/// Analytic variant of [`BetweenEdge`].
pub type BetweenEdgeAnalytic<T> = BetweenEdge<T, Analytic>;

/// Autodiff variant of [`BetweenEdge`].
pub type BetweenEdgeAutodiff<T> = BetweenEdge<T, Autodiff>;

/// SE3-SE3 between edge constraint
pub type BetweenSE3EdgeAnalytic = BetweenEdge<SE3, Analytic>;

/// SE3-SE3 between edge constraint (autodiff Jacobians).
pub type BetweenSE3EdgeAutodiff = BetweenEdge<SE3, Autodiff>;

/// SE2-SE2 between edge constraint
pub type BetweenSE2EdgeAnalytic = BetweenEdge<SE2, Analytic>;

/// SE2-SE2 between edge constraint (autodiff Jacobians).
pub type BetweenSE2EdgeAutodiff = BetweenEdge<SE2, Autodiff>;

impl<T> From<ManifoldW<T>> for DualMeasurement<ManifoldW<T>, JacobianW<T>>
where
    T: LieTrait,
{
    fn from(meas: ManifoldW<T>) -> Self {
        Self::new_with_derived(meas)
    }
}

impl<T> From<DualMeasurement<ManifoldW<T>>> for DualMeasurement<ManifoldW<T>, JacobianW<T>>
where
    T: LieTrait,
{
    fn from(meas: DualMeasurement<ManifoldW<T>>) -> Self {
        Self::new_with_derived(meas.into_meas())
    }
}

impl<T, Mode> TypedEdge<VertexTypes<T>> for BetweenEdge<T, Mode>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + 'static,
    T::JacobianT: ToDMatrix,
    Mode: JacobianMode,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        (xi, xj): &(ManifoldOf<T, S>, ManifoldOf<T, S>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) -> TangentOf<T, S> {
        let z_inv = self
            .meas()
            .meas_inv(|m| m.inverse())
            .map_scalar(S::from_f64);
        (z_inv * (xi.inverse() * *xj)).llog()
    }
}

impl<T> AnalyticJacobian<VertexTypes<T>> for BetweenEdgeAnalytic<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64> + 'static,
    T::JacobianT: ToDMatrix,
{
    fn compute_jacobians_typed(
        &mut self,
        (xi, xj): &(ManifoldW<T>, ManifoldW<T>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) {
        let z_inv = *self.meas().meas_inv(|m| m.inverse());
        let z_inv_adj = *self.meas().derived(|_| z_inv.adjoint());

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let m = z_inv * (xi.inverse() * *xj);
        let err = m.llog();
        let jl_inv = err.left_jacobian_inv();
        let jacobians = self.jacobians_mut();
        jacobians.0 = -(jl_inv * z_inv_adj);
        jacobians.1 = jl_inv * m.adjoint();
    }

    fn compute_residual_and_jacobians_typed(
        &mut self,
        residual: &mut nalgebra::DVector<f64>,
        (xi, xj): &(ManifoldW<T>, ManifoldW<T>),
        _refs: &<VertexTypes<T> as VertexTuple>::RefTuple<'_>,
    ) where
        Self: TypedEdge<VertexTypes<T>>,
    {
        let z_inv = *self.meas().meas_inv(|m| m.inverse());
        let z_inv_adj = *self.meas().derived(|_| z_inv.adjoint());

        // Right perturbation (x <- x * exp(dx)) of e = Log(z^-1 * xi^-1 * xj).
        let m = z_inv * (xi.inverse() * *xj);
        let err = m.llog();
        let values = err.residual_slice();
        if residual.len() == values.len() {
            residual.as_mut_slice().copy_from_slice(values);
        } else {
            *residual = nalgebra::DVector::from_column_slice(values);
        }
        let jl_inv = err.left_jacobian_inv();
        let jacobians = self.jacobians_mut();
        jacobians.0 = -(jl_inv * z_inv_adj);
        jacobians.1 = jl_inv * m.adjoint();
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait, EdgeTraitBase};
    use crate::vertices::vertex::LieVertex;
    use nalgebra as na;

    fn check(z: ManifoldW<SE3>, xi: ManifoldW<SE3>, xj: ManifoldW<SE3>) {
        let information = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);

        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], information).unwrap();
        analytic.compute_jacobians(&[&v0, &v1]);

        let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], information).unwrap();
        autodiff.compute_jacobians(&[&v0, &v1]);

        for i in 0..6 {
            for j in 0..6 {
                let a = analytic.jacobians().0.as_inner()[(i, j)];
                let b = autodiff.jacobians().0.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 0 [{i},{j}]: {a} vs {b}");

                let a = analytic.jacobians().1.as_inner()[(i, j)];
                let b = autodiff.jacobians().1.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 1 [{i},{j}]: {a} vs {b}");
            }
        }
    }

    #[test]
    fn measurement_inverse_is_cached_on_between_edge() {
        let z = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03);
        let xi = SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05);
        let xj = SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02);
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);
        let mut edge =
            BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], na::Matrix6::<f64>::identity()).unwrap();
        assert!(edge.meas().cached_meas_inv().is_none());
        edge.compute_jacobians(&[&v0, &v1]);
        assert!(edge.meas().cached_meas_inv().is_some());
        assert!(edge.meas().cached_derived().is_some());
        edge.set_meas(z);
        assert!(edge.meas().cached_meas_inv().is_none());
        assert!(edge.meas().cached_derived().is_none());
    }

    #[test]
    fn autodiff_matches_analytic_jacobians() {
        check(
            SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03),
            SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05),
            SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02),
        );
    }

    #[test]
    fn autodiff_matches_analytic_jacobians_at_identity() {
        let identity = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        check(identity, identity, identity);
    }

    #[test]
    fn autodiff_matches_analytic_jacobians_with_rotation_only() {
        check(
            SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.1, -0.2, 0.3),
            SE3::from_xyzrpy(0.3, -0.1, 0.2, 0.05, 0.02, -0.01),
            SE3::from_xyzrpy(-0.2, 0.4, 0.1, -0.03, 0.01, 0.06),
        );
    }

    #[test]
    fn autodiff_relinearizes_into_fixed_jacobian_blocks() {
        let z = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03);
        let info = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05), true);
        let v1a = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02), true);
        let v1b = LieVertex::<SE3>::new(SE3::from_xyzrpy(-0.4, 0.3, 0.15, 0.08, -0.05, 0.02), true);

        let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], info).unwrap();
        autodiff.compute_jacobians(&[&v0, &v1a]);
        let first_0 = *autodiff.jacobians().0.as_inner();
        let first_1 = *autodiff.jacobians().1.as_inner();

        autodiff.compute_jacobians(&[&v0, &v1b]);
        let second_0 = *autodiff.jacobians().0.as_inner();
        let second_1 = *autodiff.jacobians().1.as_inner();
        assert!((second_0 - first_0).norm() > 1.0e-6);
        assert!((second_1 - first_1).norm() > 1.0e-6);

        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
        analytic.compute_jacobians(&[&v0, &v1b]);
        assert!((second_0 - *analytic.jacobians().0.as_inner()).norm() < 1.0e-6);
        assert!((second_1 - *analytic.jacobians().1.as_inner()).norm() < 1.0e-6);
    }

    #[test]
    fn fused_analytic_residual_matches_autodiff_and_standalone() {
        let z = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03);
        let info = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05), true);
        let v1 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02), true);
        let verts: Vec<&dyn crate::vertices::vertex::VertexTrait> = vec![&v0, &v1];

        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
        let mut autodiff = BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], info).unwrap();
        analytic.try_compute_jacobians(&verts).unwrap();
        autodiff.try_compute_jacobians(&verts).unwrap();

        let analytic_res = analytic.cached_residual().unwrap();
        let autodiff_res = autodiff.cached_residual().unwrap();
        assert_eq!(analytic_res.len(), 6);
        assert!((analytic_res - autodiff_res).norm() < 1.0e-12);
        let standalone = analytic.try_get_residual(&verts).unwrap();
        assert!((analytic_res - standalone).norm() < 1.0e-12);
    }

    #[test]
    fn fused_analytic_relinearizes_repeatedly() {
        let z = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03);
        let info = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05), true);
        let v1a = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02), true);
        let v1b = LieVertex::<SE3>::new(SE3::from_xyzrpy(-0.4, 0.3, 0.15, 0.08, -0.05, 0.02), true);

        let mut analytic = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
        analytic.compute_jacobians(&[&v0, &v1a]);
        let first_residual = analytic.cached_residual().unwrap().clone();
        let first_j0 = *analytic.jacobians().0.as_inner();
        let first_j1 = *analytic.jacobians().1.as_inner();

        let mut oracle = BetweenSE3EdgeAnalytic::try_new_raw(z, [0, 1], info).unwrap();
        oracle.compute_jacobians(&[&v0, &v1b]);

        analytic.compute_jacobians(&[&v0, &v1b]);
        let second_residual = analytic.cached_residual().unwrap();
        assert!((second_residual - &first_residual).norm() > 1.0e-6);
        assert!((second_residual - oracle.cached_residual().unwrap()).norm() < 1.0e-12);
        assert!(
            (*analytic.jacobians().0.as_inner() - *oracle.jacobians().0.as_inner()).norm()
                < 1.0e-12
        );
        assert!(
            (*analytic.jacobians().1.as_inner() - *oracle.jacobians().1.as_inner()).norm()
                < 1.0e-12
        );

        analytic.compute_jacobians(&[&v0, &v1a]);
        assert!((analytic.cached_residual().unwrap() - &first_residual).norm() < 1.0e-12);
        assert!((*analytic.jacobians().0.as_inner() - first_j0).norm() < 1.0e-12);
        assert!((*analytic.jacobians().1.as_inner() - first_j1).norm() < 1.0e-12);
    }
}
