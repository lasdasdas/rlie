#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::edge::{BaseEdge, DualAutodiffMarker, EdgeEvaluateTrait};
use crate::lie_types::lie::{JacobianW, ManifoldW, Residual, SqMatrixTrait, TangentW, ToDMatrix};
use crate::lie_types::scalar::LieScalar;
use crate::lie_types::se3::SE3;
use crate::utils::{VertexCastError, try_downcast_vertex};
use crate::vertices::vertex::{LieVertex, VertexTrait};

#[derive(Clone, Copy)]
pub struct AutodiffBetweenTag;
pub type AutodiffBetweenMarker = DualAutodiffMarker<SE3, AutodiffBetweenTag>;

/// Relative pose edge whose Jacobians come from forward-mode automatic
/// differentiation (dual numbers) instead of hand-written derivatives.
///
/// The residual is the same as [`crate::edges::binary_lie_between::EdgeSE3SE3`]:
/// `Log(z⁻¹ · xi⁻¹ · xj)`, with right perturbations `x ← x·exp(δ)`.
pub type AutodiffBetweenSE3Edge = BaseEdge<
    ManifoldW<SE3>,
    JacobianW<SE3>,
    2,
    (JacobianW<SE3>, JacobianW<SE3>),
    AutodiffBetweenMarker,
>;

impl AutodiffBetweenSE3Edge {
    fn vertices<'a>(
        v: &'a [&'a dyn VertexTrait],
    ) -> Result<(&'a LieVertex<SE3>, &'a LieVertex<SE3>), VertexCastError> {
        Ok((
            try_downcast_vertex::<LieVertex<SE3>>(v[0].as_any())?,
            try_downcast_vertex::<LieVertex<SE3>>(v[1].as_any())?,
        ))
    }
}

/// One residual formula for the whole family: f64 for the solver's residual,
/// Dual for the blanket autodiff Jacobian.
impl Residual<SE3> for AutodiffBetweenSE3Edge {
    fn residual<S: LieScalar>(&self, vs: &[ManifoldW<SE3<S>>]) -> TangentW<SE3<S>> {
        let z = ManifoldW::<SE3<S>>::new(self.data.as_inner().map(S::from_f64));
        (z.inverse() * (vs[0].inverse() * vs[1])).llog()
    }
}

impl EdgeEvaluateTrait for AutodiffBetweenSE3Edge {
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let (v1, v2) = Self::vertices(v).unwrap_or_else(|e| panic!("{}", e));
        let error = (self.data.inverse() * (v1.data.inverse() * v2.data)).llog();
        error.to_dv()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::EdgeSE3SE3;
    use crate::edges::edge::ComputeJacobianTrait;

    fn check(z: ManifoldW<SE3>, xi: ManifoldW<SE3>, xj: ManifoldW<SE3>) {
        let information = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);

        let mut analytic = EdgeSE3SE3::new(z, [0, 1], JacobianW::<SE3>::na_new(information));
        analytic.compute_jacobians(&[&v0, &v1]);

        let mut autodiff =
            AutodiffBetweenSE3Edge::new(z, [0, 1], JacobianW::<SE3>::na_new(information));
        autodiff.compute_jacobians(&[&v0, &v1]);

        for i in 0..6 {
            for j in 0..6 {
                let a = analytic.jacobians.0.as_inner()[(i, j)];
                let b = autodiff.jacobians.0.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 0 [{i},{j}]: {a} vs {b}");

                let a = analytic.jacobians.1.as_inner()[(i, j)];
                let b = autodiff.jacobians.1.as_inner()[(i, j)];
                assert!((a - b).abs() < 1.0e-6, "vertex 1 [{i},{j}]: {a} vs {b}");
            }
        }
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
}

crate::impl_box_copy_edge!(AutodiffBetweenSE3Edge);
