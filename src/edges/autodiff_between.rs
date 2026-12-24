#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]
#![allow(clippy::many_single_char_names)]
extern crate nalgebra;
use nalgebra as na;

use crate::edges::binary_lie_between::{JTypes, VTypes};
use crate::edges::edge::BaseEdge;
use crate::lie_types::lie::{JacobianW, ManifoldW, SqMatrixTrait};
use crate::lie_types::scalar::Dual;
use crate::lie_types::se3::SE3;

/// Relative pose edge whose Jacobians come from forward-mode automatic
/// differentiation (dual numbers) instead of hand-written derivatives.
///
/// The residual is the same as [`crate::edges::binary_lie_between::BetweenSE3Edge`]:
/// `Log(z⁻¹ · xi⁻¹ · xj)`, with right perturbations `x ← x·exp(δ)`.
pub type BetweenSE3EdgeAdiff =
    BaseEdge<ManifoldW<SE3>, JacobianW<SE3>, 2, JTypes<SE3>, VTypes<SE3>, SE3<Dual>>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edges::binary_lie_between::BetweenSE3Edge;
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
    use crate::vertices::vertex::LieVertex;

    fn check(z: ManifoldW<SE3>, xi: ManifoldW<SE3>, xj: ManifoldW<SE3>) {
        let information = na::Matrix6::<f64>::identity();
        let v0 = LieVertex::<SE3>::new(xi, true);
        let v1 = LieVertex::<SE3>::new(xj, true);

        let mut analytic = BetweenSE3Edge::new(z, [0, 1], JacobianW::<SE3>::na_new(information));
        analytic.compute_jacobians(&[&v0, &v1]);

        let mut autodiff =
            BetweenSE3EdgeAdiff::new(z, [0, 1], JacobianW::<SE3>::na_new(information));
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

crate::impl_box_copy_edge!(BetweenSE3EdgeAdiff);
