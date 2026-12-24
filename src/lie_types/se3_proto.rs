//! Prototype: the scalar as an associated type instead of a trait parameter.
//!
//! The Lie type itself is parameterized by its scalar (`SE3Scalar<S>`), and the
//! trait exposes it as `type Scalar`. That keeps every wrapper alias
//! one-argument (`ManifoldW<SE3Scalar>`) while `SE3Scalar<f64>` and
//! `SE3Scalar<Dual>` coexist. This module only carries SE3 so the shape can be
//! reviewed without disturbing the rest of the crate.

use core::marker::PhantomData;

use crate::lie_types::scalar::{Dual, LieScalar};
use crate::na::types::{OMatrixf, OVectorf};

/// Shape of a Lie group with the scalar as an associated type.
pub trait LieScalarType {
    type Scalar: LieScalar;
    type Manifold;
    type Tangent;
    type Algebra;
    type Jacobian;
    type Point;
}

/// SE3 marker parameterized by its scalar.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SE3Scalar<S: LieScalar = f64>(PhantomData<S>);

impl<S: LieScalar> LieScalarType for SE3Scalar<S> {
    type Scalar = S;
    type Manifold = OMatrixf<S, 4, 4>;
    type Tangent = OVectorf<S, 6>;
    type Algebra = OMatrixf<S, 4, 4>;
    type Jacobian = OMatrixf<S, 6, 6>;
    type Point = OVectorf<S, 3>;
}

impl<S: LieScalar> SE3Scalar<S> {
    /// SE3 logarithm, `[ρ; φ]`.
    pub fn log(m: &OMatrixf<S, 4, 4>) -> OVectorf<S, 6> {
        crate::lie_types::se3::se3_log_generic(m)
    }

    /// SE3 exponential of `[ρ; φ]`.
    pub fn exp(xi: &OVectorf<S, 6>) -> OMatrixf<S, 4, 4> {
        crate::lie_types::se3::se3_exp_generic(xi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lie_types::lie::ManifoldW;
    use crate::lie_types::se3::SE3;

    fn pose(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> ManifoldW<SE3> {
        SE3::from_xyzrpy(x, y, z, roll, pitch, yaw)
    }

    /// The associated-type path must reproduce the existing f64 implementation.
    #[test]
    fn proto_matches_the_f64_impl() {
        let p = pose(0.3, -0.2, 0.5, 0.1, -0.05, 0.2);
        let ours = SE3Scalar::<f64>::log(p.as_inner());
        let reference = p.llog();
        for i in 0..6 {
            assert!(
                (ours[i] - reference.as_inner()[i]).abs() < 1.0e-9,
                "[{i}] {} vs {}",
                ours[i],
                reference.as_inner()[i]
            );
        }
        // And back through exp.
        let round_trip = SE3Scalar::<f64>::exp(&ours);
        assert!((round_trip - *p.as_inner()).norm() < 1.0e-9);
    }

    /// The point of the design: both scalars coexist and the alias stays
    /// one-argument.
    #[test]
    fn f64_and_dual_coexist() {
        let _: SE3Scalar<f64> = SE3Scalar::default();
        let _: SE3Scalar<Dual> = SE3Scalar::default();
    }

    /// A dual evaluation differentiates the same log code.
    #[test]
    fn dual_log_has_the_analytic_derivative() {
        let p = pose(0.2, 0.1, -0.3, 0.02, 0.03, -0.01);
        // Perturb tangent component k and compare the dual derivative with a
        // central difference of the f64 path.
        for k in 0..6 {
            let mut delta = OVectorf::<Dual, 6>::from_fn(|i, _| {
                if i == k {
                    Dual::seed(0.0)
                } else {
                    Dual::constant(0.0)
                }
            });
            let base_dual = p.as_inner().map(Dual::constant);
            let perturbed = base_dual * SE3Scalar::<Dual>::exp(&delta);
            let dual_log = SE3Scalar::<Dual>::log(&perturbed);

            let eps = 1.0e-6;
            delta = OVectorf::<Dual, 6>::from_fn(|i, _| {
                if i == k {
                    Dual::constant(eps)
                } else {
                    Dual::constant(0.0)
                }
            });
            let step = crate::lie_types::se3::se3_exp_generic(&delta.map(|d| d.re));
            let back = crate::lie_types::se3::se3_exp_generic(&(-delta.map(|d| d.re)));
            let plus = ManifoldW::<SE3>::na_new(*p.as_inner() * step);
            let minus = ManifoldW::<SE3>::na_new(*p.as_inner() * back);
            let numeric = (plus.llog().into_inner() - minus.llog().into_inner()) / (2.0 * eps);

            for row in 0..6 {
                assert!(
                    (dual_log[row].eps - numeric[row]).abs() < 1.0e-5,
                    "k={k} row={row}: {} vs {}",
                    dual_log[row].eps,
                    numeric[row]
                );
            }
        }
    }
}
