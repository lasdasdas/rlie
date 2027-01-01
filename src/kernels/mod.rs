//! Robust kernels for edge residual weighting.
//!
//! Convention: `chi2` passed to [`Kernel::weight`] is the squared Mahalanobis
//! residual energy used by edges: `chi2 = r^T * S * r` (no `0.5` factor).
//! [`crate::edges::edge::EdgeEvaluateTrait::get_chi2`] returns `0.5 * r^T*S*r`
//! for reporting/cost, but kernels receive the un-halved value.

use std::sync::Arc;

pub mod huber;
pub mod l2;

/// Robust kernel weighting contract.
///
/// Implementations must be deterministic and non-panicking for arbitrary `f64`
/// inputs. For invalid inputs (`chi2` non-finite or negative), implementations
/// should return a safe fallback: weight `1.0` and cost `0.0`.
///
/// Thread-safety is **not** required by this trait; graph/edge storage that may
/// be shared across threads uses [`SharedKernel`] (`Arc<dyn Kernel + Send + Sync>`)
/// so future parallel Jacobian computation can read kernels safely.
pub trait Kernel {
    /// Returns the residual weight for a squared Mahalanobis error.
    ///
    /// `chi2` uses the edge convention `r^T * S * r` (without `0.5`).
    /// For invalid inputs (`chi2` non-finite or negative), return `1.0`.
    fn weight(&self, chi2: f64) -> f64;
    /// Returns the robust cost in the same `r^T*S*r` units as `chi2`.
    ///
    /// The graph/edge chi2 reports `0.5 * rho(chi2_unhalved)`.
    /// For invalid inputs (`chi2` non-finite or negative), return `0.0`.
    fn rho(&self, chi2: f64) -> f64;
}

/// Graph-facing kernel handle (`Send + Sync` enforced at storage boundary).
///
/// The bound lives here (not on [`Kernel`]) so graph/edges stay thread-safe for
/// future parallel Jacobian computation while custom kernels can be evaluated
/// sequentially without thread bounds.
pub type SharedKernel = Arc<dyn Kernel + Send + Sync>;

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)] // Exact-value assertions in kernel tests.
    use super::{Kernel, huber::Huber, l2::L2};
    use crate::edges::edge::{ComputeJacobianTrait, EdgeEvaluateTrait};
    use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::lie::{LieTrait, TangentW};
    use crate::vertices::vertex::{LieVertex, VertexTrait};

    #[test]
    fn arc_kernel_clone_preserves_behavior() {
        let k: std::sync::Arc<dyn Kernel> = std::sync::Arc::new(L2);
        let k2 = k.clone();
        assert_eq!(k2.weight(0.0), 1.0);
        assert_eq!(k2.weight(123.0), 1.0);
    }

    #[test]
    fn edge_kernel_uses_unhalved_chi2_and_scales_linear_term() {
        let v0 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            true,
        )) as Box<dyn VertexTrait>;
        let v1 = Box::new(LieVertex::<SE2>::new(
            TangentW::<SE2>::na_new([1.0, 0.0, 0.0]).eexp(),
            true,
        )) as Box<dyn VertexTrait>;
        let verts: Vec<&dyn VertexTrait> = vec![v0.as_ref(), v1.as_ref()];
        let meas = TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(); // large error relative to v1
        let info = <SE2 as LieTrait>::JacobianT::identity();

        let mut no_kernel = BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        no_kernel.compute_jacobians(&verts);
        let r = no_kernel.get_residual(&verts);
        let chi2_unhalved = r.dot(&(info * &r));
        let chi2_reported = no_kernel.get_chi2(&verts);
        assert!(0.5f64.mul_add(-chi2_unhalved, chi2_reported).abs() < 1e-12);

        let mut with_l2 = BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        with_l2.set_kernel(Some(std::sync::Arc::new(L2)));
        with_l2.compute_jacobians(&verts);
        let b0 = no_kernel.try_get_linear_term(&verts).unwrap();
        let b_l2 = with_l2.try_get_linear_term(&verts).unwrap();
        assert!((&b0 - &b_l2).norm() < 1e-12);

        // choose k so that e=sqrt(chi2_unhalved) > k (kernel active)
        let k = (chi2_unhalved.sqrt() * 0.5).max(1e-6);
        let mut with_huber = BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        with_huber.set_kernel(Some(std::sync::Arc::new(Huber::try_new(k).unwrap())));
        with_huber.compute_jacobians(&verts);
        let b_h = with_huber.try_get_linear_term(&verts).unwrap();

        let expected_w = k / chi2_unhalved.sqrt();
        assert!(expected_w < 1.0);
        assert!(
            b0.norm().mul_add(-expected_w, b_h.norm()).abs() < 1e-9,
            "expected scaled norm"
        );
        // inside threshold => no downweight
        let mut huber_inside = BetweenSE2EdgeAnalytic::try_new_raw(meas, [0, 1], info).unwrap();
        huber_inside.set_kernel(Some(std::sync::Arc::new(
            Huber::try_new(chi2_unhalved.sqrt() + 1.0).unwrap(),
        )));
        huber_inside.compute_jacobians(&verts);
        let b_hi = huber_inside.try_get_linear_term(&verts).unwrap();
        assert!((&b0 - &b_hi).norm() < 1e-12);
    }
}
