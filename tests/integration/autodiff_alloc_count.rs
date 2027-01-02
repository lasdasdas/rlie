#[path = "../support/alloc_count.rs"]
mod alloc_count;

#[global_allocator]
static ALLOCATOR: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

use std::sync::atomic::Ordering;

use alloc_count::ALLOC_CALLS;
use nalgebra as na;
use rlie::edges::edge::ComputeJacobianTrait;
use rlie::edges::impls::binary_lie_between::BetweenSE3EdgeAutodiff;
use rlie::lie_types::groups::se3::SE3;
use rlie::vertices::vertex::LieVertex;

#[test]
fn autodiff_jacobians_do_not_allocate_jacobian_blocks() {
    let z = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.02, 0.01, -0.03);
    let v0 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.5, 0.1, -0.2, 0.03, -0.02, 0.05), true);
    let v1 = LieVertex::<SE3>::new(SE3::from_xyzrpy(0.2, -0.1, 0.4, -0.01, 0.04, 0.02), true);
    let mut edge =
        BetweenSE3EdgeAutodiff::try_new_raw(z, [0, 1], na::Matrix6::<f64>::identity()).unwrap();

    // Warm the cached linearization so only the repeated linearization path is measured.
    edge.compute_jacobians(&[&v0, &v1]);
    ALLOC_CALLS.store(0, Ordering::Relaxed);
    edge.compute_jacobians(&[&v0, &v1]);
    let calls = ALLOC_CALLS.load(Ordering::Relaxed);

    // Fixed-size Jacobian blocks and dual residuals stay on the stack, and the
    // cached residual buffer is reused across linearizations.
    assert_eq!(
        calls, 0,
        "expected zero allocations on repeated autodiff linearization, got {calls}"
    );
}
