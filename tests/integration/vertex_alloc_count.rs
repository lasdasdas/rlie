#[path = "../support/alloc_count.rs"]
mod alloc_count;

#[global_allocator]
static ALLOCATOR: alloc_count::CountingAlloc = alloc_count::CountingAlloc;

use std::sync::atomic::Ordering;

use alloc_count::ALLOC_CALLS;
use nalgebra as na;
use rlie::lie_types::groups::se3::SE3;
use rlie::lie_types::groups::so3::SO3;
use rlie::lie_types::lie::{PointW, TangentW};
use rlie::vertices::vertex::{LieVertex, PointLieVertex, VertexTrait};

#[test]
fn vertex_delta_update_view_does_not_allocate() {
    let mut v = LieVertex::<SE3>::new(
        TangentW::<SE3>::na_new([0.1, -0.2, 0.3, 0.02, 0.01, -0.03]).eexp(),
        true,
    );
    let delta = na::DVector::from_vec(vec![0.01, -0.02, 0.03, 0.04, -0.05, 0.06]);

    // Warm up lazy/wrapper state, then measure repeated borrowed updates.
    v.delta_update_view(delta.as_view());
    ALLOC_CALLS.store(0, Ordering::Relaxed);
    for _ in 0..10 {
        v.delta_update_view(delta.as_view());
    }
    let manifold_calls = ALLOC_CALLS.load(Ordering::Relaxed);
    assert_eq!(
        manifold_calls, 0,
        "manifold delta_update_view allocated {manifold_calls} times"
    );

    let p = PointW::<SO3>::new(na::Vector4::new(1.0, 2.0, 3.0, 1.0));
    let mut pv = PointLieVertex::<SO3>::new(p, true);
    let pdelta = na::DVector::from_vec(vec![0.5, -1.0, 2.0]);
    pv.delta_update_view(pdelta.as_view());

    ALLOC_CALLS.store(0, Ordering::Relaxed);
    for _ in 0..10 {
        pv.delta_update_view(pdelta.as_view());
    }
    let point_calls = ALLOC_CALLS.load(Ordering::Relaxed);
    assert_eq!(
        point_calls, 0,
        "point delta_update_view allocated {point_calls} times"
    );
    assert_eq!(
        pv.data.as_inner()[3],
        1.0,
        "point padding must be preserved"
    );
}
