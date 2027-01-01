use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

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
