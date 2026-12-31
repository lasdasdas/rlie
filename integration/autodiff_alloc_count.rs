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
use rsophus::edges::binary_lie_between::BetweenSE3EdgeAutodiff;
use rsophus::edges::edge::ComputeJacobianTrait;
use rsophus::lie_types::se3::SE3;
use rsophus::vertices::vertex::LieVertex;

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

    // The only remaining allocation is the returned base residual vector.
    // Fixed-size Jacobian blocks and dual residuals stay on the stack.
    assert!(
        calls <= 1,
        "expected no per-block allocations on autodiff relinearization, got {calls} allocations"
    );
}
