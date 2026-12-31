//! Minimal custom Lie-group example: a 6D Euclidean/additive group (`R^6`).
//!
//! This demonstrates the minimum pieces needed to plug a custom group into rsophus:
//! - implement `LieTrait` for your scalar-generic group type
//! - choose a `CompositionT` (here: additive)
//! - set `SHAPE_CONTRACT` to `assert_lie_shapes_all::<Self>()` (checks f64/dual instantiations)
//! - use wrapper APIs (`ManifoldW`, `TangentW`) for exp/log/update operations
//!
//! Note: `LieTrait` storage is fixed-shape and scalar-generic, but manifold
//! storage is representation-specific: matrix groups typically use square
//! matrices, while vector manifolds (e.g. Euclidean/additive states) may use
//! vectors. This demo intentionally uses a matrix-shaped manifold to show the
//! general wrapper plumbing; a vector-manifold implementation is also possible.

use nalgebra as na;
use rsophus::lie_types::composition::CompositionAdditive;
use rsophus::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use rsophus::lie_types::scalar::{LieScalar, RealLift, RealPart};

/// Custom additive Lie group: R^6 (Euclidean vector space with +).
#[derive(Clone, Copy, Debug, Default)]
struct R6<S: LieScalar + RealLift + RealPart = f64>(std::marker::PhantomData<S>);

fn vec6_to_mat6<S: LieScalar>(v: &na::SMatrix<S, 6, 1>) -> na::SMatrix<S, 6, 6> {
    let mut m = na::SMatrix::<S, 6, 6>::zeros();
    m.fixed_view_mut::<6, 1>(0, 0).copy_from(v);
    m
}
fn mat6_to_vec6<S: LieScalar>(m: &na::SMatrix<S, 6, 6>) -> na::SMatrix<S, 6, 1> {
    m.fixed_view::<6, 1>(0, 0).into_owned()
}

impl<S: LieScalar + RealLift + RealPart> LieTrait for R6<S> {
    type Scalar = S;
    type Of<T: LieScalar + RealLift + RealPart> = R6<T>;

    type ActJacobianManifoldT = na::SMatrix<S, 6, 6>;
    type ActJacobianPointT = na::SMatrix<S, 6, 6>;
    type AlgebraT = na::SMatrix<S, 6, 6>;
    type JacobianT = na::SMatrix<S, 6, 6>;
    type ManifoldT = na::SMatrix<S, 6, 6>;
    type PointT = na::SMatrix<S, 6, 1>;
    type TangentT = na::SMatrix<S, 6, 1>;

    type CompositionT = CompositionAdditive;

    type ODim = na::U6;
    type UDim = na::U6;
    type PtDim = na::U6;
    type PtODim = na::U6;

    const SHAPE_CONTRACT: () = rsophus::lie_types::lie::assert_lie_shapes_all::<Self>();

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(*a.as_inner())
    }
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
        ManifoldW::<Self>::new(*a.as_inner())
    }
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
        TangentW::<Self>::new(mat6_to_vec6(a.as_inner()))
    }
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(vec6_to_mat6(a.as_inner()))
    }
    fn left_jacobian(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }
    fn point_jacobian_wrt_manifold(
        _a: &ManifoldW<Self>,
        _pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        ActJacobianManifoldW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }
    fn point_jacobian_wrt_point(_a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        ActJacobianPointW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }
    fn left_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }
    fn right_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }
    fn adjoint(_a: &ManifoldW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 6, 6>::identity())
    }

    fn manifold_inverse(a: &ManifoldW<Self>) -> ManifoldW<Self> {
        // Additive group inverse (not matrix inverse): negate the stored state.
        let mut m = *a.as_inner();
        for i in 0..6 {
            m[(i, 0)] = -m[(i, 0)];
        }
        ManifoldW::new(m)
    }
}

fn main() {
    // 1) Build manifold/tangent values using the wrapper API.
    let x = ManifoldW::<R6<f64>>::new(vec6_to_mat6(&na::SMatrix::<f64, 6, 1>::new(
        1.0, 2.0, 3.0, 0.1, 0.2, 0.3,
    )));
    let dx = TangentW::<R6<f64>>::new(na::SMatrix::<f64, 6, 1>::new(
        0.5, -1.0, 0.0, 0.01, 0.02, 0.03,
    ));

    // 2) Exp/log round-trip through algebra.
    let a = dx.hat();
    let back = a.vee();
    assert!((back.as_inner() - dx.as_inner()).norm() < 1e-12);

    // 3) On-manifold update: y = x ⊕ dx (for additive groups this is +).
    let mut y = x;
    y.delta_update(dx);
    let y_vec = mat6_to_vec6(y.as_inner());
    println!("custom R6 state after delta_update: {y_vec:?}");

    // 4) Composition is also available via group operators.
    let y2 = x * dx.eexp();
    assert!((mat6_to_vec6(y2.as_inner()) - y_vec).norm() < 1e-12);
}
