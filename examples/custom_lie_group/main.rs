use nalgebra as na;
use rsophus::lie_types::composition::CompositionAdditive;
use rsophus::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use rsophus::lie_types::scalar::LieScalar;

/// A silly 1D additive Lie group (R^1, +).
/// Demonstrates the type wiring for a custom Lie group.
#[derive(Clone, Copy, Debug, Default)]
struct R1<S: LieScalar = f64>(std::marker::PhantomData<S>);

impl<S: LieScalar> LieTrait for R1<S> {
    type Scalar = S;
    type Of<T: LieScalar> = R1<T>;

    type ActJacobianManifoldT = na::SMatrix<S, 1, 1>;
    type ActJacobianPointT = na::SMatrix<S, 1, 1>;
    type AlgebraT = na::SMatrix<S, 1, 1>;
    type JacobianT = na::SMatrix<S, 1, 1>;
    type ManifoldT = na::SMatrix<S, 1, 1>;
    type PointT = na::SMatrix<S, 1, 1>;
    type TangentT = na::SMatrix<S, 1, 1>;

    type CompositionT = CompositionAdditive;

    type ODim = na::U1;
    type UDim = na::U1;
    type PtDim = na::U1;
    type PtODim = na::U1;

    fn log(a: &ManifoldW<Self>) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(*a.as_inner())
    }
    fn exp(a: &AlgebraW<Self>) -> ManifoldW<Self> {
        ManifoldW::<Self>::new(*a.as_inner())
    }
    fn vee(a: &AlgebraW<Self>) -> TangentW<Self> {
        TangentW::<Self>::new(*a.as_inner())
    }
    fn hat(a: &TangentW<Self>) -> AlgebraW<Self> {
        AlgebraW::<Self>::new(*a.as_inner())
    }
    fn left_jacobian(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
    fn point_jacobian_wrt_manifold(
        _a: &ManifoldW<Self>,
        _pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        ActJacobianManifoldW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
    fn point_jacobian_wrt_point(_a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        ActJacobianPointW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
    fn left_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
    fn right_jacobian_inv(_a: &TangentW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
    fn adjoint(_a: &ManifoldW<Self>) -> JacobianW<Self> {
        JacobianW::<Self>::new(na::SMatrix::<S, 1, 1>::identity())
    }
}

fn main() {
    let x = ManifoldW::<R1<f64>>::new(na::SMatrix::<f64, 1, 1>::new(1.0));
    let dx = TangentW::<R1<f64>>::new(na::SMatrix::<f64, 1, 1>::new(0.5));
    let mut y = x;
    y.delta_update(dx);
    println!("x = {}", x.as_inner()[(0, 0)]);
    println!("y = x (+) dx = {}", y.as_inner()[(0, 0)]);
    println!("log(y) = {}", y.llog().as_inner()[(0, 0)]);
}
