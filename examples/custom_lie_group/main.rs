use nalgebra as na;
use rsophus::lie_types::composition::CompositionAdditive;
use rsophus::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use rsophus::lie_types::scalar::LieScalar;

/// Custom additive Lie group: R^6 (Euclidean vector space with +).
///
/// Note: current LieTrait bounds require square storage for Manifold/Algebra/Jacobian
/// (and CompositionAdditive expects compatible Manifold/Point types), so this demo stores
/// the 6D vector in the first column of 6x6 matrices.
#[derive(Clone, Copy, Debug, Default)]
struct R6<S: LieScalar = f64>(std::marker::PhantomData<S>);

fn vec6_to_mat6<S: LieScalar>(v: &na::SMatrix<S, 6, 1>) -> na::SMatrix<S, 6, 6> {
    let mut m = na::SMatrix::<S, 6, 6>::zeros();
    m.fixed_view_mut::<6, 1>(0, 0).copy_from(v);
    m
}
fn mat6_to_vec6<S: LieScalar>(m: &na::SMatrix<S, 6, 6>) -> na::SMatrix<S, 6, 1> {
    m.fixed_view::<6, 1>(0, 0).into_owned()
}

impl<S: LieScalar> LieTrait for R6<S> {
    type Scalar = S;
    type Of<T: LieScalar> = R6<T>;

    type ActJacobianManifoldT = na::SMatrix<S, 6, 6>;
    type ActJacobianPointT = na::SMatrix<S, 6, 6>;
    type AlgebraT = na::SMatrix<S, 6, 6>;
    type JacobianT = na::SMatrix<S, 6, 6>;
    type ManifoldT = na::SMatrix<S, 6, 6>;
    type PointT = na::SMatrix<S, 6, 6>;
    type TangentT = na::SMatrix<S, 6, 1>;

    type CompositionT = CompositionAdditive;

    type ODim = na::U6;
    type UDim = na::U6;
    type PtDim = na::U6;
    type PtODim = na::U6;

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
}

fn main() {
    let x = ManifoldW::<R6<f64>>::new(vec6_to_mat6(&na::SMatrix::<f64, 6, 1>::new(
        1.0, 2.0, 3.0, 0.1, 0.2, 0.3,
    )));
    let dx = TangentW::<R6<f64>>::new(na::SMatrix::<f64, 6, 1>::new(
        0.5, -1.0, 0.0, 0.01, 0.02, 0.03,
    ));

    let mut y = x;
    y.delta_update(dx);

    println!("x      = {:?}", mat6_to_vec6(x.as_inner()).as_slice());
    println!("dx     = {:?}", dx.as_inner().as_slice());
    println!("y=x+dx = {:?}", mat6_to_vec6(y.as_inner()).as_slice());
    println!("log(y) = {:?}", y.llog().as_inner().as_slice());
}
