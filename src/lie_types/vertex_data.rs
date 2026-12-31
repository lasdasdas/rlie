//! Scalar-liftable vertex data families.
//!
//! A vertex's optimizable data can be lifted from `f64` to any [`LieScalar`]
//! and perturbed component-by-component for forward-mode differentiation.
//! Vertex *storage* (e.g. camera intrinsics) is deliberately excluded: it is
//! `f64` metadata borrowed as-is by residual evaluation and never lifted.

use crate::lie_types::lie::{LieTrait, ManifoldOf, ManifoldW, PointOf, PointW, TangentW};
use crate::lie_types::matrix::ScalarMatrix;
use crate::lie_types::scalar::{DualN, LieScalar, RealLift, RealPart};
use crate::na::types::OVectorf;

/// The optimizable data of a vertex, lifted and perturbed over any scalar.
///
/// This deliberately excludes vertex *storage* (e.g. camera intrinsics):
/// storage is f64 metadata, borrowed as-is by the residual and never lifted.
pub trait VertexDataFamily {
    type Of<S: LieScalar + RealLift + RealPart + 'static>: Copy;
    const OPTIM_SIZE: usize;

    fn lift<S: LieScalar + RealLift + RealPart + 'static>(x: Self::Of<f64>) -> Self::Of<S>;

    /// Right-perturb component `k` in derivative lane `lane` with a seeded dual.
    fn perturb<const LANES: usize>(k: usize, lane: usize, x: &mut Self::Of<DualN<LANES>>);
}

impl<const N: usize> VertexDataFamily for OVectorf<f64, N> {
    type Of<S: LieScalar + RealLift + RealPart + 'static> = OVectorf<S, N>;
    const OPTIM_SIZE: usize = N;

    fn lift<S: LieScalar + RealLift + RealPart + 'static>(x: Self::Of<f64>) -> Self::Of<S> {
        x.map_scalar(S::from_f64)
    }

    fn perturb<const LANES: usize>(k: usize, lane: usize, x: &mut Self::Of<DualN<LANES>>) {
        assert!(
            k < N,
            "perturb index {k} out of range for Euclidean vertex data (len={N})"
        );
        assert!(
            lane < LANES,
            "perturb lane {lane} out of range for LANES={LANES}"
        );
        // Euclidean perturbation: x_k += 1*eps_lane.
        x[k] += DualN::<LANES>::seed_lane(0.0, lane);
    }
}

impl<T> VertexDataFamily for ManifoldW<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    type Of<S: LieScalar + RealLift + RealPart + 'static> = ManifoldW<T::Of<S>>;
    const OPTIM_SIZE: usize = T::OSIZE;

    fn lift<S: LieScalar + RealLift + RealPart + 'static>(x: Self) -> ManifoldOf<T, S> {
        x.map_scalar(S::from_f64)
    }

    fn perturb<const LANES: usize>(k: usize, lane: usize, x: &mut ManifoldOf<T, DualN<LANES>>) {
        *x *= TangentW::<T>::seed_lane::<LANES>(k, lane).eexp();
    }
}

impl<T> VertexDataFamily for PointW<T>
where
    T: LieTrait<Of<f64> = T, Scalar = f64>,
{
    type Of<S: LieScalar + RealLift + RealPart + 'static> = PointW<T::Of<S>>;
    const OPTIM_SIZE: usize = T::PTOSIZE;

    fn lift<S: LieScalar + RealLift + RealPart + 'static>(x: Self) -> PointOf<T, S> {
        x.map_scalar(S::from_f64)
    }

    fn perturb<const LANES: usize>(k: usize, lane: usize, x: &mut PointOf<T, DualN<LANES>>) {
        *x = *x + Self::seed_lane::<LANES>(k, lane);
    }
}
