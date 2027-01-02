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

    /// Right-perturb components `start + lane` into lanes `0..lane_count` in one operation.
    ///
    /// Default: applies one-lane perturbations sequentially.
    fn perturb_batch<const LANES: usize>(
        start: usize,
        lane_count: usize,
        x: &mut Self::Of<DualN<LANES>>,
    ) {
        for lane in 0..lane_count {
            Self::perturb(start + lane, lane, x);
        }
    }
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

    fn perturb_batch<const LANES: usize>(
        start: usize,
        lane_count: usize,
        x: &mut Self::Of<DualN<LANES>>,
    ) {
        assert!(
            start + lane_count <= N,
            "perturb_batch range {}..{} out of range for Euclidean vertex data (len={N})",
            start,
            start + lane_count
        );
        assert!(
            lane_count <= LANES,
            "perturb_batch lane_count {lane_count} out of range for LANES={LANES}"
        );
        for lane in 0..lane_count {
            x[start + lane] += DualN::<LANES>::seed_lane(0.0, lane);
        }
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

    fn perturb_batch<const LANES: usize>(
        start: usize,
        lane_count: usize,
        x: &mut ManifoldOf<T, DualN<LANES>>,
    ) {
        *x *= TangentW::<T>::seed_lanes::<LANES>(start, lane_count).eexp();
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

    fn perturb_batch<const LANES: usize>(
        start: usize,
        lane_count: usize,
        x: &mut PointOf<T, DualN<LANES>>,
    ) {
        *x = *x + Self::seed_lanes::<LANES>(start, lane_count);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::items_after_statements)]
    #![allow(clippy::similar_names)]
    use super::*;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::groups::se3::SE3;
    use crate::lie_types::groups::so3::SO3;
    use crate::lie_types::lie::{AlgebraW, LieTrait, ManifoldW, PointW, TangentW};
    use crate::lie_types::scalar::DualN;
    use nalgebra as na;

    fn assert_dual_close<const N: usize>(a: DualN<N>, b: DualN<N>, tol: f64) {
        assert!(
            (a.re - b.re).abs() <= tol,
            "re mismatch: {} vs {}",
            a.re,
            b.re
        );
        for i in 0..N {
            assert!(
                (a.eps[i] - b.eps[i]).abs() <= tol,
                "eps[{i}] mismatch: {} vs {} (re {} {})",
                a.eps[i],
                b.eps[i],
                a.re,
                b.re
            );
        }
    }

    #[test]
    fn manifold_se3_batched_matches_sequential() {
        type M = ManifoldW<SE3<f64>>;
        let base: M =
            TangentW::<SE3<f64>>::new(na::SVector::<f64, 6>::new(0.1, -0.2, 0.3, 0.4, -0.5, 0.6))
                .eexp();
        let base_d = <M as VertexDataFamily>::lift::<DualN<4>>(base);
        for (start, lane_count) in [(0usize, 2usize), (2, 2), (0, 4)] {
            let mut batched = base_d;
            <M as VertexDataFamily>::perturb_batch::<4>(start, lane_count, &mut batched);

            let mut seq = base_d;
            for lane in 0..lane_count {
                <M as VertexDataFamily>::perturb::<4>(start + lane, lane, &mut seq);
            }

            let bm = batched.into_inner();
            let sm = seq.into_inner();
            for r in 0..4 {
                for c in 0..4 {
                    assert_dual_close(bm[(r, c)], sm[(r, c)], 1e-12);
                }
            }
        }
    }

    #[test]
    fn manifold_se2_batched_matches_sequential() {
        type M = ManifoldW<SE2<f64>>;
        let base: M = TangentW::<SE2<f64>>::new(na::SVector::<f64, 3>::new(0.3, -0.1, 0.7)).eexp();
        let base_d = <M as VertexDataFamily>::lift::<DualN<3>>(base);
        let mut batched = base_d;
        <M as VertexDataFamily>::perturb_batch::<3>(0, 3, &mut batched);
        let mut seq = base_d;
        for lane in 0..3 {
            <M as VertexDataFamily>::perturb::<3>(lane, lane, &mut seq);
        }
        let bm = batched.into_inner();
        let sm = seq.into_inner();
        for r in 0..3 {
            for c in 0..3 {
                assert_dual_close(bm[(r, c)], sm[(r, c)], 1e-12);
            }
        }
    }

    #[test]
    fn point_and_euclidean_batched_matches_sequential() {
        type P = PointW<SO3<f64>>;
        let base = PointW::<SO3<f64>>::new(na::Vector4::new(1.0, -2.0, 3.5, 1.0));
        let base_d = <P as VertexDataFamily>::lift::<DualN<4>>(base);
        let mut batched = base_d;
        <P as VertexDataFamily>::perturb_batch::<4>(0, 3, &mut batched);
        let mut seq = base_d;
        for lane in 0..3 {
            <P as VertexDataFamily>::perturb::<4>(lane, lane, &mut seq);
        }
        for i in 0..4 {
            assert_dual_close(batched.as_inner()[i], seq.as_inner()[i], 1e-12);
        }

        type V = na::SVector<f64, 4>;
        let base_v = na::SVector::<f64, 4>::new(10.0, -1.0, 2.0, 0.5);
        let base_vd = <V as VertexDataFamily>::lift::<DualN<4>>(base_v);
        let mut batched_v = base_vd;
        <V as VertexDataFamily>::perturb_batch::<4>(1, 2, &mut batched_v);
        let mut seq_v = base_vd;
        for lane in 0..2 {
            <V as VertexDataFamily>::perturb::<4>(1 + lane, lane, &mut seq_v);
        }
        for i in 0..4 {
            assert_dual_close(batched_v[i], seq_v[i], 1e-12);
        }
    }

    fn pure_dual_so3_case(tangent: na::Vector3<f64>) {
        let ahat = SO3::<f64>::hat(&TangentW::<SO3<f64>>::new(tangent)).into_inner();
        let a_dual = AlgebraW::<SO3<DualN<1>>>::new(ahat.map(|v| DualN::<1>::from_lanes(0.0, [v])));
        let got = SO3::<DualN<1>>::exp(&a_dual).into_inner();
        let id = na::Matrix3::<f64>::identity();
        for r in 0..3 {
            for c in 0..3 {
                assert!((got[(r, c)].re - id[(r, c)]).abs() <= 1e-12);
                assert!((got[(r, c)].eps[0] - ahat[(r, c)]).abs() <= 1e-12);
            }
        }
    }

    #[test]
    fn pure_dual_so3_exp_fast_path_normal_and_small() {
        pure_dual_so3_case(na::Vector3::new(0.7, -0.2, 0.4));
        pure_dual_so3_case(na::Vector3::new(1e-6, -2e-6, 3e-6));
        pure_dual_so3_case(na::Vector3::new(0.0, 0.0, 0.0));
    }

    fn pure_dual_se3_case(xi: na::SVector<f64, 6>) {
        let ahat = SE3::<f64>::hat(&TangentW::<SE3<f64>>::new(xi)).into_inner();
        let a_dual = AlgebraW::<SE3<DualN<1>>>::new(ahat.map(|v| DualN::<1>::from_lanes(0.0, [v])));
        let got = SE3::<DualN<1>>::exp(&a_dual).into_inner();
        let id = na::Matrix4::<f64>::identity();
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (got[(r, c)].re - id[(r, c)]).abs() <= 1e-12,
                    "re mismatch at {r},{c}"
                );
                assert!(
                    (got[(r, c)].eps[0] - ahat[(r, c)]).abs() <= 1e-12,
                    "eps mismatch at {r},{c}"
                );
            }
        }
    }

    #[test]
    fn pure_dual_se3_exp_fast_path_normal_and_small() {
        pure_dual_se3_case(na::SVector::<f64, 6>::new(0.1, -0.2, 0.3, 0.4, -0.5, 0.6));
        pure_dual_se3_case(na::SVector::<f64, 6>::new(
            1e-6, -2e-6, 3e-6, 1e-7, -2e-7, 3e-7,
        ));
        pure_dual_se3_case(na::SVector::<f64, 6>::zeros());
    }

    #[test]
    fn pure_dual_exp_ignores_diagonal_and_bottom_row_junk() {
        // SO3: diagonal junk must be ignored (same as general path / hat(phi) extraction).
        let mut a = na::Matrix3::<DualN<1>>::zeros();
        a[(2, 1)] = DualN::from_lanes(0.0, [0.2]);
        a[(1, 2)] = DualN::from_lanes(0.0, [-0.2]);
        a[(0, 2)] = DualN::from_lanes(0.0, [-0.1]);
        a[(2, 0)] = DualN::from_lanes(0.0, [0.1]);
        a[(1, 0)] = DualN::from_lanes(0.0, [0.05]);
        a[(0, 1)] = DualN::from_lanes(0.0, [-0.05]);
        a[(0, 0)] = DualN::from_lanes(3.0, [7.0]);
        a[(1, 1)] = DualN::from_lanes(-1.0, [2.0]);
        a[(2, 2)] = DualN::from_lanes(0.5, [-9.0]);
        let got = SO3::<DualN<1>>::exp(&AlgebraW::<SO3<DualN<1>>>::new(a)).into_inner();
        let clean = SO3::<f64>::hat(&TangentW::<SO3<f64>>::new(na::Vector3::new(
            0.2, -0.1, 0.05,
        )))
        .into_inner();
        let id = na::Matrix3::<f64>::identity();
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (got[(r, c)].re - id[(r, c)]).abs() <= 1e-12,
                    "so3 re {r},{c}"
                );
                assert!(
                    (got[(r, c)].eps[0] - clean[(r, c)]).abs() <= 1e-12,
                    "so3 eps {r},{c}"
                );
            }
        }

        // SE3: diagonal/bottom-row junk must be ignored.
        let mut b = na::Matrix4::<DualN<1>>::zeros();
        b[(2, 1)] = DualN::from_lanes(0.0, [0.4]);
        b[(1, 2)] = DualN::from_lanes(0.0, [-0.4]);
        b[(0, 2)] = DualN::from_lanes(0.0, [-0.5]);
        b[(2, 0)] = DualN::from_lanes(0.0, [0.5]);
        b[(1, 0)] = DualN::from_lanes(0.0, [0.6]);
        b[(0, 1)] = DualN::from_lanes(0.0, [-0.6]);
        b[(0, 3)] = DualN::from_lanes(0.0, [0.1]);
        b[(1, 3)] = DualN::from_lanes(0.0, [-0.2]);
        b[(2, 3)] = DualN::from_lanes(0.0, [0.3]);
        b[(0, 0)] = DualN::from_lanes(5.0, [1.0]);
        b[(1, 1)] = DualN::from_lanes(-2.0, [2.0]);
        b[(2, 2)] = DualN::from_lanes(3.0, [3.0]);
        b[(3, 3)] = DualN::from_lanes(9.0, [4.0]);
        b[(3, 0)] = DualN::from_lanes(1.0, [5.0]);
        b[(3, 1)] = DualN::from_lanes(2.0, [6.0]);
        b[(3, 2)] = DualN::from_lanes(3.0, [7.0]);
        let got = SE3::<DualN<1>>::exp(&AlgebraW::<SE3<DualN<1>>>::new(b)).into_inner();
        let clean = SE3::<f64>::hat(&TangentW::<SE3<f64>>::new(na::SVector::<f64, 6>::new(
            0.1, -0.2, 0.3, 0.4, -0.5, 0.6,
        )))
        .into_inner();
        let id4 = na::Matrix4::<f64>::identity();
        for r in 0..4 {
            for c in 0..4 {
                assert!(
                    (got[(r, c)].re - id4[(r, c)]).abs() <= 1e-12,
                    "se3 re {r},{c}"
                );
                assert!(
                    (got[(r, c)].eps[0] - clean[(r, c)]).abs() <= 1e-12,
                    "se3 eps {r},{c}"
                );
            }
        }
    }

    #[test]
    fn batched_parity_covers_supported_families() {
        // SO3 manifold
        type Mso3 = ManifoldW<SO3<f64>>;
        let base = TangentW::<SO3<f64>>::new(na::Vector3::new(0.2, -0.3, 0.4)).eexp();
        let base_d = <Mso3 as VertexDataFamily>::lift::<DualN<3>>(base);
        let mut batched = base_d;
        <Mso3 as VertexDataFamily>::perturb_batch::<3>(0, 3, &mut batched);
        let mut seq = base_d;
        for lane in 0..3 {
            <Mso3 as VertexDataFamily>::perturb::<3>(lane, lane, &mut seq);
        }
        let bm = batched.into_inner();
        let sm = seq.into_inner();
        for r in 0..3 {
            for c in 0..3 {
                assert_dual_close(bm[(r, c)], sm[(r, c)], 1e-12);
            }
        }

        // SE2 point
        type Pse2 = PointW<SE2<f64>>;
        let base = PointW::<SE2<f64>>::new(na::Vector2::new(1.0, -2.0));
        let base_d = <Pse2 as VertexDataFamily>::lift::<DualN<2>>(base);
        let mut batched = base_d;
        <Pse2 as VertexDataFamily>::perturb_batch::<2>(0, 2, &mut batched);
        let mut seq = base_d;
        for lane in 0..2 {
            <Pse2 as VertexDataFamily>::perturb::<2>(lane, lane, &mut seq);
        }
        for i in 0..2 {
            assert_dual_close(batched.as_inner()[i], seq.as_inner()[i], 1e-12);
        }

        // SE3 point
        type Pse3 = PointW<SE3<f64>>;
        let base = PointW::<SE3<f64>>::new(na::Vector3::new(1.0, -2.0, 3.0));
        let base_d = <Pse3 as VertexDataFamily>::lift::<DualN<4>>(base);
        let mut batched = base_d;
        <Pse3 as VertexDataFamily>::perturb_batch::<4>(0, 3, &mut batched);
        let mut seq = base_d;
        for lane in 0..3 {
            <Pse3 as VertexDataFamily>::perturb::<4>(lane, lane, &mut seq);
        }
        for i in 0..3 {
            assert_dual_close(batched.as_inner()[i], seq.as_inner()[i], 1e-12);
        }

        // Euclidean/calibration vector (CamCalibVertex data family)
        type C4 = na::SVector<f64, 4>;
        let base = na::SVector::<f64, 4>::new(500.0, 510.0, 320.0, 240.0);
        let base_d = <C4 as VertexDataFamily>::lift::<DualN<4>>(base);
        let mut batched = base_d;
        <C4 as VertexDataFamily>::perturb_batch::<4>(0, 4, &mut batched);
        let mut seq = base_d;
        for lane in 0..4 {
            <C4 as VertexDataFamily>::perturb::<4>(lane, lane, &mut seq);
        }
        for i in 0..4 {
            assert_dual_close(batched[i], seq[i], 1e-12);
        }
    }
}
