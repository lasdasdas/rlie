//! Group composition strategies.
//!
//! `CompositionTrait` turns the manifold group operation into the operator
//! implementations in `ops.rs`; each concrete group selects a strategy through
//! its `LieTrait::CompositionT` associated type.

use crate::lie_types::groups::se2::SE2;
use crate::lie_types::groups::se3::SE3;
use crate::lie_types::groups::so3::SO3;
use crate::lie_types::lie::{LieTrait, ManifoldW, PointW};
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::na::types::OVectorf;

/// Composition strategy for a Lie group:
/// `lhs * rhs` on manifolds and `lhs * rhs` with a point on the right.
pub trait CompositionTrait<T: LieTrait>: Sized {
    /// Group product `lhs * rhs`.
    fn comp(lhs: ManifoldW<T>, rhs: ManifoldW<T>) -> ManifoldW<T>;
    /// In-place right product `lhs *= rhs`.
    fn comp_assign(lhs: &mut ManifoldW<T>, rhs: ManifoldW<T>);
    /// Group action `lhs * rhs` on a point.
    fn comp_pt(lhs: ManifoldW<T>, rhs: PointW<T>) -> PointW<T>;
    /// In-place group action `lhs = rhs * lhs`.
    fn comp_pt_assign(lhs: &mut PointW<T>, rhs: ManifoldW<T>);
}

/// Additive group composition (`lhs + rhs` on manifolds and points).
///
/// Used by additive Lie groups such as custom translation groups.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionAdditive;

/// Planar rigid composition for a scalar-parameterized `SE2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionSE2<S: LieScalar + RealLift + RealPart + 'static>(
    core::marker::PhantomData<S>,
);

/// Rigid composition for a scalar-parameterized `SE3`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionSE3<S: LieScalar + RealLift + RealPart + 'static>(
    core::marker::PhantomData<S>,
);

/// Rotation composition for a scalar-parameterized `SO3`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompositionSO3<S: LieScalar + RealLift + RealPart + 'static>(
    core::marker::PhantomData<S>,
);

impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive
where
    T::ManifoldT: std::ops::Add<T::ManifoldT, Output = T::ManifoldT>
        + std::ops::AddAssign<T::ManifoldT>
        + std::ops::Add<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::AddAssign<T::ManifoldT> + From<T::ManifoldT>,
{
    fn comp(lhs: ManifoldW<T>, rhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(lhs.into_inner() + rhs.into_inner())
    }

    fn comp_assign(lhs: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        *lhs.as_inner_mut() += rhs.into_inner();
    }

    fn comp_pt(lhs: ManifoldW<T>, rhs: PointW<T>) -> PointW<T> {
        PointW::<T>::new(lhs.into_inner() + rhs.into_inner())
    }

    fn comp_pt_assign(lhs: &mut PointW<T>, rhs: ManifoldW<T>) {
        *lhs.as_inner_mut() += rhs.into_inner();
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> CompositionTrait<SE2<S>> for CompositionSE2<S> {
    fn comp(lhs: ManifoldW<SE2<S>>, rhs: ManifoldW<SE2<S>>) -> ManifoldW<SE2<S>> {
        ManifoldW::new(lhs.into_inner() * rhs.into_inner())
    }

    fn comp_assign(lhs: &mut ManifoldW<SE2<S>>, rhs: ManifoldW<SE2<S>>) {
        *lhs.as_inner_mut() *= rhs.into_inner();
    }

    fn comp_pt(lhs: ManifoldW<SE2<S>>, rhs: PointW<SE2<S>>) -> PointW<SE2<S>> {
        let m = lhs.into_inner();
        let p = rhs.into_inner();
        PointW::new(OVectorf::<S, 2>::new(
            m[(0, 0)] * p[0] + m[(0, 1)] * p[1] + m[(0, 2)],
            m[(1, 0)] * p[0] + m[(1, 1)] * p[1] + m[(1, 2)],
        ))
    }

    fn comp_pt_assign(lhs: &mut PointW<SE2<S>>, rhs: ManifoldW<SE2<S>>) {
        *lhs = Self::comp_pt(rhs, *lhs);
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> CompositionTrait<SE3<S>> for CompositionSE3<S> {
    fn comp(lhs: ManifoldW<SE3<S>>, rhs: ManifoldW<SE3<S>>) -> ManifoldW<SE3<S>> {
        let l = lhs.into_inner();
        let r = rhs.into_inner();
        let mut out = l;
        // R = R_l * R_r
        for i in 0..3 {
            for j in 0..3 {
                out[(i, j)] = l[(i, 0)] * r[(0, j)] + l[(i, 1)] * r[(1, j)] + l[(i, 2)] * r[(2, j)];
            }
        }
        // t = R_l * t_r + t_l
        for i in 0..3 {
            out[(i, 3)] =
                l[(i, 0)] * r[(0, 3)] + l[(i, 1)] * r[(1, 3)] + l[(i, 2)] * r[(2, 3)] + l[(i, 3)];
        }
        // bottom row remains [0, 0, 0, 1]
        ManifoldW::new(out)
    }

    fn comp_assign(lhs: &mut ManifoldW<SE3<S>>, rhs: ManifoldW<SE3<S>>) {
        let l = *lhs.as_inner();
        let r = rhs.into_inner();
        let m = lhs.as_inner_mut();
        for i in 0..3 {
            for j in 0..3 {
                m[(i, j)] = l[(i, 0)] * r[(0, j)] + l[(i, 1)] * r[(1, j)] + l[(i, 2)] * r[(2, j)];
            }
        }
        for i in 0..3 {
            m[(i, 3)] =
                l[(i, 0)] * r[(0, 3)] + l[(i, 1)] * r[(1, 3)] + l[(i, 2)] * r[(2, 3)] + l[(i, 3)];
        }
        // bottom row remains [0, 0, 0, 1]
    }

    fn comp_pt(lhs: ManifoldW<SE3<S>>, rhs: PointW<SE3<S>>) -> PointW<SE3<S>> {
        let m = lhs.into_inner();
        let p = rhs.into_inner();
        PointW::new(OVectorf::<S, 3>::new(
            m[(0, 0)] * p[0] + m[(0, 1)] * p[1] + m[(0, 2)] * p[2] + m[(0, 3)],
            m[(1, 0)] * p[0] + m[(1, 1)] * p[1] + m[(1, 2)] * p[2] + m[(1, 3)],
            m[(2, 0)] * p[0] + m[(2, 1)] * p[1] + m[(2, 2)] * p[2] + m[(2, 3)],
        ))
    }

    fn comp_pt_assign(lhs: &mut PointW<SE3<S>>, rhs: ManifoldW<SE3<S>>) {
        *lhs = Self::comp_pt(rhs, *lhs);
    }
}

impl<S: LieScalar + RealLift + RealPart + 'static> CompositionTrait<SO3<S>> for CompositionSO3<S> {
    fn comp(lhs: ManifoldW<SO3<S>>, rhs: ManifoldW<SO3<S>>) -> ManifoldW<SO3<S>> {
        ManifoldW::new(lhs.into_inner() * rhs.into_inner())
    }

    fn comp_assign(lhs: &mut ManifoldW<SO3<S>>, rhs: ManifoldW<SO3<S>>) {
        *lhs.as_inner_mut() *= rhs.into_inner();
    }

    fn comp_pt(lhs: ManifoldW<SO3<S>>, rhs: PointW<SO3<S>>) -> PointW<SO3<S>> {
        // Rotate the 3-vector, leave the padding entry alone.
        let m = lhs.into_inner();
        let p = rhs.into_inner();
        PointW::new(OVectorf::<S, 4>::new(
            m[(0, 0)] * p[0] + m[(0, 1)] * p[1] + m[(0, 2)] * p[2],
            m[(1, 0)] * p[0] + m[(1, 1)] * p[1] + m[(1, 2)] * p[2],
            m[(2, 0)] * p[0] + m[(2, 1)] * p[1] + m[(2, 2)] * p[2],
            p[3],
        ))
    }

    fn comp_pt_assign(lhs: &mut PointW<SO3<S>>, rhs: ManifoldW<SO3<S>>) {
        *lhs = Self::comp_pt(rhs, *lhs);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    use super::*;
    use crate::lie_types::groups::se3::SE3;

    #[test]
    fn se3_block_comp_matches_matrix_mul() {
        let a = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.1, -0.05, 0.2);
        let b = SE3::from_xyzrpy(-0.3, 0.4, 0.1, -0.2, 0.1, 0.03);
        let expected = a.into_inner() * b.into_inner();
        let got = CompositionSE3::<f64>::comp(a, b).into_inner();
        assert!((got - expected).norm() < 1e-12);
        assert_eq!(got[(3, 0)], 0.0);
        assert_eq!(got[(3, 1)], 0.0);
        assert_eq!(got[(3, 2)], 0.0);
        assert_eq!(got[(3, 3)], 1.0);
    }

    #[test]
    fn se3_comp_assign_matches_comp() {
        let a = SE3::from_xyzrpy(0.1, -0.2, 0.3, 0.1, -0.05, 0.2);
        let b = SE3::from_xyzrpy(-0.3, 0.4, 0.1, -0.2, 0.1, 0.03);
        let expected = CompositionSE3::<f64>::comp(a, b);
        let mut lhs = a;
        CompositionSE3::<f64>::comp_assign(&mut lhs, b);
        assert!((lhs.into_inner() - expected.into_inner()).norm() < 1e-12);
        // bottom row preserved
        let m = lhs.into_inner();
        assert_eq!(m[(3, 0)], 0.0);
        assert_eq!(m[(3, 1)], 0.0);
        assert_eq!(m[(3, 2)], 0.0);
        assert_eq!(m[(3, 3)], 1.0);
    }
}
