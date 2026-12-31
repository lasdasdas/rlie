//! Group composition strategies.
//!
//! `CompositionTrait` turns the manifold group operation into the operator
//! implementations in `ops.rs`; each concrete group selects a strategy through
//! its `LieTrait::CompositionT` associated type.

use crate::lie_types::lie::{LieTrait, ManifoldW, PointW};
use crate::lie_types::scalar::{LieScalar, RealLift, RealPart};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::lie_types::so3::SO3;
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
        ManifoldW::new(lhs.into_inner() * rhs.into_inner())
    }

    fn comp_assign(lhs: &mut ManifoldW<SE3<S>>, rhs: ManifoldW<SE3<S>>) {
        *lhs.as_inner_mut() *= rhs.into_inner();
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
