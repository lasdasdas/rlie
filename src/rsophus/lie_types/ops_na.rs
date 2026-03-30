#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use crate::rsophus::lie_types::lie::{CompositionTrait, LieTrait, ManifoldW, PointW};
extern crate nalgebra;
use crate::rsophus::lie_types::ops::CompositionProductRotation;
use crate::rsophus::na::types::{OMatrixf, OVectorf};

struct DimensionGuardRotation<const M: usize, const Q: usize>;
impl<const M: usize, const Q: usize> DimensionGuardRotation<M, Q> {
    const CHECK: () = assert!(
        Q == M + 1,
        "CompositionProductRotation is designed for Points padded with a 1 at the end e.g [x0, x1, x2, 1]. Your dimensions do not match"
    );
}

/// Implementation for `CompositionTrait` for multiplicative (rotation) groups
/// This is implemented for Points that are padded with a trailing 1.0 on the
/// last position
impl<T, const M: usize, const Q: usize> CompositionTrait<T> for CompositionProductRotation
where
    T: LieTrait<ManifoldT = OMatrixf<f64, M, M>, PointT = OVectorf<f64, Q>>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        #[allow(clippy::let_unit_value)]
        let () = DimensionGuardRotation::<M, Q>::CHECK;
        let mut pt = T::PointT::zeros();
        pt.fixed_view_mut::<M, 1>(0, 0)
            .copy_from(&(rhs.inner * lhs.inner.fixed_view::<M, 1>(0, 0)));
        //M is the last index on a 0 indexed Q = M + 1 array
        pt[(M, 0)] = 1.0;
        pt.into()
    }
}

#[rustfmt::skip]
pub fn skew_symmetric3(v: OVectorf<f64, 3>) -> OMatrixf<f64, 3, 3> {
    OMatrixf::<f64,3,3>::new(
        0.0, -v[2],  v[1],
        v[2], 0.0, -v[0],
        -v[1],  v[0], 0.0,
    )
}

#[rustfmt::skip]
//TODO: inconsistent skew functions across the codebase
pub fn skew_symmetric2(th: f64) -> OMatrixf<f64, 2, 2> {
    OMatrixf::<f64,2,2>::new(
        0.0, -th,
        th, 0.0,
    )
}

#[cfg(test)]
mod tests {

    #![allow(unused_variables)]

    use super::*;

    #[test]
    fn indexing() {
        let mut a = nalgebra::SMatrix::<f64, 2, 2>::zeros();
        a[(1, 0)] = 1.0;
        println!("{a}");
    }
}
