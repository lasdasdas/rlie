#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use crate::lie_types::lie::{
    CompositionTrait, FromDMatrix, LieTrait, ManifoldW, MatrixTrait, PointW, SqMatrixTrait,
    ToDMatrix, Wrapper,
};
use crate::nalgebra_lie::lie::matrixsqroot;
extern crate nalgebra;
use crate::lie_types::ops::CompositionProductRotation;
use crate::na::types::{OMatrixf, OVectorf};

use nalgebra as na;
struct DimensionGuardRotation<const M: usize, const Q: usize>;
impl<const M: usize, const Q: usize> DimensionGuardRotation<M, Q> {
    const CHECK: () = assert!(
        Q == M + 1,
        "CompositionProductRotation is designed for Points padded with a 1 at the end e.g [x0, x1, x2, 1]. Your dimensions do not match"
    );
}

impl<LieGroup, LiePart, const MZ: usize, const NZ: usize>
    Wrapper<OMatrixf<f64, MZ, NZ>, LieGroup, LiePart>
where
    LieGroup: LieTrait,
{
    pub fn na_new<S>(data: S) -> Self
    where
        S: Into<OMatrixf<f64, MZ, NZ>>,
    {
        Self::new(data.into())
    }
}

impl<LieGroup, LiePart, const MZ: usize, const NZ: usize> FromDMatrix
    for Wrapper<OMatrixf<f64, MZ, NZ>, LieGroup, LiePart>
where
    LieGroup: LieTrait,
{
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self {
        let m = OMatrixf::<f64, MZ, NZ>::from_column_slice(dmatrix.as_slice());
        m.into()
    }
    fn from_dv(vector: na::DVector<f64>) -> Self {
        let expected_len = MZ * NZ;
        let input_len = vector.len();
        assert_eq!(input_len, expected_len);
        OMatrixf::<f64, MZ, NZ>::from_column_slice(vector.as_slice()).into()
    }
}

impl<const N: usize, const M: usize> ToDMatrix for OMatrixf<f64, N, M> {
    fn to_dm(&self) -> na::DMatrix<f64> {
        na::DMatrix::<f64>::from_iterator(N, M, self.iter().copied())
    }

    fn to_dmv(&self) -> na::DMatrixView<'_, f64> {
        self.as_view()
    }
}

/// Blanket implementation for any square na\:\:\SMatrix.
impl<T: na::ComplexField + Copy, const M: usize> SqMatrixTrait for OMatrixf<T, M, M> {
    fn identity() -> Self {
        Self::identity()
    }
    fn inverse(&self) -> Self {
        self.try_inverse().unwrap()
    }
    fn sq_root(&self) -> Self {
        matrixsqroot(self)
    }
}

/// Blanket implementation for any na\:\:\SMatrix.
impl<T: na::ComplexField, const M: usize, const N: usize> MatrixTrait for OMatrixf<T, M, N> {
    fn zeros() -> Self {
        Self::zeros()
    }
    fn nrows() -> usize {
        M
    }
    fn ncols() -> usize {
        N
    }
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
    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner *= rhs.inner;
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
    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        #[allow(clippy::let_unit_value)]
        let () = DimensionGuardRotation::<M, Q>::CHECK;
        let mut pt = T::PointT::zeros();
        pt.fixed_view_mut::<M, 1>(0, 0)
            .copy_from(&(rhs.inner * self_.inner.fixed_view::<M, 1>(0, 0)));
        pt[(M, 0)] = 1.0;
        *self_ = pt.into();
    }
}

#[rustfmt::skip]
#[must_use]
pub fn skew_symmetric3(v: OVectorf<f64, 3>) -> OMatrixf<f64, 3, 3> {
    OMatrixf::<f64,3,3>::new(
        0.0, -v[2],  v[1],
        v[2], 0.0, -v[0],
        -v[1],  v[0], 0.0,
    )
}

#[rustfmt::skip]
#[must_use]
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
