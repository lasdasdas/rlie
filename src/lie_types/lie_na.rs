#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use crate::lie_types::lie::{
    CompositionAdditive, CompositionProductEuclidean, CompositionProductEuclideanExtra,
    CompositionProductRotation, CompositionQuaternion, CompositionTrait, DMatrixViewF64Dyn,
    FromDMatrix, LieTrait, ManifoldW, MatrixTrait, PointW, ScalarMatrix, SqMatrixTrait,
    SqScalarMatrix, ToDMatrix, ToDVector, Wrapper,
};
use crate::lie_types::scalar::{Dual, LieScalar};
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

impl<T, LieGroup, LiePart> FromDMatrix for Wrapper<T, LieGroup, LiePart>
where
    T: FromDMatrix,
{
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self {
        Self::new(T::from_dm(dmatrix))
    }
    fn from_dv(vector: na::DVector<f64>) -> Self {
        Self::new(T::from_dv(vector))
    }
}

impl<T, LieGroup, LiePart> ToDMatrix for Wrapper<T, LieGroup, LiePart>
where
    T: ToDMatrix,
{
    fn to_dm(&self) -> na::DMatrix<f64> {
        self.inner.to_dm()
    }

    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_> {
        self.inner.to_dmv()
    }
}

impl<S: LieScalar, const N: usize, const M: usize> FromDMatrix for OMatrixf<S, N, M> {
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self {
        assert_eq!(dmatrix.shape(), (N, M));
        Self::from_fn(|r, c| S::from_f64(dmatrix[(r, c)]))
    }
    /// Rebuilds from a column-major flat vector (nalgebra storage order).
    fn from_dv(vector: na::DVector<f64>) -> Self {
        assert_eq!(vector.len(), N * M);
        Self::from_fn(|r, c| S::from_f64(vector[r + c * N]))
    }
}

impl<S: LieScalar, const N: usize> ToDVector<S> for na::SVector<S, N> {
    fn to_dvector_s(&self) -> na::DVector<S> {
        na::DVector::from_iterator(N, self.iter().copied())
    }
}

impl<S: LieScalar, const N: usize, const M: usize> ToDMatrix for OMatrixf<S, N, M> {
    fn to_dm(&self) -> na::DMatrix<f64> {
        na::DMatrix::<f64>::from_iterator(N, M, self.iter().map(|x| x.to_f64()))
    }

    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_> {
        let (data, rstride) = S::as_f64_strided(self.as_slice());
        DMatrixViewF64Dyn::from_slice_with_strides(data, N, M, rstride, N * rstride)
    }
}

/// Blanket implementation for any square na\:\:\SMatrix over a Lie scalar.
impl<S: LieScalar, const M: usize> SqMatrixTrait for OMatrixf<S, M, M> {
    fn identity() -> Self {
        Self::identity()
    }

    /// Gauss-Jordan with partial pivoting: it only uses field operations, so
    /// it works for f64 and for dual scalars alike.
    fn inverse(&self) -> Self {
        let mut a = *self;
        let mut inv = Self::identity();
        for col in 0..M {
            let mut pivot = col;
            for row in (col + 1)..M {
                if a[(row, col)].to_f64().abs() > a[(pivot, col)].to_f64().abs() {
                    pivot = row;
                }
            }
            if a[(pivot, col)].to_f64().abs() < f64::EPSILON {
                continue; // singular column: leave it, the factor handles it
            }
            if pivot != col {
                for k in 0..M {
                    let (x, y) = (a[(col, k)], a[(pivot, k)]);
                    a[(col, k)] = y;
                    a[(pivot, k)] = x;
                    let (x, y) = (inv[(col, k)], inv[(pivot, k)]);
                    inv[(col, k)] = y;
                    inv[(pivot, k)] = x;
                }
            }
            let d = a[(col, col)];
            for k in 0..M {
                a[(col, k)] /= d;
                inv[(col, k)] /= d;
            }
            for row in 0..M {
                if row == col {
                    continue;
                }
                let f = a[(row, col)];
                if f.is_zero_scalar() {
                    continue;
                }
                for k in 0..M {
                    let av = a[(col, k)];
                    a[(row, k)] -= f * av;
                    let iv = inv[(col, k)];
                    inv[(row, k)] -= f * iv;
                }
            }
        }
        inv
    }
}

/// Blanket implementation for any na\:\:\SMatrix.
impl<S: LieScalar, const M: usize, const N: usize> MatrixTrait for OMatrixf<S, M, N> {
    fn zeros() -> Self {
        Self::zeros()
    }
    fn nrows() -> usize {
        M
    }
    fn ncols() -> usize {
        N
    }
    fn norm(&self) -> f64 {
        self.map_scalar(|x| x.to_f64()).norm()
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

    #[test]
    fn from_dv_uses_column_major_order() {
        // 2x3 matrix, column-major: [a,b,c,d,e,f] => [[a,c,e],[b,d,f]]
        let v = na::DVector::<f64>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let m = na::SMatrix::<f64, 2, 3>::from_dv(v.clone());
        assert_eq!(m[(0, 0)], 1.0);
        assert_eq!(m[(1, 0)], 2.0);
        assert_eq!(m[(0, 1)], 3.0);
        assert_eq!(m[(1, 1)], 4.0);
        assert_eq!(m[(0, 2)], 5.0);
        assert_eq!(m[(1, 2)], 6.0);
        // roundtrip via to_dm column-major storage
        let dm = m.to_dm();
        assert_eq!(dm.as_slice(), v.as_slice());
    }

    #[test]
    fn strided_f64_view_over_dual() {
        use crate::lie_types::scalar::Dual;

        let dual = na::SMatrix::<Dual, 3, 2>::from_fn(|r, c| {
            Dual::new((r * 2 + c) as f64 + 1.0, (r * 2 + c) as f64 + 100.0)
        });
        let view = dual.to_dmv();
        assert_eq!(view.shape(), (3, 2));
        assert_eq!(view.strides(), (2, 6));
        assert_eq!(view, dual.to_dm());

        let real = na::SMatrix::<f64, 2, 3>::from_fn(|r, c| (r * 3 + c) as f64 + 1.0);
        let view = real.to_dmv();
        assert_eq!(view.strides(), (1, 2));
        assert_eq!(view, real.to_dm());
    }
}

impl<T> CompositionTrait<T> for CompositionQuaternion
where
    T: LieTrait<ManifoldT = na::UnitQuaternion<f64>, PointT = na::Vector3<f64>>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::new(rhs.inner * lhs.inner)
    }

    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner *= rhs.inner;
    }

    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::new(rhs.inner * lhs.inner)
    }

    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        self_.inner = rhs.inner * self_.inner;
    }
}

/// Implementation for `CompositionTrait` for additive groups
impl<T: LieTrait> CompositionTrait<T> for CompositionAdditive
where
    T::ManifoldT: std::ops::Add<T::ManifoldT, Output = T::ManifoldT>
        + std::ops::AddAssign<T::ManifoldT>
        + std::ops::Add<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::AddAssign<T::ManifoldT> + From<T::ManifoldT>,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner + lhs.inner)
    }
    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner += rhs.inner;
    }
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        PointW::<T>::new(rhs.inner + lhs.inner)
    }
    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        self_.inner += rhs.inner;
    }
}

/// Implementation for `CompositionTraitEuclidean` for multiplicative Euclidean groups
impl<T> CompositionTrait<T> for CompositionProductEuclidean
where
    T::ManifoldT:
        std::ops::Mul<T::ManifoldT, Output = T::ManifoldT> + std::ops::MulAssign<T::ManifoldT>,
    T::ActJacobianPointT: std::ops::Mul<T::PointT, Output = T::PointT>,
    T::PointT: std::ops::Add<T::PointT, Output = T::PointT>
        + std::ops::AddAssign<T::PointT>
        + std::fmt::Debug,
    T: LieTrait + CompositionProductEuclideanExtra<T> + std::fmt::Debug,
{
    fn comp(rhs: ManifoldW<T>, lhs: ManifoldW<T>) -> ManifoldW<T> {
        ManifoldW::<T>::new(rhs.inner * lhs.inner)
    }

    fn comp_assign(self_: &mut ManifoldW<T>, rhs: ManifoldW<T>) {
        self_.inner *= rhs.inner;
    }

    //TODO this is garbage
    fn comp_pt(rhs: ManifoldW<T>, lhs: PointW<T>) -> PointW<T> {
        let r = T::get_rotation(rhs);
        let t: PointW<T> = T::get_translation(rhs);
        ((*r.as_inner() * *lhs.as_inner()) + t.into_inner()).into()
    }

    fn comp_pt_assign(self_: &mut PointW<T>, rhs: ManifoldW<T>) {
        let r = T::get_rotation(rhs);
        let t: PointW<T> = T::get_translation(rhs);
        *self_ = ((*r.as_inner() * *self_.as_inner()) + t.into_inner()).into();
    }
}

// Scalar-lift blanket impls (nalgebra backend).
impl<S: LieScalar, const R: usize, const C: usize> ScalarMatrix for OMatrixf<S, R, C> {
    type Scalar = S;
    type Shape = OMatrixf<f64, R, C>;
    type With<S2: LieScalar> = OMatrixf<S2, R, C>;

    fn map_scalar<S2: LieScalar, F: Fn(S) -> S2>(
        &self,
        f: F,
    ) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<S2> {
        self.map(f)
    }

    fn as_scalar_slice(&self) -> &[S] {
        self.as_slice()
    }

    fn seed_dual(k: usize) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<Dual> {
        OMatrixf::from_fn(|r, c| {
            if r + c * R == k {
                Dual::seed(0.0)
            } else {
                Dual::constant(0.0)
            }
        })
    }
}

impl<S: LieScalar, const M: usize> SqScalarMatrix for OMatrixf<S, M, M> {
    type SqShape = OMatrixf<f64, M, M>;
    type SqWith<S2: LieScalar> = OMatrixf<S2, M, M>;

    fn map_sq_scalar<S2: LieScalar, F: Fn(S) -> S2>(
        &self,
        f: F,
    ) -> <OMatrixf<f64, M, M> as SqScalarMatrix>::SqWith<S2> {
        self.map(f)
    }
}
