use crate::lie_types::lie::Wrapper;
use crate::lie_types::matrix::{
    DMatrixViewF64Dyn, FromDMatrix, MatrixTrait, RealNorm, ScalarMatrix, SqMatrixTrait,
    SqScalarMatrix, ToDMatrix, ToDMatrixMut, ToDVector,
};
use crate::lie_types::scalar::{Dual, DualN, F64View, LieScalar, RealLift, RealPart};
use crate::na::types::OMatrixf;

use nalgebra as na;

/// Absolute magnitude of the scalar's real part (used for pivoting/singularity).
///
/// Pivoting and singularity detection use the real part only: for `Dual` this is
/// the value lane. Derivative lanes do not participate in pivot selection.
fn abs_real<S: LieScalar + RealPart>(x: S) -> f64 {
    x.real_f64().abs()
}

impl<S: LieScalar + 'static, LieGroup, LiePart, const MZ: usize, const NZ: usize>
    Wrapper<OMatrixf<S, MZ, NZ>, LieGroup, LiePart>
{
    /// Construct from anything convertible into the underlying nalgebra matrix.
    ///
    /// Works for any [`LieScalar`] storage (e.g. `f64` or `Dual`).
    pub fn na_new<In>(data: In) -> Self
    where
        In: Into<OMatrixf<S, MZ, NZ>>,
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
    fn from_dv_slice(slice: &[f64]) -> Self {
        Self::new(T::from_dv_slice(slice))
    }
    fn from_dv_slice_padded(slice: &[f64], storage_len: usize) -> Self {
        Self::new(T::from_dv_slice_padded(slice, storage_len))
    }
}

impl<T, LieGroup, LiePart> ToDMatrix for Wrapper<T, LieGroup, LiePart>
where
    T: ToDMatrix,
{
    fn to_dm(&self) -> na::DMatrix<f64> {
        self.as_inner().to_dm()
    }

    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_> {
        self.as_inner().to_dmv()
    }
}

impl<S: RealLift + na::Scalar + 'static, const N: usize, const M: usize> FromDMatrix
    for OMatrixf<S, N, M>
{
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self {
        assert_eq!(dmatrix.shape(), (N, M));
        Self::from_fn(|r, c| S::from_f64(dmatrix[(r, c)]))
    }
    /// Rebuilds from a column-major flat vector (nalgebra storage order).
    fn from_dv(vector: na::DVector<f64>) -> Self {
        assert_eq!(vector.len(), N * M);
        Self::from_fn(|r, c| S::from_f64(vector[r + c * N]))
    }
    fn from_dv_slice(slice: &[f64]) -> Self {
        assert_eq!(slice.len(), N * M);
        Self::from_fn(|r, c| S::from_f64(slice[r + c * N]))
    }
    fn from_dv_slice_padded(slice: &[f64], storage_len: usize) -> Self {
        assert_eq!(storage_len, N * M);
        assert!(
            slice.len() <= storage_len,
            "slice length {} exceeds storage length {storage_len}",
            slice.len()
        );
        let prefix_len = slice.len();
        Self::from_fn(|r, c| {
            let idx = r + c * N;
            if idx < prefix_len {
                S::from_f64(slice[idx])
            } else {
                S::from_f64(0.0)
            }
        })
    }
}

impl<S: LieScalar + 'static, const N: usize> ToDVector<S> for na::SVector<S, N> {
    fn to_dvector_s(&self) -> na::DVector<S> {
        na::DVector::from_iterator(N, self.iter().copied())
    }
}

impl<S: F64View + na::Scalar + 'static, const N: usize, const M: usize> ToDMatrix
    for OMatrixf<S, N, M>
{
    fn to_dm(&self) -> na::DMatrix<f64> {
        self.to_dmv().into_owned()
    }

    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_> {
        let (data, rstride) = S::as_f64_strided(self.as_slice());
        DMatrixViewF64Dyn::from_slice_with_strides(data, N, M, rstride, N * rstride)
    }
}

impl<const N: usize, const M: usize> ToDMatrixMut for OMatrixf<f64, N, M> {
    fn as_f64_slice_mut(&mut self) -> &mut [f64] {
        self.as_mut_slice()
    }
}

impl<T, LieGroup, LiePart> ToDMatrixMut for Wrapper<T, LieGroup, LiePart>
where
    T: ToDMatrixMut,
{
    fn as_f64_slice_mut(&mut self) -> &mut [f64] {
        self.as_inner_mut().as_f64_slice_mut()
    }
}

/// Blanket implementation for any square na\:\:\SMatrix over a Lie scalar.
impl<S: LieScalar + RealPart + 'static, const M: usize> SqMatrixTrait for OMatrixf<S, M, M> {
    fn identity() -> Self {
        Self::identity()
    }

    /// Gauss-Jordan inverse. Panics on singular/ill-conditioned input.
    ///
    /// Pivot selection and singularity detection use the real-part magnitude of
    /// scalars (for `Dual`, the value lane). A pivot is rejected when
    /// `|re(pivot)| <= eps*scale*16`, which is scale-aware and does not reject
    /// well-conditioned small matrices.
    fn inverse(&self) -> Self {
        let mut a = *self;
        let mut inv = Self::identity();
        let mut scale = 0.0f64;
        for r in 0..M {
            for c in 0..M {
                scale = scale.max(abs_real(a[(r, c)]));
            }
        }
        let tol = f64::EPSILON * scale * 16.0;
        for col in 0..M {
            let mut pivot = col;
            for row in (col + 1)..M {
                if abs_real(a[(row, col)]) > abs_real(a[(pivot, col)]) {
                    pivot = row;
                }
            }
            let pivot_abs = abs_real(a[(pivot, col)]);
            assert!(
                pivot_abs > tol,
                "singular matrix in SqMatrixTrait::inverse (column {col}, pivot_abs={pivot_abs}, tol={tol}, scale={scale})"
            );
            if pivot != col {
                for k in 0..M {
                    a.swap((col, k), (pivot, k));
                    inv.swap((col, k), (pivot, k));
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
                if f.is_zero() {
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
impl<S: LieScalar + 'static, const M: usize, const N: usize> MatrixTrait for OMatrixf<S, M, N> {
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

impl<S: LieScalar + RealPart + 'static, const M: usize, const N: usize> RealNorm
    for OMatrixf<S, M, N>
{
    fn norm_f64(&self) -> f64 {
        let mut sum = 0.0f64;
        for v in self.as_slice() {
            let r = v.real_f64();
            sum += r * r;
        }
        sum.sqrt()
    }
}

// Scalar-lift blanket impls (nalgebra backend).
impl<S: LieScalar + 'static, const R: usize, const C: usize> ScalarMatrix for OMatrixf<S, R, C> {
    type Scalar = S;
    type Rows = na::Const<R>;
    type Cols = na::Const<C>;
    type Shape = OMatrixf<f64, R, C>;
    type With<S2: LieScalar + 'static> = OMatrixf<S2, R, C>;

    fn map_scalar<S2: LieScalar + 'static, F: Fn(S) -> S2>(
        &self,
        f: F,
    ) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<S2> {
        self.map(f)
    }

    fn as_scalar_slice(&self) -> &[S] {
        self.as_slice()
    }

    fn seed_dual(k: usize) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<Dual> {
        Self::seed_dual_lane::<1>(k, 0)
    }

    fn seed_dual_lane<const N: usize>(
        k: usize,
        lane: usize,
    ) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<DualN<N>> {
        assert!(
            k < R * C,
            "seed_dual index {k} out of range for {}x{} matrix (len={})",
            R,
            C,
            R * C
        );
        assert!(lane < N, "seed_dual lane {lane} out of range for N={N}");
        OMatrixf::from_fn(|r, c| {
            if r + c * R == k {
                DualN::<N>::seed_lane(0.0, lane)
            } else {
                DualN::<N>::constant_n(0.0)
            }
        })
    }

    fn seed_dual_lanes<const N: usize>(
        start: usize,
        lane_count: usize,
    ) -> <OMatrixf<f64, R, C> as ScalarMatrix>::With<DualN<N>> {
        assert!(
            start + lane_count <= R * C,
            "seed_dual_lanes range {}..{} out of range for {}x{} matrix (len={})",
            start,
            start + lane_count,
            R,
            C,
            R * C
        );
        assert!(
            lane_count <= N,
            "seed_dual_lanes lane_count {lane_count} out of range for N={N}"
        );
        OMatrixf::from_fn(|r, c| {
            let idx = r + c * R;
            if idx >= start && idx < start + lane_count {
                DualN::<N>::seed_lane(0.0, idx - start)
            } else {
                DualN::<N>::constant_n(0.0)
            }
        })
    }
}

impl<S: LieScalar + 'static, const M: usize> SqScalarMatrix for OMatrixf<S, M, M> {
    type SqShape = OMatrixf<f64, M, M>;
    type SqWith<S2: LieScalar + RealPart + 'static> = OMatrixf<S2, M, M>;

    fn map_sq_scalar<S2: LieScalar + RealPart + 'static, F: Fn(S) -> S2>(
        &self,
        f: F,
    ) -> <OMatrixf<f64, M, M> as SqScalarMatrix>::SqWith<S2> {
        self.map(f)
    }
}
/// Blanket implementation for any na\:\:\SMatrix over a Lie scalar.
#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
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
    fn from_dv_slice_matches_owned_and_zero_pads_prefix() {
        let v = na::DVector::<f64>::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let owned = na::SMatrix::<f64, 2, 3>::from_dv(v.clone());
        let borrowed = na::SMatrix::<f64, 2, 3>::from_dv_slice(v.as_slice());
        assert_eq!(borrowed, owned);

        let padded = na::SMatrix::<f64, 2, 3>::from_dv_slice_padded(&[9.0, 8.0], 6);
        assert_eq!(padded[(0, 0)], 9.0);
        assert_eq!(padded[(1, 0)], 8.0);
        for c in 1..3 {
            assert_eq!(padded[(0, c)], 0.0);
            assert_eq!(padded[(1, c)], 0.0);
        }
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

    #[test]
    #[should_panic(expected = "singular matrix in SqMatrixTrait::inverse")]
    fn inverse_rejects_singular_f64_matrix() {
        let _ = na::SMatrix::<f64, 2, 2>::new(1.0, 2.0, 2.0, 4.0).inverse();
    }

    #[test]
    #[should_panic(expected = "singular matrix in SqMatrixTrait::inverse")]
    fn inverse_rejects_singular_dual_matrix() {
        let m = na::SMatrix::<Dual, 2, 2>::from_fn(|r, c| {
            Dual::new([1.0, 2.0, 2.0, 4.0][r + 2 * c], 0.25 * (r + c) as f64)
        });
        let _ = m.inverse();
    }

    #[test]
    fn inverse_is_generic_over_dual_with_derivatives() {
        // 3x3 matrix requiring a pivot swap, with non-trivial tangent lanes.
        let re = [[0.0, 2.0, 1.0], [1.0, 2.0, 0.0], [0.0, 1.0, 2.0]];
        let eps = [[0.3, 0.2, 0.1], [0.5, -0.4, 0.25], [-0.15, 0.35, 0.45]];
        let m = na::SMatrix::<Dual, 3, 3>::from_fn(|r, c| Dual::new(re[r][c], eps[r][c]));
        let inv = m.inverse();
        let product = m * inv;
        let identity = na::SMatrix::<Dual, 3, 3>::identity();
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (product[(r, c)].re - identity[(r, c)].re).abs() < 1e-12,
                    "value {r},{c}: {}",
                    product[(r, c)]
                );
                assert!(
                    (product[(r, c)].eps_lane(0) - identity[(r, c)].eps_lane(0)).abs() < 1e-12,
                    "derivative {r},{c}: {}",
                    product[(r, c)]
                );
            }
        }
    }

    #[test]
    fn inverse_accepts_small_scale_well_conditioned_matrix() {
        let scale = 1e-15;
        let m = na::SMatrix::<f64, 2, 2>::identity() * scale;
        let inv = m.inverse();
        let product = m * inv;
        for r in 0..2 {
            for c in 0..2 {
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!((product[(r, c)] - expected).abs() < 1e-12);
            }
        }
        assert!((inv[(0, 0)] - 1e15).abs() < 1.0);
    }

    #[test]
    fn norm_f64_uses_real_parts_without_mapping_copy() {
        let m = na::SMatrix::<Dual, 2, 2>::from_fn(|r, c| {
            Dual::new((r + 2 * c) as f64 + 1.0, 100.0 * (r + c) as f64)
        });
        let expected = na::SMatrix::<f64, 2, 2>::from_fn(|r, c| (r + 2 * c) as f64 + 1.0).norm();
        assert!((m.norm_f64() - expected).abs() < 1e-12);
    }
}
