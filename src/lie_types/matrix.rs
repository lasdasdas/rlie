//! Matrix storage and solver-boundary conversion traits.
//!
//! These are shared by every Lie group storage type but kept out of `lie.rs`
//! so that module only contains the wrapper types and the `LieTrait` contract.
//!
//! f64 interop (`ToDMatrix`/`FromDMatrix` and `DMatrixViewF64Dyn`) is a solver/IO
//! boundary: generic Lie math/storage traits do not depend on it.

use nalgebra as na;

use crate::lie_types::lie::Wrapper;
use crate::lie_types::scalar::{Dual, DualN, LieScalar, RealPart};

/// Common non-math bounds shared by Lie-group storage and wrapper types.
pub trait LieTypeTrait: Copy + core::fmt::Debug + core::fmt::Display {}

impl<T> LieTypeTrait for T where T: Copy + core::fmt::Debug + core::fmt::Display {}

// Matrix properties that we will need.
//
// M: Matrix type itself.
/// Minimal rectangular matrix metadata.
pub trait MatrixTrait {
    fn zeros() -> Self;
    fn nrows() -> usize;
    fn ncols() -> usize;
}

impl<T, LieGroup, LiePart> MatrixTrait for Wrapper<T, LieGroup, LiePart>
where
    T: MatrixTrait,
{
    fn zeros() -> Self {
        Self::new(T::zeros())
    }
    fn nrows() -> usize {
        T::nrows()
    }
    fn ncols() -> usize {
        T::ncols()
    }
}

/// Real-part norm observation for f64-boundary code (diagnostics/validation).
pub trait RealNorm {
    /// Norm using scalar real parts (drops dual derivative lanes).
    fn norm_f64(&self) -> f64;
}

impl<T, LieGroup, LiePart> RealNorm for Wrapper<T, LieGroup, LiePart>
where
    T: RealNorm,
{
    fn norm_f64(&self) -> f64 {
        self.as_inner().norm_f64()
    }
}

/// Square matrix operations: identity and inverse.
pub trait SqMatrixTrait: MatrixTrait {
    fn identity() -> Self;
    #[must_use]
    fn inverse(&self) -> Self;
}

impl<T, LieGroup, LiePart> SqMatrixTrait for Wrapper<T, LieGroup, LiePart>
where
    T: SqMatrixTrait,
{
    fn identity() -> Self {
        Self::new(T::identity())
    }
    fn inverse(&self) -> Self {
        Self::new(self.as_inner().inverse())
    }
}

/// Borrowed dynamic `f64` view with arbitrary (runtime) strides, so dual
/// buffers can be viewed zero-copy through their real parts.
///
/// This is the common matrix-view type at the object-safe edge/solver
/// boundary, not a replacement for fixed-size storage: concrete edges keep
/// `OMatrix`/`OVector` blocks and only erase their view type when exposed
/// through `dyn EdgeTrait`. Nalgebra consumes the view directly (`gemm`,
/// `gemv`, `transpose`, views) without allocating or copying, so retyping it
/// as an owned matrix or an enum of fixed-shape views would add overhead and
/// complexity without benefiting the solver loops. The Todo for calls outside
/// the solver boundary is to preserve fixed-size/typed access where the
/// concrete edge type is known.
pub type DMatrixViewF64Dyn<'a> = na::DMatrixView<'a, f64, na::Dyn, na::Dyn>;

/// Mutable column-major `f64` storage for fixed-size Jacobian block writes.
///
/// The returned slice length equals [`MatrixTrait::nrows`] times
/// [`MatrixTrait::ncols`] and uses column-major order, matching the shared
/// solver/IO layout.
pub trait ToDMatrixMut: MatrixTrait {
    fn as_f64_slice_mut(&mut self) -> &mut [f64];
}

/// Conversion from fixed-size storage to dynamic `f64` matrices/views.
pub trait ToDMatrix {
    /// Map-units conversion, defined for every scalar.
    fn to_dm(&self) -> na::DMatrix<f64>;

    /// Borrowed `f64` view over the underlying scalar buffer: contiguous for
    /// `f64`, strided over the real parts for `Dual`.
    fn to_dmv(&self) -> DMatrixViewF64Dyn<'_>;

    fn to_dv(&self) -> na::DVector<f64> {
        let v = self.to_dmv();
        na::DVector::from_iterator(v.nrows() * v.ncols(), v.iter().copied())
    }
}

/// Rebuild fixed-size storage from dynamic `f64` matrices/vectors.
pub trait FromDMatrix: Sized {
    fn from_dm(dmatrix: na::DMatrix<f64>) -> Self;
    fn from_dv(vector: na::DVector<f64>) -> Self;

    /// Rebuilds from a borrowed column-major slice.
    ///
    /// Fixed-size implementors parse the slice in place without allocating a
    /// temporary dynamic vector. The default fallback allocates.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len()` does not match the storage length.
    fn from_dv_slice(slice: &[f64]) -> Self {
        Self::from_dv(na::DVector::from_column_slice(slice))
    }

    /// Rebuilds from a borrowed column-major prefix, zero-padding the remaining
    /// storage entries up to `storage_len`.
    ///
    /// Fixed-size implementors parse the prefix in place without allocating.
    /// The default fallback allocates.
    ///
    /// # Panics
    ///
    /// Panics if `slice.len() > storage_len` or `storage_len` does not match the
    /// fixed storage length.
    fn from_dv_slice_padded(slice: &[f64], storage_len: usize) -> Self {
        assert!(
            slice.len() <= storage_len,
            "slice length {} exceeds storage length {storage_len}",
            slice.len()
        );
        let mut vector = na::DVector::zeros(storage_len);
        vector.as_mut_slice()[..slice.len()].copy_from_slice(slice);
        Self::from_dv(vector)
    }
}

/// Copy a fixed-size vector into a dynamic vector.
pub trait ToDVector<S> {
    fn to_dvector_s(&self) -> na::DVector<S>;
}

/// Fixed-size matrix storage whose scalar can be changed without changing shape.
///
/// One blanket implementation covers every nalgebra `OMatrixf` (including
/// `OVectorf`, which is a single-column `OMatrixf`), so all scalar-lifting,
/// seeding, and vector extraction is shared across Lie groups.
///
/// f64 solver/IO interop is *not* required here: [`ToDMatrix`]/[`FromDMatrix`]
/// are separate boundary traits implemented for storage whose scalar supports
/// [`F64View`](crate::lie_types::scalar::F64View)/[`RealLift`](crate::lie_types::scalar::RealLift). This keeps scalar-generic Lie/storage math free of
/// f64-layout coupling.
pub trait ScalarMatrix: LieTypeTrait + MatrixTrait + 'static {
    type Scalar: LieScalar;
    /// Type-level row dimension, used to tie storage shapes to `LieTrait` size markers.
    type Rows: na::DimName;
    /// Type-level column dimension, used to tie storage shapes to `LieTrait` size markers.
    type Cols: na::DimName;
    /// Number of rows in the fixed storage.
    const NROWS: usize = <Self::Rows as na::DimName>::DIM;
    /// Number of columns in the fixed storage.
    const NCOLS: usize = <Self::Cols as na::DimName>::DIM;
    /// Number of scalar entries in the fixed storage.
    const LEN: usize = Self::NROWS * Self::NCOLS;
    /// Canonical `f64` storage of the same shape. Routing lifted types through
    /// `Shape` avoids nested GAT projections (`With<S1>::With<S2>`).
    type Shape: ScalarMatrix<Scalar = f64, Shape = Self::Shape>;
    type With<S2: LieScalar + 'static>: ScalarMatrix<Scalar = S2, Shape = Self::Shape>
        + core::ops::Add<Output = Self::With<S2>>
        + core::ops::Sub<Output = Self::With<S2>>
        + core::ops::Neg<Output = Self::With<S2>>;

    fn map_scalar<S2: LieScalar + 'static, F: Fn(Self::Scalar) -> S2>(
        &self,
        f: F,
    ) -> <Self::Shape as ScalarMatrix>::With<S2>;
    fn as_scalar_slice(&self) -> &[Self::Scalar];

    /// Column-major linear index `k` gets derivative one; all other entries have
    /// zero derivative. Since `k` only ranges over the optimizable prefix, any
    /// trailing homogeneous padding stays untouched when added to a lifted point.
    fn seed_dual(k: usize) -> <Self::Shape as ScalarMatrix>::With<Dual>;

    /// Multi-lane seed: column-major linear index `k` gets derivative one in
    /// `lane`; all other entries/lanes are zero.
    fn seed_dual_lane<const N: usize>(
        k: usize,
        lane: usize,
    ) -> <Self::Shape as ScalarMatrix>::With<DualN<N>>;

    /// Multi-lane batch seed: indices `start + lane` get derivative one in
    /// `lane` for `lane in 0..lane_count`; all other entries/lanes are zero.
    fn seed_dual_lanes<const N: usize>(
        start: usize,
        lane_count: usize,
    ) -> <Self::Shape as ScalarMatrix>::With<DualN<N>>;
}

/// Square [`ScalarMatrix`] storage, lifted with square-matrix operations intact.
pub trait SqScalarMatrix: ScalarMatrix {
    type SqShape: SqScalarMatrix<Scalar = f64, SqShape = Self::SqShape>;
    type SqWith<S2: LieScalar + RealPart + 'static>: SqScalarMatrix<Scalar = S2, SqShape = Self::SqShape>
        + SqMatrixTrait
        + core::ops::Mul<Self::SqWith<S2>, Output = Self::SqWith<S2>>
        + core::ops::MulAssign<Self::SqWith<S2>>;

    fn map_sq_scalar<S2: LieScalar + RealPart + 'static, F: Fn(Self::Scalar) -> S2>(
        &self,
        f: F,
    ) -> <Self::SqShape as SqScalarMatrix>::SqWith<S2>;
}
