use std::marker::PhantomData;

use nalgebra as na;

use crate::kernels::{Kernel, SharedKernel};
use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait, ToDMatrix};
use crate::lie_types::scalar::{DualN, LieScalar, RealLift, RealPart};
use crate::utils::is_symmetric_dmv;
use crate::vertices::vertex::VertexTrait;

pub use crate::edges::jacobian_tuple::{
    JacobianArity, JacobianEntry, JacobianTuple, JacobianTupleMut,
};
pub use crate::edges::vertex_tuple::{
    AnalyticJacobian, ResidualSlice, TypedEdge, VertexArity, VertexSpec, VertexTuple,
    VertexTupleError, VertexTupleIds, autodiff_lane_count_for_max_dim, dual_jacobian,
    dual_jacobian_auto, dual_jacobian_lanes,
};

/// Structural validation failure raised while constructing a [`BaseEdge`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EdgeError {
    NonSquareInformation {
        rows: usize,
        cols: usize,
    },
    NonFiniteInformation,
    NonSymmetricInformation,
    JacobianTupleArity {
        expected: usize,
        actual: usize,
    },
    JacobianSlotOutOfRange {
        slot: usize,
        expected: usize,
    },
    JacobianRowMismatch {
        slot: usize,
        rows: usize,
        expected: usize,
    },
    JacobianColumnMismatch {
        slot: usize,
        cols: usize,
        expected: usize,
    },
    ResidualLengthMismatch {
        len: usize,
        expected: usize,
    },
    NotLinearized,
    VertexTuple(VertexTupleError),
    NonFiniteResidual,
    NonFiniteChi2,
    NonFiniteJacobian {
        slot: usize,
    },
}

impl std::fmt::Display for EdgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonSquareInformation { rows, cols } => write!(
                f,
                "edge information matrix must be square, got {rows}x{cols}"
            ),
            Self::NonFiniteInformation => {
                write!(f, "edge information matrix must contain only finite values")
            }
            Self::NonSymmetricInformation => {
                write!(f, "edge information matrix must be symmetric")
            }
            Self::JacobianTupleArity { expected, actual } => write!(
                f,
                "jacobian tuple arity must match edge vertex count: expected {expected}, got {actual}"
            ),
            Self::JacobianSlotOutOfRange { slot, expected } => write!(
                f,
                "jacobian slot {slot} is out of range for edge with {expected} vertices"
            ),
            Self::JacobianRowMismatch {
                slot,
                rows,
                expected,
            } => write!(
                f,
                "jacobian block {slot} has {rows} rows, expected residual size {expected}"
            ),
            Self::JacobianColumnMismatch {
                slot,
                cols,
                expected,
            } => write!(
                f,
                "jacobian block {slot} has {cols} columns, expected {expected}"
            ),
            Self::ResidualLengthMismatch { len, expected } => write!(
                f,
                "edge residual length {len} does not match information matrix size {expected}"
            ),
            Self::NotLinearized => write!(
                f,
                "edge was not linearized: compute_jacobians was never called"
            ),
            Self::VertexTuple(source) => write!(f, "edge vertex tuple mismatch: {source}"),
            Self::NonFiniteResidual => write!(f, "edge residual contains non-finite values"),
            Self::NonFiniteChi2 => write!(f, "edge chi2 is non-finite"),
            Self::NonFiniteJacobian { slot } => {
                write!(f, "jacobian block {slot} contains non-finite values")
            }
        }
    }
}

impl std::error::Error for EdgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::VertexTuple(source) => Some(source),
            _ => None,
        }
    }
}

impl From<VertexTupleError> for EdgeError {
    fn from(value: VertexTupleError) -> Self {
        Self::VertexTuple(value)
    }
}

/// Validated local binding/layout for an edge evaluation against a vertex slice.
///
/// Captures the vertex-slice contract (length) and precomputes per-slot DOF
/// layout so edge assembly does not repeat ad-hoc offset math.
#[derive(Clone, Debug)]
pub(crate) struct EdgeVertexBinding {
    dims: Vec<usize>,
    offsets: Vec<usize>,
    total_dof: usize,
}

impl EdgeVertexBinding {
    /// Build a binding from precomputed per-vertex optimization dimensions.
    ///
    /// This avoids runtime downcasting/type checks when the caller already
    /// knows the typed edge layout (e.g. from `VertexTuple::optim_size_at`).
    #[must_use]
    pub(crate) fn from_dims(dims: impl IntoIterator<Item = usize>) -> Self {
        let dims: Vec<usize> = dims.into_iter().collect();
        let mut offsets = Vec::with_capacity(dims.len());
        let mut total_dof = 0usize;
        for &dim in &dims {
            offsets.push(total_dof);
            total_dof += dim;
        }
        Self {
            dims,
            offsets,
            total_dof,
        }
    }

    /// Validate slice length/types and precompute local block layout.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when the vertex slice length or concrete
    /// vertex types do not match the edge's declared vertex contract.
    #[cfg(test)]
    pub(crate) fn try_new(
        edge: &(impl EdgeTraitBase + ?Sized),
        vertices: &[&dyn VertexTrait],
    ) -> Result<Self, VertexTupleError> {
        let expected = edge.get_vertices_size();
        if vertices.len() != expected {
            return Err(VertexTupleError::LengthMismatch {
                expected,
                actual: vertices.len(),
            });
        }
        for (slot, vertex) in vertices.iter().enumerate() {
            if let Some(expected_ty) = edge.vertex_type_id(slot) {
                let actual_ty = (*vertex).as_any().type_id();
                if actual_ty != expected_ty {
                    return Err(VertexTupleError::TypeMismatch {
                        slot,
                        expected: edge.vertex_type_name(slot).unwrap_or("<unknown>"),
                        actual: "<runtime vertex>",
                    });
                }
            }
        }
        let mut dims = Vec::with_capacity(vertices.len());
        let mut offsets = Vec::with_capacity(vertices.len());
        let mut total_dof = 0usize;
        for v in vertices {
            let dim = v.get_optim_size();
            offsets.push(total_dof);
            dims.push(dim);
            total_dof += dim;
        }
        Ok(Self {
            dims,
            offsets,
            total_dof,
        })
    }

    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.dims.len()
    }

    #[must_use]
    pub(crate) fn dim(&self, idx: usize) -> usize {
        self.dims[idx]
    }

    #[must_use]
    pub(crate) fn offset(&self, idx: usize) -> usize {
        self.offsets[idx]
    }

    #[must_use]
    pub(crate) const fn total_dof(&self) -> usize {
        self.total_dof
    }
}

/// Result of evaluating an edge once for both robust cost and raw residual norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeCost {
    /// Robustified edge chi2 (half of the convention accumulated by `Graph::chi2`).
    pub chi2: f64,
    /// Squared Euclidean norm of the raw (unweighted) residual.
    pub residual_norm_sq: f64,
}

/// Compute `r^T * info * r` without allocating temporary vectors.
fn residual_quadratic_form(info: &DMatrixViewF64Dyn<'_>, r: &[f64]) -> f64 {
    let n = r.len();
    let mut acc = 0.0;
    for i in 0..n {
        let mut row_dot = 0.0;
        for j in 0..n {
            row_dot += info[(i, j)] * r[j];
        }
        acc += r[i] * row_dot;
    }
    acc
}

fn residual_norm_sq(r: &[f64]) -> f64 {
    r.iter().map(|x| x * x).sum()
}

fn assemble_linear_term(
    edge: &(impl EdgeTraitBase + ?Sized),
    binding: &EdgeVertexBinding,
    weighted_residual: &na::DVector<f64>,
) -> Result<na::DVector<f64>, EdgeError> {
    let mut b = na::DVector::zeros(binding.total_dof());
    for i in 0..binding.len() {
        let jacobian_i = edge.try_get_jacobian(i)?;
        let dim_i = binding.dim(i);
        let offset = binding.offset(i);
        let mut b_segment = b.rows_mut(offset, dim_i);
        b_segment.gemv(-1.0, &jacobian_i.transpose(), weighted_residual, 0.0);
    }
    Ok(b)
}

/// Mode-generic [`BaseEdge`] builder alias used by every edge family.
///
/// All families instantiate this single alias with [`Analytic`] or [`Autodiff`],
/// so constructors and structural validation live only in [`BaseEdge`].
pub type EdgeOf<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Mode, Kind> =
    BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Mode, Kind)>;

/// Residual formula for an edge defined outside the library.
///
/// Implement this trait on a local marker type and pass it as `Formula` to
/// [`FormulaEdge`]. The library supplies the storage and the `EdgeTrait`
/// plumbing for the resulting edge.
pub trait EdgeFormula<T, VertexTypes: VertexTuple> {
    type Residual<S: LieScalar + RealLift + RealPart + 'static>: ResidualSlice<S>;

    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        measurement: &T,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> Self::Residual<S>;
}

/// Analytic Jacobian formula for a [`FormulaEdge`] used in [`Analytic`] mode.
///
/// Implement alongside [`EdgeFormula`] on the same local marker type to enable
/// hand-written Jacobians for a downstream edge family.
pub trait AnalyticEdgeFormula<T, VertexTypes: VertexTuple, JacobianTypes> {
    fn compute_jacobians(
        measurement: &T,
        data: &VertexTypes::DataTuple<f64>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> JacobianTypes;
}

/// Marker kind tying a [`FormulaEdge`] to its [`EdgeFormula`] implementation.
pub struct FormulaKind<F>(PhantomData<fn() -> F>);

impl<F> Clone for FormulaKind<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for FormulaKind<F> {}

impl<F> std::fmt::Debug for FormulaKind<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FormulaKind")
    }
}

impl<F> Default for FormulaKind<F> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Edge family backed by an external [`EdgeFormula`] implementation.
pub type FormulaEdge<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Mode, Formula> =
    EdgeOf<T, I, ARITY, JacobianTypes, VertexTypes, Mode, FormulaKind<Formula>>;

/// The base edge that has all the methods that are needed for every edge.
///
/// `Marker` bundles the Jacobian mode and edge kind as `(Mode, Kind)` to keep
/// the generic surface compact while preserving distinct type identities.
#[derive(Clone)]
pub struct BaseEdge<
    T,
    I,
    const ARITY: usize,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    Marker,
> {
    meas: T,
    info: I,
    /// Cached validated residual dimension (`info` is square n x n).
    info_rows: usize,
    vertices: [usize; ARITY],
    /// Precomputed per-slot optimization dimensions (from `VertexTypes`).
    slot_dims: [usize; ARITY],
    jacobians: JacobianTypes,
    /// Set after `compute_jacobians` has run (even if blocks are intentionally zero).
    linearized: Option<()>,
    /// Residual cached at the last successful linearization point.
    cached_residual: Option<na::DVector<f64>>,
    /// Robust kernel handle (graph-facing: `Send + Sync` at storage boundary).
    kernel: Option<SharedKernel>,
    _pd1: PhantomData<(VertexTypes, Marker)>,
}

impl<
    T,
    I,
    const ARITY: usize,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    Marker,
> BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, Marker>
where
    I: ToDMatrix + SqMatrixTrait,
{
    /// Fallible equivalent of the intended constructor; validates inputs before storing.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when the information matrix is not square, the
    /// Jacobian tuple arity disagrees with `ARITY`, or a cached Jacobian block's
    /// row count disagrees with the residual dimension.
    pub fn try_new(
        meas: impl Into<T>,
        v: VertexTypes::IdTuple,
        info: I,
    ) -> Result<Self, EdgeError> {
        Self::try_new_with_kernel(meas, v, info, None)
    }

    /// Fallible constructor with an optional robust kernel.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] under the same shape-validation rules as
    /// [`Self::try_new`].
    pub fn try_new_with_kernel(
        meas: impl Into<T>,
        v: VertexTypes::IdTuple,
        info: I,
        kernel: Option<SharedKernel>,
    ) -> Result<Self, EdgeError> {
        Self::try_new_with_kernel_raw(
            meas,
            <VertexTypes as VertexTupleIds<ARITY>>::into_usize_array(v),
            info,
            kernel,
        )
    }

    /// Fallible constructor from raw vertex ids (unchecked type/slot typing at compile time).
    ///
    /// Prefer [`Self::try_new`] for typed construction.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] if the info matrix is invalid.
    pub fn try_new_raw(meas: impl Into<T>, v: [usize; ARITY], info: I) -> Result<Self, EdgeError> {
        Self::try_new_with_kernel_raw(meas, v, info, None)
    }

    /// Fallible constructor from raw vertex ids with an optional robust kernel.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] if the info matrix is invalid.
    pub fn try_new_with_kernel_raw(
        meas: impl Into<T>,
        v: [usize; ARITY],
        info: I,
        kernel: Option<SharedKernel>,
    ) -> Result<Self, EdgeError> {
        let slot_dims = core::array::from_fn(VertexTypes::optim_size_at);
        let info_rows = Self::validate_info(&info)?;
        Self::validate_static_layout()?;
        let jacobians = <JacobianTypes as JacobianTuple>::new_empty();
        Self::validate_jacobian_shapes(info_rows, &jacobians, &slot_dims)?;
        Ok(Self {
            meas: meas.into(),
            info,
            info_rows,
            vertices: v,
            slot_dims,
            jacobians,
            linearized: None,
            cached_residual: None,
            kernel,
            _pd1: PhantomData,
        })
    }

    /// Validate the information matrix once; returns its residual dimension.
    fn validate_info(info: &I) -> Result<usize, EdgeError> {
        let view = info.to_dmv();
        if view.nrows() != view.ncols() {
            return Err(EdgeError::NonSquareInformation {
                rows: view.nrows(),
                cols: view.ncols(),
            });
        }
        if view.iter().any(|v| !v.is_finite()) {
            return Err(EdgeError::NonFiniteInformation);
        }
        if !is_symmetric_dmv(&view) {
            return Err(EdgeError::NonSymmetricInformation);
        }
        Ok(view.nrows())
    }

    /// Static compile/runtime tuple-arity consistency check.
    const fn validate_static_layout() -> Result<(), EdgeError> {
        if <JacobianTypes as JacobianTuple>::LEN != ARITY {
            return Err(EdgeError::JacobianTupleArity {
                expected: ARITY,
                actual: <JacobianTypes as JacobianTuple>::LEN,
            });
        }
        Ok(())
    }

    /// Validate cached Jacobian block shapes and finiteness against the edge layout.
    fn validate_jacobian_shapes(
        info_rows: usize,
        jacobians: &JacobianTypes,
        slot_dims: &[usize; ARITY],
    ) -> Result<(), EdgeError> {
        for idx in 0..ARITY {
            let block = jacobians.get_jacobian(idx);
            if block.nrows() != info_rows {
                return Err(EdgeError::JacobianRowMismatch {
                    slot: idx,
                    rows: block.nrows(),
                    expected: info_rows,
                });
            }
            let expected_cols = slot_dims[idx];
            if block.ncols() != expected_cols {
                return Err(EdgeError::JacobianColumnMismatch {
                    slot: idx,
                    cols: block.ncols(),
                    expected: expected_cols,
                });
            }
            if block.iter().any(|v| !v.is_finite()) {
                return Err(EdgeError::NonFiniteJacobian { slot: idx });
            }
        }
        Ok(())
    }

    /// Validate cached Jacobian values for finiteness.
    ///
    /// Shapes are fixed by the compile-time `JacobianTypes` layout and already
    /// validated at construction and on any state-replacing mutation, so the
    /// per-linearization hot path only rescans values.
    fn validate_jacobian_values(jacobians: &JacobianTypes) -> Result<(), EdgeError> {
        for idx in 0..ARITY {
            if jacobians.get_jacobian(idx).iter().any(|v| !v.is_finite()) {
                return Err(EdgeError::NonFiniteJacobian { slot: idx });
            }
        }
        Ok(())
    }

    fn validate_residual_slice(residual: &[f64], expected: usize) -> Result<(), EdgeError> {
        if residual.len() != expected {
            return Err(EdgeError::ResidualLengthMismatch {
                len: residual.len(),
                expected,
            });
        }
        if residual.iter().any(|x| !x.is_finite()) {
            return Err(EdgeError::NonFiniteResidual);
        }
        Ok(())
    }

    fn validate_residual_length(
        residual: &na::DVector<f64>,
        expected: usize,
    ) -> Result<(), EdgeError> {
        Self::validate_residual_slice(residual.as_slice(), expected)
    }

    pub const fn meas(&self) -> &T {
        &self.meas
    }

    pub const fn info_ref(&self) -> &I {
        &self.info
    }

    pub const fn jacobians(&self) -> &JacobianTypes {
        &self.jacobians
    }

    pub const fn vertices(&self) -> &[usize; ARITY] {
        &self.vertices
    }

    pub fn kernel(&self) -> Option<&(dyn Kernel + Send + Sync)> {
        self.kernel.as_deref()
    }

    pub fn set_kernel(&mut self, kernel: Option<SharedKernel>) {
        self.kernel = kernel;
    }

    pub fn robust_weight(&self, chi2: f64) -> f64 {
        self.kernel.as_ref().map_or(1.0, |k| k.weight(chi2))
    }

    pub fn robust_rho(&self, chi2: f64) -> f64 {
        self.kernel.as_ref().map_or(chi2, |k| k.rho(chi2))
    }

    pub const fn is_linearized(&self) -> bool {
        self.linearized.is_some()
    }

    fn invalidate(&mut self) {
        self.linearized = None;
        self.cached_residual = None;
    }

    /// Take the previous residual allocation for reuse by the next linearization.
    fn take_residual_buffer(&mut self) -> na::DVector<f64> {
        self.cached_residual
            .take()
            .unwrap_or_else(|| na::DVector::zeros(0))
    }

    /// Replace the measurement; any cached Jacobians become stale.
    pub fn set_meas(&mut self, meas: impl Into<T>) {
        self.meas = meas.into();
        self.invalidate();
    }

    /// Replace the information matrix, validating dimensions against the
    /// cached Jacobian blocks, and invalidate the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when `info` is invalid (non-square/non-finite/
    /// non-symmetric) or its residual dimension disagrees with a cached Jacobian block.
    pub fn try_set_info(&mut self, info: I) -> Result<(), EdgeError> {
        let new_rows = Self::validate_info(&info)?;
        Self::validate_jacobian_shapes(new_rows, &self.jacobians, &self.slot_dims)?;
        self.info = info;
        self.info_rows = new_rows;
        self.invalidate();
        Ok(())
    }

    /// Replace the edge's vertex ids and invalidate the linearization.
    pub fn set_vertices(&mut self, vertices: [usize; ARITY]) {
        self.vertices = vertices;
        self.invalidate();
    }

    /// Replace all Jacobian blocks after validating their shapes against the
    /// information matrix, and invalidate the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when block shapes do not match the edge state or
    /// when a block contains non-finite values.
    pub fn try_set_jacobians(&mut self, jacobians: JacobianTypes) -> Result<(), EdgeError> {
        Self::validate_jacobian_shapes(self.info_rows, &jacobians, &self.slot_dims)?;
        self.jacobians = jacobians;
        self.invalidate();
        Ok(())
    }

    /// Replace one Jacobian block after validating its shape, and invalidate
    /// the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when `idx` is out of range, `block` does not
    /// match the residual rows and expected per-vertex columns, or `block`
    /// contains non-finite values.
    pub fn try_set_jacobian(
        &mut self,
        idx: usize,
        block: &na::DMatrix<f64>,
    ) -> Result<(), EdgeError> {
        if idx >= ARITY {
            return Err(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: ARITY,
            });
        }
        let info_rows = self.info_rows;
        let expected_cols = self.slot_dims[idx];
        if block.nrows() != info_rows {
            return Err(EdgeError::JacobianRowMismatch {
                slot: idx,
                rows: block.nrows(),
                expected: info_rows,
            });
        }
        if block.ncols() != expected_cols {
            return Err(EdgeError::JacobianColumnMismatch {
                slot: idx,
                cols: block.ncols(),
                expected: expected_cols,
            });
        }
        if block.iter().any(|v| !v.is_finite()) {
            return Err(EdgeError::NonFiniteJacobian { slot: idx });
        }
        self.jacobians.set_jacobian(idx, block);
        self.invalidate();
        Ok(())
    }

    /// Internal access for edge implementations writing freshly computed
    /// Jacobians; invalidates the cached linearization state.
    pub(crate) fn jacobians_mut(&mut self) -> &mut JacobianTypes {
        self.invalidate();
        &mut self.jacobians
    }
}

/// Graph-facing boxed edge type: object-safe, cloneable, and thread-safe.
///
/// The `Send + Sync` bound is intentionally on this storage alias/trait (graph
/// boundary), not on [`EdgeTrait`]/math traits, so a future parallel Jacobian
/// pass can share/read graph edges safely while keeping core edge contracts
/// lightweight.
pub type BoxedEdge = Box<dyn GraphEdge>;

/// Graph-facing edge object used by [`crate::solvers::graph::Graph`].
///
/// Extends [`EdgeTrait`] with `Send + Sync` and cloning into the same graph-facing
/// boxed type. Concrete edges implement this automatically when they are
/// `EdgeTrait + Clone + Send + Sync + 'static`.
pub trait GraphEdge: EdgeTrait + Send + Sync {
    fn clone_as_box_edge(&self) -> BoxedEdge;
}

impl<T> GraphEdge for T
where
    T: EdgeTrait + Clone + Send + Sync + 'static,
{
    fn clone_as_box_edge(&self) -> BoxedEdge {
        Box::new(self.clone())
    }
}

impl Clone for BoxedEdge {
    fn clone(&self) -> Self {
        (**self).clone_as_box_edge()
    }
}

pub trait EdgeTraitBase {
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices().to_vec()
    }
    /// Zero-copy access to vertex ids in edge-local slot order.
    fn vertices(&self) -> &[usize];
    fn get_vertices_size(&self) -> usize;
    fn get_residual_size(&self) -> usize;
    /// Expected runtime vertex type for slot `idx`, when known.
    fn vertex_type_id(&self, _idx: usize) -> Option<std::any::TypeId> {
        None
    }
    /// Human-readable type name for slot `idx`, when known.
    fn vertex_type_name(&self, _idx: usize) -> Option<&'static str> {
        None
    }

    /// Information matrix as a borrowed view.
    ///
    /// The dynamic view is the common currency at the object-safe edge
    /// boundary: concrete [`BaseEdge`] storage stays fixed-size, while a
    /// `dyn EdgeTrait` must return one concrete view type for heterogeneous
    /// edges. `DMatrixViewF64Dyn` is zero-copy and accepted directly by
    /// nalgebra operations, so the solver pays only runtime shape metadata,
    /// not an allocation or conversion to an owned `DMatrix`.
    fn get_info(&self) -> DMatrixViewF64Dyn<'_>;

    /// Jacobian block for the vertex at position `idx` in
    /// [`Self::get_vertices`].
    ///
    /// `idx` is a position in the edge's vertex tuple, not a global vertex id.
    /// Blocks follow `get_vertices()` order and have one row per residual
    /// component ([`Self::get_residual_size`]) and one column per
    /// optimization coordinate of that vertex.
    ///
    /// Like [`Self::get_info`], this returns a borrowed dynamic view across
    /// the object-safe edge boundary; fixed-size storage remains in the
    /// edge's concrete Jacobian tuple.
    ///
    /// Prefer [`Self::try_get_jacobian`] in fallible code paths.
    ///
    /// # Panics
    ///
    /// Panics if the edge is not linearized or if `idx` is out of range.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;
    /// Returns a Jacobian block view for vertex slot `idx`.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError::NotLinearized`] if the edge has not been
    /// linearized, or [`EdgeError::JacobianSlotOutOfRange`] if `idx` is out of
    /// range.
    fn try_get_jacobian(&self, idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError>;
    /// Returns the column count (optimization dimension) for vertex slot `idx`.
    ///
    /// This is available before linearization and is intended for structural
    /// assembly/symbolic sizing.
    ///
    /// Implementors should override this method when Jacobian storage is not
    /// available before linearization. The default falls back to
    /// [`Self::try_get_jacobian`] and panics if that fails with
    /// [`EdgeError::NotLinearized`], because a `NotLinearized` result means the
    /// implementation violates this method's pre-linearization contract.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError::JacobianSlotOutOfRange`] for an invalid slot.
    ///
    /// # Panics
    ///
    /// Panics if the default fallback cannot obtain a Jacobian block because the
    /// edge is not linearized; override this method to provide a
    /// pre-linearization column count.
    fn jacobian_cols(&self, idx: usize) -> Result<usize, EdgeError> {
        if idx >= self.get_vertices_size() {
            return Err(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: self.get_vertices_size(),
            });
        }
        match self.try_get_jacobian(idx) {
            Ok(j) => Ok(j.ncols()),
            Err(EdgeError::NotLinearized) => {
                panic!(
                    "EdgeTraitBase::jacobian_cols default requires linearization; implement jacobian_cols for pre-linearization structural sizing"
                )
            }
            Err(err) => Err(err),
        }
    }
    /// Returns the cached linearized Hessian approximation `J^T * info * J`.
    ///
    /// # Panics
    ///
    /// Panics if the edge is not linearized or if cached edge state fails
    /// validation (for example invalid/non-finite information or Jacobian
    /// blocks).
    fn get_hessian(&self) -> na::DMatrix<f64>;
    /// Returns the cached linearized Hessian approximation `J^T * info * J`.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError::NotLinearized`] if the edge has not been
    /// linearized. Also returns validation errors (such as
    /// [`EdgeError::NonFiniteInformation`], [`EdgeError::NonSymmetricInformation`],
    /// [`EdgeError::JacobianTupleArity`], [`EdgeError::JacobianRowMismatch`], or
    /// [`EdgeError::NonFiniteJacobian`]) when cached edge state is invalid.
    fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError>;

    /// Whether this factor is a linear separator/marginal factor rather than
    /// an ordinary measurement factor.
    fn is_linear_factor(&self) -> bool {
        false
    }

    /// Factor ids whose cost this linear factor already represents.
    fn subsumed_factors(&self) -> &[usize] {
        &[]
    }

    /// Residual cached during the last linearization, if available.
    fn cached_residual(&self) -> Option<&na::DVector<f64>> {
        None
    }

    /// True if `compute_jacobians` has run.
    fn is_linearized(&self) -> bool;
}

impl<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Mode, F> TypedEdge<VertexTypes>
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Mode, FormulaKind<F>)>
where
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    Mode: JacobianMode,
    F: EdgeFormula<T, VertexTypes>,
{
    #[allow(refining_impl_trait)]
    fn residual<S: LieScalar + RealLift + RealPart + 'static>(
        &self,
        data: &VertexTypes::DataTuple<S>,
        refs: &VertexTypes::RefTuple<'_>,
    ) -> F::Residual<S> {
        F::residual(&self.meas, data, refs)
    }
}

impl<T, I, const ARITY: usize, JacobianTypes, VertexTypes, F> AnalyticJacobian<VertexTypes>
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Analytic, FormulaKind<F>)>
where
    I: ToDMatrix + SqMatrixTrait,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    F: AnalyticEdgeFormula<T, VertexTypes, JacobianTypes>,
{
    fn compute_jacobians_typed(
        &mut self,
        data: &VertexTypes::DataTuple<f64>,
        refs: &VertexTypes::RefTuple<'_>,
    ) {
        let jacobians = F::compute_jacobians(&self.meas, data, refs);
        *self.jacobians_mut() = jacobians;
    }
}

impl<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Mode, Kind> EdgeTraitBase
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Mode, Kind)>
where
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    I: ToDMatrix + SqMatrixTrait,
    Mode: JacobianMode,
{
    #[allow(clippy::needless_range_loop)]
    fn get_hessian(&self) -> na::DMatrix<f64> {
        self.try_get_hessian()
            .unwrap_or_else(|err| panic!("edge hessian unavailable: {err}"))
    }

    #[allow(clippy::needless_range_loop)]
    fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError> {
        if self.linearized.is_none() {
            return Err(EdgeError::NotLinearized);
        }
        Self::validate_jacobian_shapes(self.info_rows, &self.jacobians, &self.slot_dims)?;
        let info = self.info.to_dmv();
        let jacobians: [DMatrixViewF64Dyn<'_>; ARITY] =
            core::array::from_fn(|i| self.jacobians.get_jacobian(i));
        let mut dims = [0usize; ARITY];
        let mut total_dim = 0usize;
        let mut max_dim = 0usize;
        for (i, jacobian) in jacobians.iter().enumerate() {
            let dim = jacobian.ncols();
            dims[i] = dim;
            total_dim += dim;
            max_dim = max_dim.max(dim);
        }

        let mut hessian = na::DMatrix::zeros(total_dim, total_dim);
        let mut omega = na::DMatrix::zeros(info.nrows(), max_dim);
        let mut col_offset = 0usize;
        for (j, jacobian_j) in jacobians.iter().enumerate() {
            let col_dim = dims[j];
            if col_dim != 0 {
                let mut omega_j = omega.columns_mut(0, col_dim);
                omega_j.gemm(1.0, &info, jacobian_j, 0.0);
                let mut row_offset = 0usize;
                for (i, jacobian_i) in jacobians.iter().enumerate() {
                    let row_dim = dims[i];
                    if row_dim != 0 {
                        hessian
                            .view_mut((row_offset, col_offset), (row_dim, col_dim))
                            .gemm(1.0, &jacobian_i.transpose(), &omega_j, 0.0);
                    }
                    row_offset += row_dim;
                }
            }
            col_offset += col_dim;
        }

        Ok(hessian)
    }

    fn get_vertices_size(&self) -> usize {
        ARITY
    }
    fn vertices(&self) -> &[usize] {
        &self.vertices
    }
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        VertexTypes::type_id_at(idx)
    }
    fn vertex_type_name(&self, idx: usize) -> Option<&'static str> {
        VertexTypes::type_name_at(idx)
    }
    /// Residual dimension, read off the validated information matrix.
    fn get_residual_size(&self) -> usize {
        self.info_rows
    }
    fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
        self.info.to_dmv()
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.try_get_jacobian(idx)
            .unwrap_or_else(|err| panic!("edge jacobian unavailable: {err}"))
    }

    fn try_get_jacobian(&self, idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError> {
        if self.linearized.is_none() {
            return Err(EdgeError::NotLinearized);
        }
        self.jacobians
            .try_get_jacobian(idx)
            .ok_or(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: <JacobianTypes as JacobianTuple>::LEN,
            })
    }

    fn jacobian_cols(&self, idx: usize) -> Result<usize, EdgeError> {
        self.jacobians
            .try_get_jacobian(idx)
            .map(|j| j.ncols())
            .ok_or(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: <JacobianTypes as JacobianTuple>::LEN,
            })
    }

    fn cached_residual(&self) -> Option<&na::DVector<f64>> {
        self.cached_residual.as_ref()
    }

    fn is_linearized(&self) -> bool {
        self.linearized.is_some()
    }
}

/// Residual evaluation: implemented by every edge, independent of how its
/// Jacobians are obtained.
pub trait EdgeEvaluateTrait: EdgeTraitBase {
    fn robust_weight(&self, _chi2: f64) -> f64 {
        1.0
    }

    fn robust_rho(&self, chi2: f64) -> f64 {
        chi2
    }

    /// Evaluate the robustified chi2 for the edge's vertices.
    ///
    /// # Panics
    ///
    /// Panics if residual evaluation fails (vertex tuple length/type mismatch
    /// or non-finite residual) or if the resulting chi2 is non-finite.
    fn get_chi2(&self, v: &[&dyn VertexTrait]) -> f64 {
        self.try_get_chi2(v)
            .unwrap_or_else(|err| panic!("edge chi2 unavailable: {err}"))
    }

    /// Fallible chi2 evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when residual evaluation fails or the resulting
    /// chi2 is non-finite.
    fn try_get_chi2(&self, v: &[&dyn VertexTrait]) -> Result<f64, EdgeError> {
        let info = self.get_info();
        let r = self.try_get_residual(v)?;
        let chi2 = r.dot(&(info * &r));
        let chi2 = 0.5 * self.robust_rho(chi2);
        if !chi2.is_finite() {
            return Err(EdgeError::NonFiniteChi2);
        }
        Ok(chi2)
    }

    /// Evaluate robust chi2 and raw residual norm together.
    ///
    /// The default preserves custom [`Self::try_get_chi2`] overrides and
    /// evaluates the residual separately; fixed-layout edges override this
    /// with a single allocation-free evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when residual evaluation fails or the resulting
    /// chi2 is non-finite.
    fn try_get_cost(&self, v: &[&dyn VertexTrait]) -> Result<EdgeCost, EdgeError> {
        let chi2 = self.try_get_chi2(v)?;
        let residual = self.try_get_residual(v)?;
        Ok(EdgeCost {
            chi2,
            residual_norm_sq: residual.norm_squared(),
        })
    }

    /// Fallible residual evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when the vertex slice does not match the edge's
    /// typed vertex tuple ([`EdgeError::VertexTuple`]) or when the evaluated
    /// residual contains non-finite values ([`EdgeError::NonFiniteResidual`]).
    fn try_get_residual(&self, v: &[&dyn VertexTrait]) -> Result<na::DVector<f64>, EdgeError> {
        Ok(self.get_residual(v))
    }

    /// Evaluate residual and linear term with a single downcast/evaluation pass.
    ///
    /// Returns `(residual, linear_term)`.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when evaluation fails (for example vertex tuple
    /// mismatch or non-finite residual) or when the edge is not linearized
    /// ([`EdgeError::NotLinearized`]).
    fn try_get_residual_and_linear_term(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<(na::DVector<f64>, na::DVector<f64>), EdgeError> {
        let residual = self.try_get_residual(v)?;
        let linear_term = self.try_get_linear_term(v)?;
        Ok((residual, linear_term))
    }

    /// Evaluate the residual for the edge's vertices.
    ///
    /// `v` must contain exactly [`EdgeTraitBase::get_vertices_size`] vertices
    /// in [`EdgeTraitBase::get_vertices`] order, and every reference must have
    /// the concrete vertex type expected by the edge's `VertexTypes` tuple.
    /// This slice contract is shared by residual evaluation, Jacobian
    /// computation, and [`Self::get_linear_term`].
    ///
    /// # Panics
    ///
    /// Panics when the vertex slice length/types do not match the edge's
    /// typed vertex tuple, or when the evaluated residual contains non-finite
    /// values.
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;

    /// Evaluate the robustified, information-weighted residual.
    ///
    /// # Panics
    ///
    /// Panics when residual evaluation fails (vertex tuple length/type mismatch
    /// or non-finite residual).
    fn get_weighted_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let info = self.get_info();
        let r = self.get_residual(v);
        let chi2 = r.dot(&(info * &r));
        let w = self.robust_weight(chi2);
        info * (r * w)
    }

    /// Return `-J(v)^T * info * residual(v)`, ordered by vertex slice position.
    ///
    /// # Vertex slice contract
    ///
    /// `v` must be built from [`EdgeTraitBase::get_vertices`] in the **same
    /// order** and with **exactly** the edge's vertex count, and each element
    /// must be the concrete vertex type expected at that position.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when evaluation fails or the edge is not linearized.
    fn try_get_linear_term(&self, v: &[&dyn VertexTrait]) -> Result<na::DVector<f64>, EdgeError> {
        Ok(self.get_linear_term(v))
    }

    /// Infallible linear-term evaluation.
    ///
    /// # Panics
    ///
    /// Panics when evaluation fails (for example: vertex mismatch, not
    /// linearized, or non-finite residual).
    fn get_linear_term(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
}

/// Jacobian linearization: analytic for f64 edges, blanket autodiff for dual
/// edges.
pub trait ComputeJacobianTrait: EdgeTraitBase {
    /// Fallible Jacobian linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when the vertex slice length/order/types do not
    /// match the edge's typed vertex tuple or linearization produces invalid
    /// residual/Jacobian values.
    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), EdgeError>;

    /// Recompute and store the edge's Jacobian blocks at the states in `v`.
    ///
    /// # Panics
    ///
    /// Panics when linearization fails, for example due to vertex tuple
    /// length/type mismatch, non-finite residual/Jacobian values, or invalid
    /// cached edge state.
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|err| panic!("edge linearization failed: {err}"));
    }
}

/// Solver-facing edge: residual evaluation plus Jacobian linearization.
///
/// This trait is intentionally free of `Send + Sync`; graph storage uses
/// [`GraphEdge`] / [`BoxedEdge`] to enforce thread-safety at the graph boundary.
pub trait EdgeTrait: EdgeEvaluateTrait + ComputeJacobianTrait {}

impl<T> EdgeTrait for T where T: EdgeEvaluateTrait + ComputeJacobianTrait {}

/// Jacobian-computation mode for an edge (`Analytic` or `Autodiff`).
pub trait JacobianMode: Copy {}

/// Hand-written Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Analytic;
impl JacobianMode for Analytic {}

/// Automatic-differentiation Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Autodiff;
impl JacobianMode for Autodiff {}

impl<T, I, const ARITY: usize, JacobianTypes, VertexTypes, Mode, Kind> EdgeEvaluateTrait
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Mode, Kind)>
where
    I: ToDMatrix + SqMatrixTrait,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    Mode: JacobianMode,
    Self: EdgeTraitBase + TypedEdge<VertexTypes>,
{
    fn try_get_chi2(&self, v: &[&dyn VertexTrait]) -> Result<f64, EdgeError> {
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        let r = self.residual(&data, &refs);
        let values = r.residual_slice();
        Self::validate_residual_slice(values, self.info_rows)?;
        let info = self.get_info();
        let chi2 = 0.5 * self.robust_rho(residual_quadratic_form(&info, values));
        if !chi2.is_finite() {
            return Err(EdgeError::NonFiniteChi2);
        }
        Ok(chi2)
    }

    fn try_get_cost(&self, v: &[&dyn VertexTrait]) -> Result<EdgeCost, EdgeError> {
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        let r = self.residual(&data, &refs);
        let values = r.residual_slice();
        Self::validate_residual_slice(values, self.info_rows)?;
        let info = self.get_info();
        let chi2 = 0.5 * self.robust_rho(residual_quadratic_form(&info, values));
        if !chi2.is_finite() {
            return Err(EdgeError::NonFiniteChi2);
        }
        Ok(EdgeCost {
            chi2,
            residual_norm_sq: residual_norm_sq(values),
        })
    }

    fn try_get_residual(&self, v: &[&dyn VertexTrait]) -> Result<na::DVector<f64>, EdgeError> {
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        let r = self.eval::<f64>(&data, &refs);
        Self::validate_residual_length(&r, self.info_rows)?;
        Ok(r)
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    fn try_get_linear_term(&self, v: &[&dyn VertexTrait]) -> Result<na::DVector<f64>, EdgeError> {
        let (_, linear_term) = self.try_get_residual_and_linear_term(v)?;
        Ok(linear_term)
    }

    fn get_linear_term(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_linear_term(v)
            .unwrap_or_else(|err| panic!("edge linear term unavailable: {err}"))
    }

    fn try_get_residual_and_linear_term(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<(na::DVector<f64>, na::DVector<f64>), EdgeError> {
        if self.linearized.is_none() {
            return Err(EdgeError::NotLinearized);
        }
        // Single downcast + single residual evaluation. Binding/layout comes from
        // compile-time vertex tuple metadata (no runtime type-id scan).
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let binding = EdgeVertexBinding::from_dims(self.slot_dims);
        let data = VertexTypes::lift_data::<f64>(&refs);
        let r = self.eval::<f64>(&data, &refs);
        Self::validate_residual_length(&r, self.info_rows)?;
        let info = self.get_info();
        let chi2 = r.dot(&(info * &r));
        let w = self.robust_weight(chi2);
        let weighted_residual = info * (&r * w);
        let linear_term = assemble_linear_term(self, &binding, &weighted_residual)?;
        Ok((r, linear_term))
    }

    fn robust_weight(&self, chi2: f64) -> f64 {
        Self::robust_weight(self, chi2)
    }

    fn robust_rho(&self, chi2: f64) -> f64 {
        Self::robust_rho(self, chi2)
    }
}

impl<T, I, JacobianTypes, VertexTypes, Kind, const ARITY: usize> ComputeJacobianTrait
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Analytic, Kind)>
where
    I: ToDMatrix + SqMatrixTrait,
    JacobianTypes: Copy + JacobianTuple + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    Self: EdgeTraitBase + AnalyticJacobian<VertexTypes> + TypedEdge<VertexTypes>,
{
    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), EdgeError> {
        let mut residual = self.take_residual_buffer();
        self.invalidate();
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        self.compute_residual_and_jacobians_typed(&mut residual, &data, &refs);
        Self::validate_residual_length(&residual, self.info_rows)?;
        Self::validate_jacobian_values(&self.jacobians)?;
        self.cached_residual = Some(residual);
        self.linearized = Some(());
        Ok(())
    }
}

impl<T, I, JacobianTypes, VertexTypes, Kind, const ARITY: usize> ComputeJacobianTrait
    for BaseEdge<T, I, ARITY, JacobianTypes, VertexTypes, (Autodiff, Kind)>
where
    I: ToDMatrix + SqMatrixTrait,
    JacobianTypes: Copy + JacobianTuple + JacobianTupleMut + JacobianArity<ARITY>,
    VertexTypes: VertexTuple + VertexArity<ARITY> + VertexTupleIds<ARITY>,
    VertexTypes::DataTuple<DualN<3>>: Copy,
    VertexTypes::DataTuple<DualN<4>>: Copy,
    VertexTypes::DataTuple<DualN<6>>: Copy,
    VertexTypes::DataTuple<DualN<8>>: Copy,
    Self: EdgeTraitBase + TypedEdge<VertexTypes>,
{
    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), EdgeError> {
        let mut residual = self.take_residual_buffer();
        self.invalidate();
        let refs = VertexTypes::try_downcast(v).map_err(EdgeError::from)?;
        let mut blocks = <JacobianTypes as JacobianTuple>::new_empty();
        dual_jacobian_auto::<Self, VertexTypes, JacobianTypes, ARITY>(
            self,
            &refs,
            &mut blocks,
            &mut residual,
        );
        Self::validate_residual_length(&residual, self.info_rows)?;
        Self::validate_jacobian_values(&blocks)?;
        self.jacobians = blocks;
        self.cached_residual = Some(residual);
        self.linearized = Some(());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::items_after_statements
    )] // Test assertions use exact numeric comparisons/casts/indexing.
    use super::*;
    use crate::lie_types::groups::se2::SE2;
    use crate::lie_types::groups::se3::SE3;
    use crate::lie_types::lie::TangentW;
    use crate::vertices::vertex::{LieVertex, PointLieVertex};
    use nalgebra as na;

    struct FakeEdge {
        vids: Vec<usize>,
    }
    impl EdgeTraitBase for FakeEdge {
        fn vertices(&self) -> &[usize] {
            &self.vids
        }
        fn get_vertices_size(&self) -> usize {
            self.vids.len()
        }
        fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
            unimplemented!()
        }
        fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
            unimplemented!()
        }
        fn try_get_jacobian(&self, _idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError> {
            unimplemented!()
        }
        fn get_hessian(&self) -> na::DMatrix<f64> {
            unimplemented!()
        }
        fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError> {
            unimplemented!()
        }
        fn get_residual_size(&self) -> usize {
            0
        }
        fn is_linearized(&self) -> bool {
            false
        }
    }

    #[test]
    fn binding_validates_length() {
        let e = FakeEdge { vids: vec![1, 2] };
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0];
        let err = EdgeVertexBinding::try_new(&e, &verts).unwrap_err();
        assert!(matches!(
            err,
            VertexTupleError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        ));
    }

    #[test]
    fn binding_computes_mixed_dof_layout() {
        let e = FakeEdge {
            vids: vec![10, 20, 30],
        };
        let v_se2 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true); // 3
        let v_pt = PointLieVertex::<SE3>::new(
            crate::lie_types::lie::PointW::<SE3>::new(na::Vector3::zeros()),
            true,
        ); // 3
        let v_se3 = LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).eexp(),
            true,
        ); // 6
        let verts: Vec<&dyn VertexTrait> = vec![&v_se2, &v_pt, &v_se3];
        let b = EdgeVertexBinding::try_new(&e, &verts).unwrap();
        assert_eq!(b.len(), 3);
        assert_eq!(b.dim(0), 3);
        assert_eq!(b.dim(1), 3);
        assert_eq!(b.dim(2), 6);
        assert_eq!(b.offset(0), 0);
        assert_eq!(b.offset(1), 3);
        assert_eq!(b.offset(2), 6);
        assert_eq!(b.total_dof(), 12);
    }

    #[test]
    fn try_get_jacobian_requires_linearization_and_invalidates() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;

        let mut edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true);
        let v1 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.1, 0.0, 0.0]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0, &v1];

        assert!(matches!(
            edge.try_get_jacobian(0),
            Err(EdgeError::NotLinearized)
        ));

        edge.try_compute_jacobians(&verts).unwrap();
        assert!(edge.try_get_jacobian(0).is_ok());

        edge.set_meas(TangentW::<SE2>::na_new([0.0, 0.0, 0.1]).eexp());
        assert!(matches!(
            edge.try_get_jacobian(0),
            Err(EdgeError::NotLinearized)
        ));

        edge.try_compute_jacobians(&verts).unwrap();
        edge.set_vertices([1, 0]);
        assert!(matches!(
            edge.try_get_jacobian(1),
            Err(EdgeError::NotLinearized)
        ));

        edge.try_compute_jacobians(&[&v1, &v0]).unwrap();
        edge.try_set_info(<SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity() * 2.0)
            .unwrap();
        assert!(matches!(
            edge.try_get_jacobian(0),
            Err(EdgeError::NotLinearized)
        ));
    }

    #[test]
    fn try_get_linear_term_requires_linearization() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;

        let mut edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true);
        let v1 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.1, 0.0, 0.0]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0, &v1];

        assert!(matches!(
            edge.try_get_linear_term(&verts),
            Err(EdgeError::NotLinearized)
        ));
        assert!(matches!(
            edge.try_get_residual_and_linear_term(&verts),
            Err(EdgeError::NotLinearized)
        ));

        edge.try_compute_jacobians(&verts).unwrap();
        assert!(edge.try_get_linear_term(&verts).is_ok());
        assert!(edge.try_get_residual_and_linear_term(&verts).is_ok());

        edge.set_meas(TangentW::<SE2>::na_new([0.0, 0.0, 0.2]).eexp());
        assert!(matches!(
            edge.try_get_linear_term(&verts),
            Err(EdgeError::NotLinearized)
        ));
    }

    #[test]
    fn jacobian_cols_works_before_linearization_and_checks_slot() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;

        let edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        assert_eq!(edge.jacobian_cols(0).unwrap(), 3);
        assert_eq!(edge.jacobian_cols(1).unwrap(), 3);
        assert!(matches!(
            edge.jacobian_cols(2),
            Err(EdgeError::JacobianSlotOutOfRange {
                slot: 2,
                expected: 2
            })
        ));
    }

    #[derive(Clone)]
    struct NanResidualEdge;

    impl EdgeTraitBase for NanResidualEdge {
        fn vertices(&self) -> &[usize] {
            &[]
        }
        fn get_vertices_size(&self) -> usize {
            0
        }
        fn get_residual_size(&self) -> usize {
            1
        }
        fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
            unimplemented!()
        }
        fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
            unimplemented!()
        }
        fn try_get_jacobian(&self, idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError> {
            Err(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: 0,
            })
        }
        fn get_hessian(&self) -> na::DMatrix<f64> {
            unimplemented!()
        }
        fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError> {
            Err(EdgeError::NotLinearized)
        }
        fn is_linearized(&self) -> bool {
            false
        }
    }

    impl EdgeEvaluateTrait for NanResidualEdge {
        fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
            na::DVector::from_vec(vec![f64::NAN])
        }
        fn get_linear_term(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
            na::DVector::zeros(0)
        }
        fn try_get_residual(&self, _v: &[&dyn VertexTrait]) -> Result<na::DVector<f64>, EdgeError> {
            Err(EdgeError::NonFiniteResidual)
        }
        fn try_get_chi2(&self, _v: &[&dyn VertexTrait]) -> Result<f64, EdgeError> {
            Err(EdgeError::NonFiniteChi2)
        }
    }

    impl ComputeJacobianTrait for NanResidualEdge {
        fn try_compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) -> Result<(), EdgeError> {
            Err(EdgeError::NonFiniteResidual)
        }
    }

    #[test]
    fn nonfinite_residual_and_chi2_return_edge_error() {
        let edge = NanResidualEdge;
        let verts: Vec<&dyn VertexTrait> = vec![];
        assert!(matches!(
            edge.try_get_residual(&verts),
            Err(EdgeError::NonFiniteResidual)
        ));
        assert!(matches!(
            edge.try_get_chi2(&verts),
            Err(EdgeError::NonFiniteChi2)
        ));

        let mut edge2 = NanResidualEdge;
        let lin = edge2.try_compute_jacobians(&verts);
        assert!(matches!(lin, Err(EdgeError::NonFiniteResidual)));
        assert!(!edge2.is_linearized());
    }

    #[test]
    fn nonfinite_computed_jacobian_is_rejected_during_linearization() {
        struct NanJacFormula;
        impl EdgeFormula<(), (LieVertex<SE2>,)> for NanJacFormula {
            type Residual<S: LieScalar + RealLift + RealPart + 'static> = na::SVector<S, 3>;

            fn residual<S: LieScalar + RealLift + RealPart + 'static>(
                _measurement: &(),
                _data: &<(LieVertex<SE2>,) as VertexTuple>::DataTuple<S>,
                _refs: &<(LieVertex<SE2>,) as VertexTuple>::RefTuple<'_>,
            ) -> Self::Residual<S> {
                na::SVector::<S, 3>::zeros()
            }
        }
        impl AnalyticEdgeFormula<(), (LieVertex<SE2>,), (na::SMatrix<f64, 3, 3>,)> for NanJacFormula {
            fn compute_jacobians(
                _measurement: &(),
                _data: &<(LieVertex<SE2>,) as VertexTuple>::DataTuple<f64>,
                _refs: &<(LieVertex<SE2>,) as VertexTuple>::RefTuple<'_>,
            ) -> (na::SMatrix<f64, 3, 3>,) {
                (na::SMatrix::<f64, 3, 3>::from_element(f64::NAN),)
            }
        }

        type E = FormulaEdge<
            (),
            na::Matrix3<f64>,
            1,
            (na::SMatrix<f64, 3, 3>,),
            (LieVertex<SE2>,),
            Analytic,
            NanJacFormula,
        >;
        let mut edge = E::try_new_raw((), [0], na::Matrix3::identity()).unwrap();
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true);
        let err = edge.try_compute_jacobians(&[&v0]).unwrap_err();
        assert!(matches!(err, EdgeError::NonFiniteJacobian { slot: 0 }));
        assert!(!edge.is_linearized());
    }

    #[test]
    fn nonfinite_jacobian_is_rejected() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;

        let mut edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let bad = na::DMatrix::<f64>::from_element(3, 3, f64::NAN);
        let err = edge.try_set_jacobian(0, &bad).unwrap_err();
        assert!(matches!(err, EdgeError::NonFiniteJacobian { slot: 0 }));
    }

    #[test]
    fn mismatched_jacobian_columns_are_rejected() {
        type V = (LieVertex<SE2>,);
        // SE2 optim dim is 3, but block has 2 columns.
        type BadJ = (na::SMatrix<f64, 3, 2>,);
        type E = BaseEdge<na::Vector3<f64>, na::Matrix3<f64>, 1, BadJ, V, (Analytic, ())>;

        let err = match E::try_new_raw(na::Vector3::zeros(), [0], na::Matrix3::identity()) {
            Ok(_) => panic!("expected JacobianColumnMismatch"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            EdgeError::JacobianColumnMismatch {
                slot: 0,
                cols: 2,
                expected: 3
            }
        ));

        // A correctly-shaped edge rejects a wrong-column replacement.
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
        let mut edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let bad_cols = na::DMatrix::<f64>::zeros(3, 2);
        let err = edge.try_set_jacobian(0, &bad_cols).unwrap_err();
        assert!(matches!(
            err,
            EdgeError::JacobianColumnMismatch {
                slot: 0,
                cols: 2,
                expected: 3
            }
        ));

        // Constructor validation catches mismatched Jacobian tuple shapes.
        let bad_edge = E::try_new_raw(na::Vector3::zeros(), [0], na::Matrix3::identity());
        assert!(bad_edge.is_err());
    }

    #[test]
    fn residual_length_mismatch_is_rejected() {
        struct BadResFormula;
        impl EdgeFormula<(), (LieVertex<SE2>,)> for BadResFormula {
            type Residual<S: LieScalar + RealLift + RealPart + 'static> = na::SVector<S, 2>;

            fn residual<S: LieScalar + RealLift + RealPart + 'static>(
                _measurement: &(),
                _data: &<(LieVertex<SE2>,) as VertexTuple>::DataTuple<S>,
                _refs: &<(LieVertex<SE2>,) as VertexTuple>::RefTuple<'_>,
            ) -> Self::Residual<S> {
                na::SVector::<S, 2>::zeros()
            }
        }

        impl AnalyticEdgeFormula<(), (LieVertex<SE2>,), (na::SMatrix<f64, 3, 3>,)> for BadResFormula {
            fn compute_jacobians(
                _measurement: &(),
                _data: &<(LieVertex<SE2>,) as VertexTuple>::DataTuple<f64>,
                _refs: &<(LieVertex<SE2>,) as VertexTuple>::RefTuple<'_>,
            ) -> (na::SMatrix<f64, 3, 3>,) {
                (na::SMatrix::<f64, 3, 3>::zeros(),)
            }
        }

        type E = FormulaEdge<
            (),
            na::Matrix3<f64>,
            1,
            (na::SMatrix<f64, 3, 3>,),
            (LieVertex<SE2>,),
            Analytic,
            BadResFormula,
        >;

        // Construction is shape-consistent (info/jacobian/vertex cols all match).
        let mut edge = E::try_new_raw((), [0], na::Matrix3::identity()).unwrap();
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.0]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0];

        let err = edge.try_get_residual(&verts).unwrap_err();
        assert!(matches!(
            err,
            EdgeError::ResidualLengthMismatch {
                len: 2,
                expected: 3
            }
        ));

        let err = edge.try_compute_jacobians(&verts).unwrap_err();
        assert!(matches!(
            err,
            EdgeError::ResidualLengthMismatch {
                len: 2,
                expected: 3
            }
        ));
        assert!(!edge.is_linearized());
    }

    #[test]
    fn custom_edge_jacobian_cols_available_before_linearization() {
        #[derive(Clone)]
        struct PrelinearizedColsEdge;

        impl EdgeTraitBase for PrelinearizedColsEdge {
            fn vertices(&self) -> &[usize] {
                &[0, 1]
            }

            fn get_vertices_size(&self) -> usize {
                2
            }

            fn get_residual_size(&self) -> usize {
                3
            }

            fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
                unimplemented!()
            }

            fn get_jacobian(&self, _idx: usize) -> DMatrixViewF64Dyn<'_> {
                unimplemented!()
            }

            fn try_get_jacobian(&self, _idx: usize) -> Result<DMatrixViewF64Dyn<'_>, EdgeError> {
                Err(EdgeError::NotLinearized)
            }

            fn jacobian_cols(&self, idx: usize) -> Result<usize, EdgeError> {
                match idx {
                    0 => Ok(3),
                    1 => Ok(6),
                    _ => Err(EdgeError::JacobianSlotOutOfRange {
                        slot: idx,
                        expected: 2,
                    }),
                }
            }

            fn get_hessian(&self) -> na::DMatrix<f64> {
                unimplemented!()
            }

            fn try_get_hessian(&self) -> Result<na::DMatrix<f64>, EdgeError> {
                Err(EdgeError::NotLinearized)
            }

            fn is_linearized(&self) -> bool {
                false
            }
        }

        let e = PrelinearizedColsEdge;
        assert!(!e.is_linearized());
        assert_eq!(e.jacobian_cols(0).unwrap(), 3);
        assert_eq!(e.jacobian_cols(1).unwrap(), 6);
        assert!(matches!(
            e.jacobian_cols(2),
            Err(EdgeError::JacobianSlotOutOfRange {
                slot: 2,
                expected: 2
            })
        ));
    }

    #[test]
    fn autodiff_lane_policy_buckets() {
        assert_eq!(autodiff_lane_count_for_max_dim(0), 3);
        assert_eq!(autodiff_lane_count_for_max_dim(1), 3);
        assert_eq!(autodiff_lane_count_for_max_dim(2), 3);
        assert_eq!(autodiff_lane_count_for_max_dim(3), 3);
        assert_eq!(autodiff_lane_count_for_max_dim(4), 4);
        assert_eq!(autodiff_lane_count_for_max_dim(5), 6);
        assert_eq!(autodiff_lane_count_for_max_dim(6), 6);
        assert_eq!(autodiff_lane_count_for_max_dim(7), 8);
        assert_eq!(autodiff_lane_count_for_max_dim(8), 8);
        assert_eq!(autodiff_lane_count_for_max_dim(42), 8);
    }

    fn assert_blocks_close_dyn(
        blocks: &[na::DMatrix<f64>],
        oracle: &[na::DMatrix<f64>],
        atol: f64,
        label: &str,
    ) {
        assert_eq!(blocks.len(), oracle.len(), "{label}: block count");
        for (i, (b, o)) in blocks.iter().zip(oracle.iter()).enumerate() {
            assert_eq!(b.shape(), o.shape(), "{label}: shape mismatch at block {i}");
            let max = b
                .iter()
                .zip(o.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(max <= atol, "{label}: block {i} max |diff| {max} > {atol}");
        }
    }

    #[test]
    fn autodiff_lane_dispatch_matches_explicit_lanes_se2() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAutodiff;

        let meas = TangentW::<SE2>::na_new([0.1, -0.05, 0.02]).eexp();
        let mut edge = BetweenSE2EdgeAutodiff::try_new_raw(
            meas,
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.0, 0.0, 0.1]).eexp(), true);
        let v1 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.2, -0.1, -0.05]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0, &v1];

        edge.try_compute_jacobians(&verts).unwrap();
        let auto_blocks = vec![
            edge.get_jacobian(0).clone_owned(),
            edge.get_jacobian(1).clone_owned(),
        ];
        let auto_res = edge.cached_residual().unwrap().clone();
        let refs = <(LieVertex<SE2>, LieVertex<SE2>) as VertexTuple>::try_downcast(&verts).unwrap();

        fn run_lanes<const LANES: usize>(
            edge: &BetweenSE2EdgeAutodiff,
            refs: &(&LieVertex<SE2>, &LieVertex<SE2>),
        ) -> (na::DVector<f64>, Vec<na::DMatrix<f64>>) {
            let mut b =
                <(na::SMatrix<f64, 3, 3>, na::SMatrix<f64, 3, 3>) as JacobianTuple>::new_empty();
            let mut r = na::DVector::zeros(3);
            dual_jacobian_lanes::<
                BetweenSE2EdgeAutodiff,
                (LieVertex<SE2>, LieVertex<SE2>),
                _,
                2,
                LANES,
            >(edge, refs, &mut b, &mut r);
            (
                r,
                vec![
                    b.get_jacobian(0).clone_owned(),
                    b.get_jacobian(1).clone_owned(),
                ],
            )
        }

        for (label, (r, blocks)) in [
            ("lane3", run_lanes::<3>(&edge, &refs)),
            ("lane4", run_lanes::<4>(&edge, &refs)),
            ("lane6", run_lanes::<6>(&edge, &refs)),
            ("lane8", run_lanes::<8>(&edge, &refs)),
        ] {
            let max_r = auto_res
                .iter()
                .zip(r.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(max_r <= 1e-12, "se2 residual {label} max |diff| {max_r}");
            assert_blocks_close_dyn(&auto_blocks, &blocks, 1e-12, &format!("se2 {label}"));
        }
    }

    #[test]
    fn autodiff_lane_dispatch_matches_explicit_lanes_se3() {
        use crate::edges::impls::binary_lie_between::BetweenSE3EdgeAutodiff;

        let meas = TangentW::<SE3>::na_new([0.1, -0.05, 0.02, 0.01, -0.02, 0.03]).eexp();
        let mut edge = BetweenSE3EdgeAutodiff::try_new_raw(
            meas,
            [0, 1],
            <SE3 as crate::lie_types::lie::LieTrait>::JacobianT::identity(),
        )
        .unwrap();
        let v0 = LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.0, 0.0, 0.0, 0.1, -0.2, 0.05]).eexp(),
            true,
        );
        let v1 = LieVertex::<SE3>::new(
            TangentW::<SE3>::na_new([0.2, -0.1, 0.3, -0.05, 0.1, 0.02]).eexp(),
            true,
        );
        let verts: Vec<&dyn VertexTrait> = vec![&v0, &v1];

        edge.try_compute_jacobians(&verts).unwrap();
        let auto_blocks = vec![
            edge.get_jacobian(0).clone_owned(),
            edge.get_jacobian(1).clone_owned(),
        ];
        let auto_res = edge.cached_residual().unwrap().clone();
        let refs = <(LieVertex<SE3>, LieVertex<SE3>) as VertexTuple>::try_downcast(&verts).unwrap();

        fn run_lanes<const LANES: usize>(
            edge: &BetweenSE3EdgeAutodiff,
            refs: &(&LieVertex<SE3>, &LieVertex<SE3>),
        ) -> (na::DVector<f64>, Vec<na::DMatrix<f64>>) {
            let mut b =
                <(na::SMatrix<f64, 6, 6>, na::SMatrix<f64, 6, 6>) as JacobianTuple>::new_empty();
            let mut r = na::DVector::zeros(6);
            dual_jacobian_lanes::<
                BetweenSE3EdgeAutodiff,
                (LieVertex<SE3>, LieVertex<SE3>),
                _,
                2,
                LANES,
            >(edge, refs, &mut b, &mut r);
            (
                r,
                vec![
                    b.get_jacobian(0).clone_owned(),
                    b.get_jacobian(1).clone_owned(),
                ],
            )
        }

        for (label, (r, blocks)) in [
            ("lane3", run_lanes::<3>(&edge, &refs)),
            ("lane4", run_lanes::<4>(&edge, &refs)),
            ("lane6", run_lanes::<6>(&edge, &refs)),
            ("lane8", run_lanes::<8>(&edge, &refs)),
        ] {
            let max_r = auto_res
                .iter()
                .zip(r.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            assert!(max_r <= 1e-12, "se3 residual {label} max |diff| {max_r}");
            assert_blocks_close_dyn(&auto_blocks, &blocks, 1e-12, &format!("se3 {label}"));
        }
    }

    #[test]
    fn try_get_cost_matches_chi2_and_residual_norm_with_robust_kernel() {
        use crate::edges::impls::binary_lie_between::BetweenSE2EdgeAnalytic;
        use crate::kernels::huber::Huber;

        let mut edge = BetweenSE2EdgeAnalytic::try_new_raw(
            TangentW::<SE2>::na_new([1.0, 0.2, 0.1]).eexp(),
            [0, 1],
            <SE2 as crate::lie_types::lie::LieTrait>::JacobianT::from_diagonal(&na::Vector3::new(
                4.0, 3.0, 2.0,
            )),
        )
        .unwrap();
        edge.set_kernel(Some(std::sync::Arc::new(Huber::try_new(0.5).unwrap())));
        let v0 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([0.2, -0.1, 0.3]).eexp(), true);
        let v1 = LieVertex::<SE2>::new(TangentW::<SE2>::na_new([1.4, 0.5, -0.2]).eexp(), true);
        let verts: Vec<&dyn VertexTrait> = vec![&v0, &v1];

        let residual = edge.try_get_residual(&verts).unwrap();
        let info = edge.get_info();
        let expected_chi2 = 0.5 * edge.robust_rho(residual.dot(&(info * &residual)));
        let expected_norm_sq = residual.norm_squared();
        let chi2 = edge.try_get_chi2(&verts).unwrap();
        let cost = edge.try_get_cost(&verts).unwrap();

        assert!((chi2 - expected_chi2).abs() <= 1e-12);
        assert!((cost.chi2 - expected_chi2).abs() <= 1e-12);
        assert!((cost.residual_norm_sq - expected_norm_sq).abs() <= 1e-12);
    }
}
