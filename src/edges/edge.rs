#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

use nalgebra as na;

use crate::kernels::Kernel;
use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait, ToDMatrix};
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

pub use crate::edges::jacobian_tuple::{JacobianArity, JacobianEntry, JacobianTuple};
pub use crate::edges::vertex_tuple::{
    AnalyticJacobian, TypedEdge, VertexArity, VertexSpec, VertexTuple, VertexTupleError,
    dual_jacobian,
};

/// Structural validation failure raised while constructing a [`BaseEdge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdgeError {
    NonSquareInformation {
        rows: usize,
        cols: usize,
    },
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
}

impl std::fmt::Display for EdgeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonSquareInformation { rows, cols } => write!(
                f,
                "edge information matrix must be square, got {rows}x{cols}"
            ),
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
        }
    }
}

impl std::error::Error for EdgeError {}

#[derive(Clone)]
pub struct BaseEdge<
    T,
    I,
    const V: usize,
    J: Copy + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
> {
    data: T,
    info: I,
    vertices: [usize; V],
    jacobians: J,
    /// Set after `compute_jacobians` has run (even if blocks are intentionally zero).
    linearized: Option<()>,
    kernel: Option<Box<dyn Kernel>>,
    _pd1: PhantomData<(VertexTypes, Mode, Kind)>,
}

impl<
    T,
    I,
    const V: usize,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    J: Copy + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
> BaseEdge<T, I, V, J, VertexTypes, Mode, Kind>
where
    I: ToDMatrix + SqMatrixTrait,
{
    /// Fallible equivalent of [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when the information matrix is not square, the
    /// Jacobian tuple arity disagrees with `V`, or a cached Jacobian block's
    /// row count disagrees with the residual dimension.
    pub fn try_new(d: T, v: [usize; V], info: I) -> Result<Self, EdgeError> {
        Self::try_new_with_kernel(d, v, info, None)
    }

    /// Fallible constructor with an optional robust kernel.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] under the same shape-validation rules as
    /// [`Self::try_new`].
    pub fn try_new_with_kernel(
        d: T,
        v: [usize; V],
        info: I,
        kernel: Option<Box<dyn Kernel>>,
    ) -> Result<Self, EdgeError> {
        let edge = Self {
            data: d,
            info,
            vertices: v,
            jacobians: <J as JacobianTuple>::new_empty(),
            linearized: None,
            kernel,
            _pd1: PhantomData,
        };
        Self::validate_state(&edge.info, &edge.jacobians)?;
        Ok(edge)
    }

    /// Construct an edge, panicking on invalid shapes.
    ///
    /// # Panics
    ///
    /// Panics with the [`EdgeError`] message if [`Self::try_new`] fails.
    pub fn new(d: T, v: [usize; V], info: I) -> Self {
        Self::try_new(d, v, info)
            .unwrap_or_else(|err| crate::utils::fatal(format!("invalid edge: {err}")))
    }

    pub fn new_with_kernel(d: T, v: [usize; V], info: I, kernel: Option<Box<dyn Kernel>>) -> Self {
        Self::try_new_with_kernel(d, v, info, kernel)
            .unwrap_or_else(|err| crate::utils::fatal(format!("invalid edge: {err}")))
    }

    fn validate_state(info: &I, jacobians: &J) -> Result<(), EdgeError> {
        let info_view = info.to_dmv();
        if info_view.nrows() != info_view.ncols() {
            return Err(EdgeError::NonSquareInformation {
                rows: info_view.nrows(),
                cols: info_view.ncols(),
            });
        }
        if <J as JacobianTuple>::LEN != V {
            return Err(EdgeError::JacobianTupleArity {
                expected: V,
                actual: <J as JacobianTuple>::LEN,
            });
        }
        for idx in 0..V {
            let block = jacobians.get_jacobian(idx);
            if block.nrows() != info_view.nrows() {
                return Err(EdgeError::JacobianRowMismatch {
                    slot: idx,
                    rows: block.nrows(),
                    expected: info_view.nrows(),
                });
            }
        }
        Ok(())
    }

    pub const fn data(&self) -> &T {
        &self.data
    }

    pub const fn info_ref(&self) -> &I {
        &self.info
    }

    pub const fn jacobians(&self) -> &J {
        &self.jacobians
    }

    pub const fn vertices(&self) -> &[usize; V] {
        &self.vertices
    }

    pub fn kernel(&self) -> Option<&dyn Kernel> {
        self.kernel.as_deref()
    }

    pub fn set_kernel(&mut self, kernel: Option<Box<dyn Kernel>>) {
        self.kernel = kernel;
    }

    pub fn robust_weight(&self, chi2: f64) -> f64 {
        self.kernel.as_ref().map_or(1.0, |k| k.weight(chi2))
    }

    pub const fn is_linearized(&self) -> bool {
        self.linearized.is_some()
    }

    const fn invalidate(&mut self) {
        self.linearized = None;
    }

    /// Replace the measurement; any cached Jacobians become stale.
    pub fn set_data(&mut self, data: T) {
        self.data = data;
        self.invalidate();
    }

    /// Replace the information matrix, validating dimensions against the
    /// cached Jacobian blocks, and invalidate the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when `info` is not square or its residual
    /// dimension disagrees with a cached Jacobian block.
    pub fn try_set_info(&mut self, info: I) -> Result<(), EdgeError> {
        let new_rows = {
            let view = info.to_dmv();
            if view.nrows() != view.ncols() {
                return Err(EdgeError::NonSquareInformation {
                    rows: view.nrows(),
                    cols: view.ncols(),
                });
            }
            view.nrows()
        };
        for idx in 0..V {
            let block = self.jacobians.get_jacobian(idx);
            if block.nrows() != new_rows {
                return Err(EdgeError::JacobianRowMismatch {
                    slot: idx,
                    rows: block.nrows(),
                    expected: new_rows,
                });
            }
        }
        self.info = info;
        self.invalidate();
        Ok(())
    }

    /// Replace the information matrix, validating dimensions against the
    /// cached Jacobian blocks, and invalidate the linearization.
    ///
    /// # Panics
    ///
    /// Panics when [`Self::try_set_info`] fails.
    pub fn set_info(&mut self, info: I) {
        self.try_set_info(info)
            .unwrap_or_else(|err| crate::utils::fatal(format!("set_info: {err}")));
    }

    /// Replace the edge's vertex ids and invalidate the linearization.
    pub const fn set_vertices(&mut self, vertices: [usize; V]) {
        self.vertices = vertices;
        self.invalidate();
    }

    /// Replace all Jacobian blocks after validating their shapes against the
    /// information matrix, and invalidate the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when block shapes do not match the edge state.
    pub fn try_set_jacobians(&mut self, jacobians: J) -> Result<(), EdgeError> {
        Self::validate_state(&self.info, &jacobians)?;
        self.jacobians = jacobians;
        self.invalidate();
        Ok(())
    }

    /// Replace all Jacobian blocks after validating their shapes against the
    /// information matrix, and invalidate the linearization.
    pub fn set_jacobians(&mut self, jacobians: J) {
        self.try_set_jacobians(jacobians)
            .unwrap_or_else(|err| crate::utils::fatal(format!("set_jacobians: {err}")));
    }

    /// Replace one Jacobian block after validating its shape, and invalidate
    /// the linearization.
    ///
    /// # Errors
    ///
    /// Returns [`EdgeError`] when `idx` is out of range or `block` does not
    /// match the residual rows and expected per-vertex columns.
    pub fn try_set_jacobian(
        &mut self,
        idx: usize,
        block: &na::DMatrix<f64>,
    ) -> Result<(), EdgeError> {
        if idx >= V {
            return Err(EdgeError::JacobianSlotOutOfRange {
                slot: idx,
                expected: V,
            });
        }
        let info_rows = self.info.to_dmv().nrows();
        let current_cols = self.jacobians.get_jacobian(idx).ncols();
        if block.nrows() != info_rows {
            return Err(EdgeError::JacobianRowMismatch {
                slot: idx,
                rows: block.nrows(),
                expected: info_rows,
            });
        }
        if block.ncols() != current_cols {
            return Err(EdgeError::JacobianColumnMismatch {
                slot: idx,
                cols: block.ncols(),
                expected: current_cols,
            });
        }
        self.jacobians.set_jacobian(idx, block);
        self.invalidate();
        Ok(())
    }

    /// Replace one Jacobian block after validating its shape, and invalidate
    /// the linearization.
    ///
    /// # Panics
    ///
    /// Panics when [`Self::try_set_jacobian`] fails.
    pub fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        self.try_set_jacobian(idx, block)
            .unwrap_or_else(|err| crate::utils::fatal(format!("set_jacobian: {err}")));
    }

    /// Internal access for edge implementations writing freshly computed
    /// Jacobians; invalidates the cached linearization state.
    pub(crate) const fn jacobians_mut(&mut self) -> &mut J {
        self.invalidate();
        &mut self.jacobians
    }
}

/// Clone a concrete edge into the solver's trait object.
pub trait BoxCopyEdge {
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait>;
}

impl<T> BoxCopyEdge for T
where
    T: EdgeEvaluateTrait + ComputeJacobianTrait + Clone + 'static,
{
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn EdgeTrait> {
    fn clone(&self) -> Self {
        self.clone_as_box_edge()
    }
}

pub trait EdgeTraitBase: Any + CastAsAny {
    fn get_vertices(&self) -> Vec<usize>;
    fn get_vertices_size(&self) -> usize;
    fn get_residual_size(&self) -> usize;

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
    /// optimization coordinate of that vertex. An out-of-range index panics.
    ///
    /// Like [`Self::get_info`], this returns a borrowed dynamic view across
    /// the object-safe edge boundary; fixed-size storage remains in the
    /// edge's concrete Jacobian tuple.
    ///
    /// TODO: replace panicking positional access with typed per-vertex handles
    /// or fallible access so callers cannot mismatch an index, vertex list,
    /// and Jacobian block.
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;
    fn get_hessian(&self) -> na::DMatrix<f64>;

    /// Whether this factor is a linear separator/marginal factor rather than
    /// an ordinary measurement factor.
    fn is_linear_factor(&self) -> bool {
        false
    }

    /// Factor ids whose cost this linear factor already represents.
    fn subsumed_factors(&self) -> &[usize] {
        &[]
    }

    /// True if `compute_jacobians` has run.
    fn is_linearized(&self) -> bool;
}

impl<T, I, J, VertexTypes, const V: usize, Mode, Kind> EdgeTraitBase
    for BaseEdge<T, I, V, J, VertexTypes, Mode, Kind>
where
    VertexTypes: VertexTuple + VertexArity<V>,
    T: 'static,
    J: Copy + 'static + JacobianTuple + JacobianArity<V>,
    I: ToDMatrix + SqMatrixTrait + 'static,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
{
    #[allow(clippy::needless_range_loop)]
    fn get_hessian(&self) -> na::DMatrix<f64> {
        assert!(
            self.linearized.is_some(),
            "edge was not linearized: compute_jacobians was never called"
        );
        let info = self.info.to_dmv();
        assert_eq!(
            info.nrows(),
            info.ncols(),
            "edge information matrix must be square"
        );
        let jacobians: [DMatrixViewF64Dyn<'_>; V] =
            core::array::from_fn(|i| self.jacobians.get_jacobian(i));
        let mut dims = [0usize; V];
        let mut total_dim = 0usize;
        let mut max_dim = 0usize;
        for (i, jacobian) in jacobians.iter().enumerate() {
            assert_eq!(
                jacobian.nrows(),
                info.nrows(),
                "jacobian block {i} has {} rows, expected residual size {}",
                jacobian.nrows(),
                info.nrows(),
            );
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

        hessian
    }

    fn get_vertices_size(&self) -> usize {
        V
    }
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    /// Residual dimension, read off the information matrix.
    fn get_residual_size(&self) -> usize {
        self.info.to_dmv().nrows()
    }
    fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
        self.info.to_dmv()
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.jacobians.get_jacobian(idx)
    }

    fn is_linearized(&self) -> bool {
        self.linearized.is_some()
    }
}

/// Residual evaluation: implemented by every edge, independent of how its
/// Jacobians are obtained.
pub trait EdgeEvaluateTrait: EdgeTraitBase + Send + Sync {
    fn robust_weight(&self, _chi2: f64) -> f64 {
        1.0
    }

    fn get_chi2(&self, v: &[&dyn VertexTrait]) -> f64 {
        let info = self.get_info();
        let r = self.get_residual(v);
        let chi2 = r.dot(&(info * &r));
        0.5 * chi2
    }

    /// Fallible chi2 evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when the vertex slice does not match the edge.
    fn try_get_chi2(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<f64, crate::edges::vertex_tuple::VertexTupleError> {
        let info = self.get_info();
        let r = self.try_get_residual(v)?;
        let chi2 = r.dot(&(info * &r));
        Ok(0.5 * chi2)
    }

    /// Fallible residual evaluation.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when the vertex slice length/order/types do
    /// not match the edge's typed vertex tuple.
    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, crate::edges::vertex_tuple::VertexTupleError> {
        Ok(self.get_residual(v))
    }

    /// Evaluate the residual for the edge's vertices.
    ///
    /// `v` must contain exactly [`EdgeTraitBase::get_vertices_size`] vertices
    /// in [`EdgeTraitBase::get_vertices`] order, and every reference must have
    /// the concrete vertex type expected by the edge's `VertexTypes` tuple.
    /// The vertex tuple downcast panics on a length, order, or type mismatch;
    /// this slice contract is shared by residual evaluation, Jacobian
    /// computation, and [`Self::get_linear_term`].
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;

    /// Type of the vertex this edge expects at position `idx`, when it knows
    /// it. The graph validates this on fallible insertion, so a wrong type
    /// fails there instead of deep inside a solve.
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        let _ = idx;
        None
    }

    /// Human-readable type name corresponding to
    /// [`Self::vertex_type_id`], used in insertion diagnostics.
    fn vertex_type_name(&self, idx: usize) -> Option<&'static str> {
        let _ = idx;
        None
    }

    fn get_weighted_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let info = self.get_info();
        debug_assert!(
            crate::utils::is_symetric_dmv(&info),
            "edge information matrix must be symmetric"
        );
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
    /// must be the concrete vertex type expected at that position. This method
    /// first obtains `weighted_residual` through
    /// [`Self::get_weighted_residual`] -> [`Self::get_residual`] (which
    /// downcasts `v` through `VertexTypes`), then iterates `i in 0..v.len()`,
    /// calling `self.get_jacobian(i)` and using `v[i].get_optim_size()` for
    /// that segment.
    ///
    /// The implementation currently only checks the length with a debug-build
    /// `debug_assert_eq!`. Release builds do not validate length, order, or
    /// concrete types: a shorter slice can panic inside `get_residual`'s
    /// downcast, an extra element can panic in `get_jacobian`, and a
    /// same-length reordered slice can silently misassign Jacobian blocks to
    /// vertex offsets.
    ///
    /// TODO: derive ordering and offsets from the edge's own vertex tuple and
    /// validate the slice length/order/types once during graph insertion (or
    /// return a `Result` / accept typed vertex handles), so mismatched slices
    /// cannot reach this method.
    /// Fallible linear term.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when vertex slice evaluation fails.
    fn try_get_linear_term(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, crate::edges::vertex_tuple::VertexTupleError> {
        Ok(self.get_linear_term(v))
    }

    #[allow(clippy::needless_range_loop)]
    fn get_linear_term(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        debug_assert_eq!(
            v.len(),
            self.get_vertices_size(),
            "vertex slice length mismatch"
        );
        let weighted_residual = self.get_weighted_residual(v);

        let total_dof: usize = v.iter().map(|vertex| vertex.get_optim_size()).sum();
        let mut b = na::DVector::zeros(total_dof);

        let mut offset = 0;
        for i in 0..v.len() {
            let jacobian_i = self.get_jacobian(i);
            let dim_i = v[i].get_optim_size();

            let mut b_segment = b.rows_mut(offset, dim_i);
            b_segment.gemv(-1.0, &jacobian_i.transpose(), &weighted_residual, 0.0);
            offset += dim_i;
        }
        b
    }
}

/// Jacobian linearization: analytic for f64 edges, blanket autodiff for dual
/// edges.
pub trait ComputeJacobianTrait: EdgeTraitBase + Send + Sync {
    /// Fallible Jacobian linearization.
    ///
    /// # Errors
    ///
    /// Returns [`VertexTupleError`] when the vertex slice length/order/types do
    /// not match the edge's typed vertex tuple.
    fn try_compute_jacobians(
        &mut self,
        v: &[&dyn VertexTrait],
    ) -> Result<(), crate::edges::vertex_tuple::VertexTupleError> {
        self.compute_jacobians(v);
        Ok(())
    }

    /// Recompute and store the edge's Jacobian blocks at the states in `v`.
    ///
    /// `v` must satisfy the same contract as
    /// [`EdgeEvaluateTrait::get_residual`]: exact length, order matching
    /// [`EdgeTraitBase::get_vertices`], and expected concrete vertex types.
    /// Violations panic in the vertex tuple downcast. After success,
    /// [`EdgeTraitBase::is_linearized`] must be true.
    ///
    /// TODO: expose mismatches through a fallible graph/edge API instead of
    /// panicking during downcast.
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]);
}

/// Solver-facing edge: residual evaluation plus Jacobian linearization.
pub trait EdgeTrait: EdgeEvaluateTrait + ComputeJacobianTrait + BoxCopyEdge {}

impl<T> EdgeTrait for T where T: EdgeEvaluateTrait + ComputeJacobianTrait + BoxCopyEdge {}

/// Jacobian-computation mode for an edge (`Analytic` or `Autodiff`).
pub trait JacobianMode: Copy + Send + Sync + 'static {}

/// Hand-written Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Analytic;
impl JacobianMode for Analytic {}

/// Automatic-differentiation Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Autodiff;
impl JacobianMode for Autodiff {}

impl<T, I, J, VertexTypes, Mode, Kind, const V: usize> EdgeEvaluateTrait
    for BaseEdge<T, I, V, J, VertexTypes, Mode, Kind>
where
    T: Send + Sync + 'static,
    I: Send + Sync + 'static + ToDMatrix + SqMatrixTrait,
    J: Copy + Send + Sync + 'static + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    Self: EdgeTraitBase + TypedEdge<VertexTypes>,
{
    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, crate::edges::vertex_tuple::VertexTupleError> {
        let refs = VertexTypes::try_downcast(v)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        Ok(self.eval::<f64>(&data, &refs))
    }

    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.try_get_residual(v)
            .unwrap_or_else(|err| crate::utils::fatal(err.to_string()))
    }

    fn try_get_linear_term(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, crate::edges::vertex_tuple::VertexTupleError> {
        if v.len() != self.get_vertices_size() {
            return Err(
                crate::edges::vertex_tuple::VertexTupleError::LengthMismatch {
                    expected: self.get_vertices_size(),
                    actual: v.len(),
                },
            );
        }
        let info = self.get_info();
        let r = self.try_get_residual(v)?;
        let chi2 = r.dot(&(info * &r));
        let w = self.robust_weight(chi2);
        let weighted_residual = info * (r * w);

        let total_dof: usize = v.iter().map(|vertex| vertex.get_optim_size()).sum();
        let mut b = na::DVector::zeros(total_dof);

        let mut offset = 0;
        for i in 0..v.len() {
            let jacobian_i = self.get_jacobian(i);
            let dim_i = v[i].get_optim_size();

            let mut b_segment = b.rows_mut(offset, dim_i);
            b_segment.gemv(-1.0, &jacobian_i.transpose(), &weighted_residual, 0.0);
            offset += dim_i;
        }
        Ok(b)
    }

    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        VertexTypes::type_id_at(idx)
    }

    fn vertex_type_name(&self, idx: usize) -> Option<&'static str> {
        VertexTypes::type_name_at(idx)
    }

    fn robust_weight(&self, chi2: f64) -> f64 {
        Self::robust_weight(self, chi2)
    }
}

impl<T, I, J, VertexTypes, Kind, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VertexTypes, Analytic, Kind>
where
    Kind: Copy + Send + Sync + 'static,
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
    Self: EdgeTraitBase + AnalyticJacobian<VertexTypes>,
{
    fn try_compute_jacobians(
        &mut self,
        v: &[&dyn VertexTrait],
    ) -> Result<(), crate::edges::vertex_tuple::VertexTupleError> {
        let refs = VertexTypes::try_downcast(v)?;
        let data = VertexTypes::lift_data::<f64>(&refs);
        self.compute_jacobians_typed(&data, &refs);
        self.linearized = Some(());
        Ok(())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|err| crate::utils::fatal(err.to_string()));
    }
}

impl<T, I, J, VertexTypes, Kind, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VertexTypes, Autodiff, Kind>
where
    Kind: Copy + Send + Sync + 'static,
    T: Send + Sync + 'static,
    I: ToDMatrix + SqMatrixTrait + Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
    Self: EdgeTraitBase + TypedEdge<VertexTypes>,
{
    fn try_compute_jacobians(
        &mut self,
        v: &[&dyn VertexTrait],
    ) -> Result<(), crate::edges::vertex_tuple::VertexTupleError> {
        let refs = VertexTypes::try_downcast(v)?;
        let blocks = dual_jacobian::<Self, VertexTypes, V>(self, &refs);
        let jacobians = self.jacobians_mut();
        for (i, block) in blocks.iter().enumerate() {
            jacobians.set_jacobian(i, block);
        }
        self.linearized = Some(());
        Ok(())
    }

    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        self.try_compute_jacobians(v)
            .unwrap_or_else(|err| crate::utils::fatal(err.to_string()));
    }
}
