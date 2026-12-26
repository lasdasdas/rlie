#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::matrix::{DMatrixViewF64Dyn, SqMatrixTrait, ToDMatrix};
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

pub use crate::edges::jacobian_tuple::{JacobianArity, JacobianEntry, JacobianTuple};
pub use crate::edges::vertex_tuple::{
    AnalyticJacobian, TypedEdge, VertexArity, VertexSpec, VertexTuple, dual_jacobian,
};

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
    pub fn new(d: T, v: [usize; V], info: I) -> Self {
        let edge = Self {
            data: d,
            info,
            vertices: v,
            jacobians: <J as JacobianTuple>::new_empty(),
            linearized: None,
            _pd1: PhantomData,
        };
        Self::validate_state(&edge.info, &edge.jacobians);
        edge
    }

    fn validate_state(info: &I, jacobians: &J) {
        let info_view = info.to_dmv();
        assert_eq!(
            info_view.nrows(),
            info_view.ncols(),
            "edge information matrix must be square"
        );
        assert_eq!(
            <J as JacobianTuple>::LEN,
            V,
            "jacobian tuple arity must match edge vertex count"
        );
        for idx in 0..V {
            let block = jacobians.get_jacobian(idx);
            assert_eq!(
                block.nrows(),
                info_view.nrows(),
                "jacobian block {idx} has {} rows, expected residual size {}",
                block.nrows(),
                info_view.nrows(),
            );
        }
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
    /// # Panics
    ///
    /// Panics when `info` is not square or its residual dimension disagrees
    /// with a cached Jacobian block.
    pub fn set_info(&mut self, info: I) {
        let new_rows = {
            let view = info.to_dmv();
            assert_eq!(
                view.nrows(),
                view.ncols(),
                "edge information matrix must be square"
            );
            view.nrows()
        };
        for idx in 0..V {
            let block = self.jacobians.get_jacobian(idx);
            assert_eq!(
                block.nrows(),
                new_rows,
                "new information matrix has {new_rows} rows, but jacobian block {idx} has {}",
                block.nrows(),
            );
        }
        self.info = info;
        self.invalidate();
    }

    /// Replace the edge's vertex ids and invalidate the linearization.
    pub const fn set_vertices(&mut self, vertices: [usize; V]) {
        self.vertices = vertices;
        self.invalidate();
    }

    /// Replace all Jacobian blocks after validating their shapes against the
    /// information matrix, and invalidate the linearization.
    pub fn set_jacobians(&mut self, jacobians: J) {
        Self::validate_state(&self.info, &jacobians);
        self.jacobians = jacobians;
        self.invalidate();
    }

    /// Replace one Jacobian block after validating its shape, and invalidate
    /// the linearization.
    ///
    /// # Panics
    ///
    /// Panics when `idx` is out of range or `block` does not match the
    /// residual rows and expected per-vertex columns.
    pub fn set_jacobian(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        let info_rows = self.info.to_dmv().nrows();
        let current_cols = self.jacobians.get_jacobian(idx).ncols();
        assert_eq!(
            block.nrows(),
            info_rows,
            "jacobian block {idx} has {} rows, expected residual size {info_rows}",
            block.nrows(),
        );
        assert_eq!(
            block.ncols(),
            current_cols,
            "jacobian block {idx} has {} columns, expected {current_cols}",
            block.ncols(),
        );
        self.jacobians.set_jacobian(idx, block);
        self.invalidate();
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
    fn get_info(&self) -> DMatrixViewF64Dyn<'_>;
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_>;
    fn get_hessian(&self) -> na::DMatrix<f64>;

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
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;

    /// Type of the vertex this edge expects at position `idx`, when it knows
    /// it. The graph asserts it on insertion, so a swapped vertex id fails
    /// there instead of deep inside a solve.
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        let _ = idx;
        None
    }

    fn get_weighted_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let info = self.get_info();
        debug_assert!(
            crate::utils::is_symetric_dmv(&info),
            "edge information matrix must be symmetric"
        );
        info * self.get_residual(v)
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
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple + JacobianArity<V>,
    VertexTypes: VertexTuple + VertexArity<V>,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    Self: EdgeTraitBase + TypedEdge<VertexTypes>,
{
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let refs = VertexTypes::downcast(v);
        let data = VertexTypes::lift_data::<f64>(&refs);
        let storage = VertexTypes::storage(&refs);
        self.eval::<f64>(&data, &storage)
    }

    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        VertexTypes::type_id_at(idx)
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
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let refs = VertexTypes::downcast(v);
        let data = VertexTypes::lift_data::<f64>(&refs);
        let storage = VertexTypes::storage(&refs);
        self.compute_jacobians_typed(&data, &storage);
        self.linearized = Some(());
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
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let refs = VertexTypes::downcast(v);
        let blocks = dual_jacobian::<Self, VertexTypes, V>(self, &refs);
        let jacobians = self.jacobians_mut();
        for (i, block) in blocks.iter().enumerate() {
            jacobians.set_jacobian(i, block);
        }
        self.linearized = Some(());
    }
}
