#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::lie::{DMatrixViewF64Dyn, LieTrait, SqMatrixTrait, ToDMatrix, Wrapper};
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

use crate::assert_non_zero;

pub use crate::edges::jacobian_tuple::{JacobianEntry, JacobianTuple};
pub use crate::edges::vertex_tuple::{
    AnalyticJacobian, TypedEdge, VertexSpec, VertexTuple, dual_jacobian,
};

#[derive(Clone)]
pub struct BaseEdge<
    T,
    I,
    const V: usize,
    J: Copy + JacobianTuple,
    VTypes: VertexTuple,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
> {
    pub data: T,
    pub info: I,
    pub vertices: [usize; V],
    pub jacobians: J,
    /// Set by `compute_jacobians` when the measurement cannot be used at the
    /// current state (e.g. a point behind the camera): the jacobians are zero
    /// on purpose and the factor does not constrain anything.
    inert: bool,
    _pd1: PhantomData<(VTypes, Mode, Kind)>,
}

impl<
    T,
    I,
    const V: usize,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    J: Copy + JacobianTuple,
    VTypes: VertexTuple,
> BaseEdge<T, I, V, J, VTypes, Mode, Kind>
{
    pub fn new(d: T, v: [usize; V], info: I) -> Self {
        Self {
            data: d,
            info,
            vertices: v,
            jacobians: <J as JacobianTuple>::new_empty(),
            inert: false,
            _pd1: PhantomData,
        }
    }

    pub fn data(&self) -> &T {
        &self.data
    }

    pub fn info_ref(&self) -> &I {
        &self.info
    }

    pub fn jacobians(&self) -> &J {
        &self.jacobians
    }

    pub fn set_inert(&mut self, inert: bool) {
        self.inert = inert;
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

    /// True if any jacobian block is non-zero, i.e. the edge was linearized.
    /// Blocks may be legitimately zero (e.g. a point behind the camera).
    fn has_jacobians(&self) -> bool {
        (0..self.get_vertices_size()).any(|i| self.get_jacobian(i).iter().any(|x| *x != 0.0))
    }

    /// True if the measurement cannot be used at the current state, in which
    /// case the zero jacobians are deliberate and the factor is skipped.
    fn is_inert(&self) -> bool {
        false
    }
}

impl<T, LieType, Info, J, LiePart, const V: usize, VTypes, Mode, Kind> EdgeTraitBase
    for BaseEdge<Wrapper<T, LieType, LiePart>, Info, V, J, VTypes, Mode, Kind>
where
    VTypes: VertexTuple,
    LieType: LieTrait + Copy + 'static,
    T: 'static,
    J: Copy + 'static + JacobianTuple,
    Info: ToDMatrix + SqMatrixTrait + 'static,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    LiePart: 'static,
{
    #[allow(clippy::needless_range_loop)]
    fn get_hessian(&self) -> na::DMatrix<f64> {
        let info = self.get_info();
        assert_non_zero!(info);
        debug_assert!(
            self.has_jacobians() || self.is_inert(),
            "every jacobian block is zero: compute_jacobians was never called"
        );

        let mut dims = [0usize; V];
        let mut total_dim = 0usize;
        for i in 0..V {
            let ji = self.get_jacobian(i);
            debug_assert_eq!(
                ji.nrows(),
                info.nrows(),
                "jacobian block {i} has {} rows, expected the residual size {}",
                ji.nrows(),
                info.nrows(),
            );
            dims[i] = ji.ncols();
            total_dim += ji.ncols();
        }

        let mut hessian = na::DMatrix::zeros(total_dim, total_dim);
        let mut col_offset = 0usize;
        for j in 0..V {
            let col_dim = dims[j];
            let omega_j = &info * self.get_jacobian(j);
            let mut row_offset = 0usize;
            for i in 0..V {
                let row_dim = dims[i];
                let ji = self.get_jacobian(i);
                hessian
                    .view_mut((row_offset, col_offset), (row_dim, col_dim))
                    .gemm(1.0, &ji.transpose(), &omega_j, 0.0);
                row_offset += row_dim;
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
        Info::nrows()
    }
    fn get_info(&self) -> DMatrixViewF64Dyn<'_> {
        self.info.to_dmv()
    }
    fn get_jacobian(&self, idx: usize) -> DMatrixViewF64Dyn<'_> {
        self.jacobians.get_jacobian(idx)
    }

    fn is_inert(&self) -> bool {
        self.inert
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
        debug_assert!(crate::utils::is_symetric_d(&info.clone_owned()));
        &info * self.get_residual(v)
    }

    #[allow(clippy::needless_range_loop)]
    fn get_linear_term(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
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

impl<T, I, J, VTypes, Mode, Kind, const V: usize> EdgeEvaluateTrait
    for BaseEdge<T, I, V, J, VTypes, Mode, Kind>
where
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple,
    VTypes: VertexTuple,
    Mode: JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    Self: EdgeTraitBase + TypedEdge<VTypes>,
{
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let refs = VTypes::downcast(v);
        let data = VTypes::lift_data::<f64>(&refs);
        let storage = VTypes::storage(&refs);
        self.eval::<f64>(&data, &storage)
    }

    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        VTypes::type_id_at(idx)
    }
}

impl<T, I, J, VTypes, Kind, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VTypes, Analytic, Kind>
where
    Kind: Copy + Send + Sync + 'static,
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple,
    VTypes: VertexTuple,
    Self: EdgeTraitBase + AnalyticJacobian<VTypes>,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let refs = VTypes::downcast(v);
        let data = VTypes::lift_data::<f64>(&refs);
        let storage = VTypes::storage(&refs);
        self.compute_jacobians_typed(&data, &storage);
    }
}

impl<T, I, J, VTypes, Kind, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VTypes, Autodiff, Kind>
where
    Kind: Copy + Send + Sync + 'static,
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple,
    VTypes: VertexTuple,
    Self: EdgeTraitBase + TypedEdge<VTypes>,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let refs = VTypes::downcast(v);
        let blocks = dual_jacobian::<Self, VTypes, V>(self, &refs);
        for (i, block) in blocks.iter().enumerate() {
            self.jacobians.set_jacobian(i, block);
        }
    }
}
