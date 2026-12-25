#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{DMatrixViewF64Dyn, LieTrait, SqMatrixTrait, ToDMatrix, Wrapper};
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

use crate::assert_is_symetric_d;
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
    ImplMarkerT: JacobianMode,
> {
    pub data: T,
    pub info: I,
    pub vertices: [usize; V],
    pub jacobians: J,
    /// Set by `compute_jacobians` when the measurement cannot be used at the
    /// current state (e.g. a point behind the camera): the jacobians are zero
    /// on purpose and the factor does not constrain anything.
    pub inert: bool,
    _pd1: PhantomData<(VTypes, ImplMarkerT)>,
}

impl<T, I, const V: usize, ImplMarkerT: JacobianMode, J: Copy + JacobianTuple, VTypes: VertexTuple>
    BaseEdge<T, I, V, J, VTypes, ImplMarkerT>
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
    fn get_info(&self) -> na::DMatrix<f64>;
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

impl<T, LieType, Info, J, LiePart, const V: usize, VTypes, ImplMarkerT> EdgeTraitBase
    for BaseEdge<Wrapper<T, LieType, LiePart>, Info, V, J, VTypes, ImplMarkerT>
where
    VTypes: VertexTuple,
    LieType: LieTrait + Copy + 'static,
    T: 'static,
    J: Copy + 'static + JacobianTuple,
    Info: ToDMatrix + SqMatrixTrait + 'static,
    ImplMarkerT: JacobianMode,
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

        // Determine total dimension of all connected vertices
        let mut dims = Vec::with_capacity(V);
        let mut total_dim = 0;
        for i in 0..V {
            let ji = self.get_jacobian(i); // cheap borrowed view
            debug_assert_eq!(
                ji.nrows(),
                info.nrows(),
                "jacobian block {i} has {} rows, expected the residual size {}",
                ji.nrows(),
                info.nrows(),
            );
            dims.push(ji.ncols());
            total_dim += ji.ncols();
        }

        // Omega * J_j does not depend on i: compute it once per vertex.
        let omega_j: Vec<na::DMatrix<f64>> = (0..V).map(|j| &info * self.get_jacobian(j)).collect();

        // Build the full Hessian matrix H = J^T * Omega * J
        let mut hessian = na::DMatrix::zeros(total_dim, total_dim);
        let mut row_offset = 0;
        for i in 0..V {
            let ji = self.get_jacobian(i);
            let row_dim = dims[i];
            let mut col_offset = 0;
            for j in 0..V {
                let col_dim = dims[j];
                let block = ji.transpose() * &omega_j[j];
                hessian
                    .view_mut((row_offset, col_offset), (row_dim, col_dim))
                    .copy_from(&block);
                col_offset += col_dim;
            }
            row_offset += row_dim;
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
    fn get_info(&self) -> na::DMatrix<f64> {
        self.info.to_dm()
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

    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        assert_is_symetric_d!(&self.get_info());
        self.get_info() * self.get_residual(v)
    }

    #[allow(clippy::needless_range_loop)]
    fn get_b_vec(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        let omega_r = self.get_residual_i(v);

        let total_dof: usize = v.iter().map(|vertex| vertex.get_optim_size()).sum();
        let mut b = na::DVector::zeros(total_dof);

        let mut offset = 0;
        for i in 0..v.len() {
            let jacobian_i = self.get_jacobian(i);
            let dim_i = v[i].get_optim_size();

            let mut b_segment = b.rows_mut(offset, dim_i);
            b_segment.gemv(-1.0, &jacobian_i.transpose(), &omega_r, 0.0);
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
pub trait JacobianMode: Copy + Send + Sync + 'static {
    type Kind: Copy + Send + Sync + 'static;
}

/// Mode marker for hand-written Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Analytic<K>(PhantomData<K>);

/// Mode marker for automatic-differentiation Jacobians.
#[derive(Clone, Copy, Debug, Default)]
pub struct Autodiff<K>(PhantomData<K>);

impl<K: Copy + Send + Sync + 'static> JacobianMode for Analytic<K> {
    type Kind = K;
}
impl<K: Copy + Send + Sync + 'static> JacobianMode for Autodiff<K> {
    type Kind = K;
}

impl<T, I, J, VTypes, M, const V: usize> EdgeEvaluateTrait for BaseEdge<T, I, V, J, VTypes, M>
where
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + JacobianTuple,
    VTypes: VertexTuple,
    M: JacobianMode,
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

impl<T, I, J, VTypes, K, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VTypes, Analytic<K>>
where
    K: Copy + Send + Sync + 'static,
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

impl<T, I, J, VTypes, K, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VTypes, Autodiff<K>>
where
    K: Copy + Send + Sync + 'static,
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
