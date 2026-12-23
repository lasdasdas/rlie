#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{LieTrait, MatrixTrait, SqMatrixTrait, ToDMatrix, Wrapper};
use crate::utils::{CastAsAny, VertexCastError};
use crate::vertices::vertex::VertexTrait;

use crate::assert_is_symetric_d;
use crate::assert_non_zero;

/// Container of per-vertex jacobian blocks, zero-initialized on construction.
pub trait NewTupleJacobians {
    fn new_empty() -> Self;
    /// The `idx`-th jacobian block. Panics if `idx` is out of range.
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64>;
}

pub trait IsWrapper: MatrixTrait {}

impl<T, M, LiePart> IsWrapper for Wrapper<T, M, LiePart> where Self: MatrixTrait {}

/// `NewTuple` jacobians will simply be implemented with tuples.
impl<T1> NewTupleJacobians for (T1,)
where
    T1: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(),)
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 1 block"),
        }
    }
}

impl<T1, T2> NewTupleJacobians for (T1, T2)
where
    T1: ToDMatrix + IsWrapper,
    T2: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            1 => self.1.to_dmv(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 2 blocks"),
        }
    }
}

impl<T1, T2, T3> NewTupleJacobians for (T1, T2, T3)
where
    T1: ToDMatrix + IsWrapper,
    T2: ToDMatrix + IsWrapper,
    T3: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            1 => self.1.to_dmv(),
            2 => self.2.to_dmv(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 3 blocks"),
        }
    }
}

impl<T1, T2, T3, T4> NewTupleJacobians for (T1, T2, T3, T4)
where
    T1: ToDMatrix + IsWrapper,
    T2: ToDMatrix + IsWrapper,
    T3: ToDMatrix + IsWrapper,
    T4: ToDMatrix + IsWrapper,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros(), T4::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        match idx {
            0 => self.0.to_dmv(),
            1 => self.1.to_dmv(),
            2 => self.2.to_dmv(),
            3 => self.3.to_dmv(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 4 blocks"),
        }
    }
}

#[derive(Clone)]
pub struct BaseEdge<T, I, const V: usize, J: Copy + NewTupleJacobians, ImplMarkerT: Copy> {
    pub data: T,
    pub info: I,
    pub vertices: [usize; V],
    pub jacobians: J,
    /// Set by `compute_jacobians` when the measurement cannot be used at the
    /// current state (e.g. a point behind the camera): the jacobians are zero
    /// on purpose and the factor does not constrain anything.
    pub inert: bool,
    _pd1: PhantomData<ImplMarkerT>,
}

impl<T, I, const V: usize, ImplMarkerT: Copy, J: Copy + NewTupleJacobians>
    BaseEdge<T, I, V, J, ImplMarkerT>
{
    pub fn new(d: T, v: [usize; V], info: I) -> Self {
        Self {
            data: d,
            info,
            vertices: v,
            jacobians: <J as NewTupleJacobians>::new_empty(),
            inert: false,
            _pd1: PhantomData,
        }
    }
}

// EdgeTraitBase has:
// 1. Implementation of functions that will used as generic outside of VertexTrait
// 2. Conversions to dyn EdgeTraitBase to perform dynamic dispatch

pub trait BoxCopyEdge {
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait>;
}

impl<T> BoxCopyEdge for T
where
    T: Clone + EdgeTrait,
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
    fn get_info(&self) -> na::DMatrixView<'_, f64>;
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64>;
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

// Blanket implementation for any LieType with underlying square SMatrix types
// No need to have special impls as these are meant to be struct
// properties.
impl<T, LieType, Info, J, LiePart, const V: usize, ImplMarkerT> EdgeTraitBase
    for BaseEdge<Wrapper<T, LieType, LiePart>, Info, V, J, ImplMarkerT>
where
    LieType: LieTrait + Copy + 'static,
    T: 'static,
    J: Copy + 'static + NewTupleJacobians,
    Info: ToDMatrix + SqMatrixTrait + 'static,
    ImplMarkerT: 'static + Copy,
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
        let mut total_dim = 0;
        let mut dims = Vec::with_capacity(V);
        for i in 0..V {
            let dim = self.get_jacobian(i).ncols();
            debug_assert_eq!(
                self.get_jacobian(i).nrows(),
                info.nrows(),
                "jacobian block {i} has {} rows, expected the residual size {}",
                self.get_jacobian(i).nrows(),
                info.nrows(),
            );
            dims.push(dim);
            total_dim += dim;
        }

        // Build the full Hessian matrix H = J^T * Omega * J
        let mut hessian = na::DMatrix::zeros(total_dim, total_dim);

        let mut row_offset = 0;
        for i in 0..V {
            let ji = self.get_jacobian(i);
            let row_dim = dims[i];

            let mut col_offset = 0;
            for j in 0..V {
                let jj = self.get_jacobian(j);
                let col_dim = dims[j];

                // Block H_ij = Ji^T * Omega * Jj
                // We use Ji.transpose() * (Omega * Jj)
                let block = ji.transpose() * (info * jj);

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
    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        self.info.to_dmv()
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        self.jacobians.get_jacobian(idx)
    }

    fn is_inert(&self) -> bool {
        self.inert
    }
}

// EdgeTrait will be implemented with different impl traits.
// Only compute_jacobians and get_residual are mandatory
pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge + Send + Sync {
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]);
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;

    /// Type of the vertex this edge expects at position `idx`, when it knows
    /// it. The graph asserts it on insertion, so a swapped vertex id fails
    /// there instead of deep inside a solve.
    fn vertex_type_id(&self, idx: usize) -> Option<std::any::TypeId> {
        let _ = idx;
        None
    }

    /// Checked form of [`Self::get_residual`].
    ///
    /// The default implementation defers to [`Self::get_residual`]; edges that
    /// inspect their vertices override it.
    ///
    /// # Errors
    /// `VertexCastError` if the vertices are not of the expected type.
    fn try_get_residual(
        &self,
        v: &[&dyn VertexTrait],
    ) -> Result<na::DVector<f64>, VertexCastError> {
        Ok(self.get_residual(v))
    }

    /// Checked form of [`Self::compute_jacobians`].
    ///
    /// # Errors
    /// `VertexCastError` if the vertices are not of the expected type.
    fn try_compute_jacobians(&mut self, v: &[&dyn VertexTrait]) -> Result<(), VertexCastError> {
        self.compute_jacobians(v);
        Ok(())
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
