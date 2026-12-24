#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{
    FromDMatrix, LieTrait, MatrixTrait, SqMatrixTrait, ToDMatrix, VertexDataFamily, Wrapper,
};
use crate::lie_types::scalar::{Dual, LieScalar};
use crate::utils::CastAsAny;
use crate::vertices::vertex::VertexTrait;

use crate::assert_is_symetric_d;
use crate::assert_non_zero;

/// Container of per-vertex jacobian blocks, zero-initialized on construction.
pub trait NewTupleJacobians {
    fn new_empty() -> Self;
    /// The `idx`-th jacobian block. Panics if `idx` is out of range.
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64>;

    /// Replace the `idx`-th jacobian block from an owned f64 matrix.
    fn set_jacobian_block(&mut self, idx: usize, block: &na::DMatrix<f64>);
}

pub trait IsWrapper: MatrixTrait {}

/// A fixed-size f64 Jacobian block stored in an edge's jacobian tuple.
pub trait JacobianBlock: ToDMatrix + FromDMatrix + IsWrapper {}

impl<T> JacobianBlock for T where T: ToDMatrix + FromDMatrix + IsWrapper {}

impl<T, M, LiePart> IsWrapper for Wrapper<T, M, LiePart> where Self: MatrixTrait {}

/// `NewTuple` jacobians will simply be implemented with tuples.
impl<T1> NewTupleJacobians for (T1,)
where
    T1: JacobianBlock,
{
    fn new_empty() -> Self {
        (T1::zeros(),)
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64> {
        match idx {
            0 => self.0.to_dm(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 1 block"),
        }
    }
    fn set_jacobian_block(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian_block: {idx}, tuple has 1 block"),
        }
    }
}

impl<T1, T2> NewTupleJacobians for (T1, T2)
where
    T1: JacobianBlock,
    T2: JacobianBlock,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64> {
        match idx {
            0 => self.0.to_dm(),
            1 => self.1.to_dm(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 2 blocks"),
        }
    }
    fn set_jacobian_block(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian_block: {idx}, tuple has 2 blocks"),
        }
    }
}

impl<T1, T2, T3> NewTupleJacobians for (T1, T2, T3)
where
    T1: JacobianBlock,
    T2: JacobianBlock,
    T3: JacobianBlock,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64> {
        match idx {
            0 => self.0.to_dm(),
            1 => self.1.to_dm(),
            2 => self.2.to_dm(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 3 blocks"),
        }
    }
    fn set_jacobian_block(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian_block: {idx}, tuple has 3 blocks"),
        }
    }
}

impl<T1, T2, T3, T4> NewTupleJacobians for (T1, T2, T3, T4)
where
    T1: JacobianBlock,
    T2: JacobianBlock,
    T3: JacobianBlock,
    T4: JacobianBlock,
{
    fn new_empty() -> Self {
        (T1::zeros(), T2::zeros(), T3::zeros(), T4::zeros())
    }
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64> {
        match idx {
            0 => self.0.to_dm(),
            1 => self.1.to_dm(),
            2 => self.2.to_dm(),
            3 => self.3.to_dm(),
            _ => panic!("Called out of range in get_jacobian: {idx}, tuple has 4 blocks"),
        }
    }
    fn set_jacobian_block(&mut self, idx: usize, block: &na::DMatrix<f64>) {
        match idx {
            0 => self.0 = T1::from_dm(block.clone()),
            1 => self.1 = T2::from_dm(block.clone()),
            2 => self.2 = T3::from_dm(block.clone()),
            3 => self.3 = T4::from_dm(block.clone()),
            _ => panic!("Called out of range in set_jacobian_block: {idx}, tuple has 4 blocks"),
        }
    }
}

#[derive(Clone)]
pub struct BaseEdge<
    T,
    I,
    const V: usize,
    J: Copy + NewTupleJacobians,
    VTypes: VertexTuple,
    ImplMarkerT: Copy,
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

impl<T, I, const V: usize, ImplMarkerT: Copy, J: Copy + NewTupleJacobians, VTypes: VertexTuple>
    BaseEdge<T, I, V, J, VTypes, ImplMarkerT>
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

/// Clone a concrete edge into the solver's trait object.
pub trait BoxCopyEdge {
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait>;
}

/// Implement [`BoxCopyEdge`] for a concrete edge type.
#[macro_export]
macro_rules! impl_box_copy_edge {
    ($t:ty) => {
        impl $crate::edges::edge::BoxCopyEdge for $t {
            fn clone_as_box_edge(&self) -> Box<dyn $crate::edges::edge::EdgeTrait> {
                Box::new(self.clone())
            }
        }
    };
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
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64>;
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
impl<T, LieType, Info, J, LiePart, const V: usize, VTypes, ImplMarkerT> EdgeTraitBase
    for BaseEdge<Wrapper<T, LieType, LiePart>, Info, V, J, VTypes, ImplMarkerT>
where
    VTypes: VertexTuple,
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
                let block = ji.transpose() * (&info * &jj);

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
    fn get_jacobian(&self, idx: usize) -> na::DMatrix<f64> {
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

/// The two halves of a vertex type: optimizable `Data` (lifted and perturbed
/// for dual arithmetic) and `Storage` (f64 metadata, borrowed unchanged).
/// Marks the pair of edge markers (`AnalyticMarker` and its
/// `AutodiffMarker` twin) that share one `TypedEdge::eval` implementation.
///
/// The marker only selects how Jacobians are computed; the residual over any
/// scalar is a property of the edge's data, not of its marker.
pub trait ResidualKind<VTypes: VertexTuple>: Copy + Send + Sync + 'static {}

pub trait VertexSpec: VertexTrait + 'static {
    type Data: VertexDataFamily;
    type Storage;
    const OPTIM_SIZE: usize;

    fn data(&self) -> <Self::Data as VertexDataFamily>::Of<f64>;
    fn storage(&self) -> &Self::Storage;
}

macro_rules! impl_vertex_spec {
    ($vtype:ty, $data:ty, $storage:ty, $size:expr) => {
        impl VertexSpec for $vtype {
            type Data = $data;
            type Storage = $storage;
            const OPTIM_SIZE: usize = $size;

            fn data(&self) -> <$data as crate::lie_types::lie::VertexDataFamily>::Of<f64> {
                self.data
            }
            fn storage(&self) -> &Self::Storage {
                &self.storage
            }
        }
    };
}

impl_vertex_spec!(
    crate::vertices::vertex::LieVertex<crate::lie_types::se3::SE3>,
    crate::lie_types::lie::ManifoldW<crate::lie_types::se3::SE3>,
    std::marker::PhantomData<crate::vertices::vertex::NoneT>,
    6
);
impl_vertex_spec!(
    crate::vertices::vertex::LieVertex<crate::lie_types::se2::SE2>,
    crate::lie_types::lie::ManifoldW<crate::lie_types::se2::SE2>,
    std::marker::PhantomData<crate::vertices::vertex::NoneT>,
    3
);
impl_vertex_spec!(
    crate::vertices::vertex::LieVertex<crate::lie_types::so3::SO3>,
    crate::lie_types::lie::ManifoldW<crate::lie_types::so3::SO3>,
    std::marker::PhantomData<crate::vertices::vertex::NoneT>,
    3
);
impl_vertex_spec!(
    crate::vertices::vertex::PointLieVertex<crate::lie_types::se3::SE3>,
    crate::lie_types::lie::PointW<crate::lie_types::se3::SE3>,
    std::marker::PhantomData<crate::vertices::vertex::NoneT>,
    3
);
impl_vertex_spec!(
    crate::vertices::vertex::PointLieVertex<crate::lie_types::se2::SE2>,
    crate::lie_types::lie::PointW<crate::lie_types::se2::SE2>,
    std::marker::PhantomData<crate::vertices::vertex::NoneT>,
    2
);
impl_vertex_spec!(
    crate::vertices::vertex::CamVertex,
    crate::lie_types::lie::ManifoldW<crate::lie_types::se3::SE3>,
    crate::vertices::vertex::CameraIntrinsics,
    6
);

/// A tuple of vertex types that an edge connects to.
pub trait VertexTuple: 'static + Send + Sync {
    const LEN: usize;
    type RefTuple<'a>;
    type DataTuple<S: LieScalar>;
    type StorageTuple<'a>;

    fn type_id_at(idx: usize) -> Option<std::any::TypeId>;
    fn optim_size_at(idx: usize) -> usize;
    fn downcast<'a>(v: &'a [&'a dyn VertexTrait]) -> Self::RefTuple<'a>;
    fn lift_data<S: LieScalar>(refs: &Self::RefTuple<'_>) -> Self::DataTuple<S>;
    fn storage<'a>(refs: &Self::RefTuple<'a>) -> Self::StorageTuple<'a>;
    fn perturb(refs: &Self::RefTuple<'_>, data: &mut Self::DataTuple<Dual>, vi: usize, k: usize);
}

macro_rules! impl_vertex_tuple {
    ($($idx:tt : $V:ident),+ ; $len:expr) => {
        impl<$($V: VertexSpec),+> VertexTuple for ($($V,)+) {
            const LEN: usize = $len;
            type RefTuple<'a> = ($(&'a $V,)+);
            type DataTuple<S: LieScalar> = ($(<$V::Data as VertexDataFamily>::Of<S>,)+);
            type StorageTuple<'a> = ($(&'a $V::Storage,)+);

            fn type_id_at(idx: usize) -> Option<std::any::TypeId> {
                match idx {
                    $($idx => Some(std::any::TypeId::of::<$V>()),)+
                    _ => None,
                }
            }

            fn optim_size_at(idx: usize) -> usize {
                match idx {
                    $($idx => $V::OPTIM_SIZE,)+
                    _ => panic!("vertex index {idx} out of range for {}-vertex edge", $len),
                }
            }

            fn downcast<'a>(v: &'a [&'a dyn VertexTrait]) -> Self::RefTuple<'a> {
                assert_eq!(v.len(), $len);
                ($(
                    v[$idx].as_any().downcast_ref::<$V>().unwrap_or_else(|| {
                        panic!("edge expected {}", std::any::type_name::<$V>())
                    }),
                )+)
            }

            fn lift_data<S: LieScalar>(refs: &Self::RefTuple<'_>) -> Self::DataTuple<S> {
                ($(
                    <$V::Data as VertexDataFamily>::lift::<S>(refs.$idx.data()),
                )+)
            }

            fn storage<'a>(refs: &Self::RefTuple<'a>) -> Self::StorageTuple<'a> {
                ($(refs.$idx.storage(),)+)
            }

            fn perturb(
                _refs: &Self::RefTuple<'_>,
                data: &mut Self::DataTuple<Dual>,
                vi: usize,
                k: usize,
            ) {
                match vi {
                    $($idx => <$V::Data as VertexDataFamily>::perturb(k, &mut data.$idx),)+
                    _ => panic!("vertex index {vi} out of range for {}-vertex edge", $len),
                }
            }
        }
    };
}

impl_vertex_tuple!(0: V0 ; 1);
impl_vertex_tuple!(0: V0, 1: V1 ; 2);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2 ; 3);
impl_vertex_tuple!(0: V0, 1: V1, 2: V2, 3: V3 ; 4);

/// A residual formula written once over any scalar of the edge's vertex types.
///
/// `data` holds the lifted optimizable vertex data, `storage` the untouched
/// f64 vertex metadata (e.g. camera intrinsics).
pub trait TypedEdge<VTypes: VertexTuple> {
    fn eval<S: LieScalar>(
        &self,
        data: &VTypes::DataTuple<S>,
        storage: &VTypes::StorageTuple<'_>,
    ) -> na::DVector<S>;
}

/// Hand-written f64 Jacobian linearization for analytic edges.
pub trait AnalyticJacobian<VTypes: VertexTuple> {
    fn compute_jacobians_typed(
        &mut self,
        data: &VTypes::DataTuple<f64>,
        storage: &VTypes::StorageTuple<'_>,
    );
}

/// Generic Jacobian blocks by forward-mode dual numbers, for any combination
/// of vertex kinds: each vertex's `Data` is lifted and perturbed along its own
/// optimization coordinates, storage stays f64, and blocks are rectangular
/// `(R, optim_size_i)`.
pub fn dual_jacobian<E, VTypes, const V: usize>(
    edge: &E,
    refs: &VTypes::RefTuple<'_>,
) -> [na::DMatrix<f64>; V]
where
    VTypes: VertexTuple,
    E: TypedEdge<VTypes>,
{
    let mut blocks: [na::DMatrix<f64>; V] = core::array::from_fn(|_| na::DMatrix::zeros(0, 0));
    let storage = VTypes::storage(refs);
    for vi in 0..V {
        let dim = VTypes::optim_size_at(vi);
        for k in 0..dim {
            let mut data = VTypes::lift_data::<Dual>(refs);
            VTypes::perturb(refs, &mut data, vi, k);
            let r = edge.eval::<Dual>(&data, &storage);
            if blocks[vi].is_empty() {
                blocks[vi] = na::DMatrix::zeros(r.len(), dim);
            }
            let eps = r.map(|d: Dual| d.eps);
            blocks[vi].column_mut(k).copy_from(&eps);
        }
    }
    blocks
}

/// Marker shared by all hand-written (analytic) edges.
#[derive(Clone, Copy, Debug, Default)]
pub struct AnalyticMarker;

/// Marks the dual instantiation of a Lie group as an autodiff edge marker.
///
/// `SE3<Dual>`, `SE2<Dual>` and `SO3<Dual>` are zero-sized types that already
/// encode the scalar, so they can serve directly as `BaseEdge`'s marker. Other
/// dual-specific residual formulas can define their own marker implementing
/// this trait.
pub trait AutodiffMarker: Copy + Send + Sync + 'static {}

impl AutodiffMarker for crate::lie_types::se3::SE3<Dual> {}
impl AutodiffMarker for crate::lie_types::se2::SE2<Dual> {}
impl AutodiffMarker for crate::lie_types::so3::SO3<Dual> {}

impl<T, I, J, VTypes, M, const V: usize> EdgeEvaluateTrait for BaseEdge<T, I, V, J, VTypes, M>
where
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + NewTupleJacobians,
    VTypes: VertexTuple,
    M: Copy + Send + Sync + 'static,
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

/// Implement [`ComputeJacobianTrait`] for an analytic edge by delegating to
/// its typed `AnalyticJacobian` body.
#[macro_export]
macro_rules! impl_analytic_compute {
    ($marker:ty, $edge:ty, $v:expr) => {
        impl $crate::edges::edge::ComputeJacobianTrait
            for $crate::edges::edge::BaseEdge<
                <$edge as $crate::edges::edge::EdgeData>::T,
                <$edge as $crate::edges::edge::EdgeData>::I,
                $v,
                <$edge as $crate::edges::edge::EdgeData>::J,
                <$edge as $crate::edges::edge::EdgeData>::VTypes,
                $marker,
            >
        {
            fn compute_jacobians(&mut self, v: &[&dyn $crate::vertices::vertex::VertexTrait]) {
                let refs = <$edge as $crate::edges::edge::EdgeData>::VTypes::downcast(v);
                let data =
                    <$edge as $crate::edges::edge::EdgeData>::VTypes::lift_data::<f64>(&refs);
                let storage = <$edge as $crate::edges::edge::EdgeData>::VTypes::storage(&refs);
                $crate::edges::edge::AnalyticJacobian::compute_jacobians_typed(
                    self, &data, &storage,
                );
            }
        }
    };
}

/// Expose `BaseEdge`'s parameters to the `impl_analytic_compute!` macro.
pub trait EdgeData {
    type T;
    type I;
    type J;
    type VTypes: VertexTuple;
}

impl<T, I, const V: usize, J: Copy + NewTupleJacobians, VTypes: VertexTuple, M: Copy> EdgeData
    for BaseEdge<T, I, V, J, VTypes, M>
{
    type T = T;
    type I = I;
    type J = J;
    type VTypes = VTypes;
}

impl<T, I, J, VTypes, const V: usize> ComputeJacobianTrait
    for BaseEdge<T, I, V, J, VTypes, AnalyticMarker>
where
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + NewTupleJacobians,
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

impl<T, I, J, VTypes, M, const V: usize> ComputeJacobianTrait for BaseEdge<T, I, V, J, VTypes, M>
where
    M: AutodiffMarker,
    T: Send + Sync + 'static,
    I: Send + Sync + 'static,
    J: Copy + Send + Sync + 'static + NewTupleJacobians,
    VTypes: VertexTuple,
    Self: EdgeTraitBase + TypedEdge<VTypes>,
{
    fn compute_jacobians(&mut self, v: &[&dyn VertexTrait]) {
        let refs = VTypes::downcast(v);
        let blocks = dual_jacobian::<Self, VTypes, V>(self, &refs);
        for (i, block) in blocks.iter().enumerate() {
            self.jacobians.set_jacobian_block(i, block);
        }
    }
}
