use std::marker::PhantomData;

use nalgebra as na;

use crate::lie_types::lie::{LieTrait, ManifoldW, PointW, TangentW};
use crate::lie_types::matrix::{FromDMatrix, MatrixTrait, SqMatrixTrait};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::lie_types::so3::SO3;
use crate::na::types::OVectorf;

use crate::utils::CastAsAny;

/// Typed vertex handle returned by [`Graph`](crate::solvers::graph::Graph).
///
/// Wraps a raw vertex id (`usize`) but carries the vertex type at compile time.
/// Use [`Self::as_usize`] or `Into<usize>` when a raw id is needed.
#[repr(transparent)]
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VertexId<V> {
    raw: usize,
    _pd: PhantomData<fn() -> V>,
}

impl<V> Copy for VertexId<V> {}
impl<V> Clone for VertexId<V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> VertexId<V> {
    #[must_use]
    pub const fn new(raw: usize) -> Self {
        Self {
            raw,
            _pd: PhantomData,
        }
    }

    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.raw
    }
}

impl<V> From<VertexId<V>> for usize {
    fn from(value: VertexId<V>) -> Self {
        value.raw
    }
}

impl<V> From<usize> for VertexId<V> {
    fn from(raw: usize) -> Self {
        Self::new(raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoneT;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub baseline: f64,
}

impl CameraIntrinsics {
    /// Validates camera intrinsics for projection.
    ///
    /// # Errors
    ///
    /// Returns an error message when any field is non-finite or when `fx`/`fy`
    /// are zero.
    pub fn validate(&self) -> Result<(), String> {
        if !self.fx.is_finite()
            || !self.fy.is_finite()
            || !self.cx.is_finite()
            || !self.cy.is_finite()
            || !self.baseline.is_finite()
        {
            return Err("camera intrinsics must be finite".to_string());
        }
        if self.fx == 0.0 || self.fy == 0.0 {
            return Err("camera intrinsics fx/fy must be non-zero".to_string());
        }
        Ok(())
    }
}

#[derive(Default, PartialEq, Clone)]
pub struct BaseVertex<T, Q, StorageT, MarkerT: Clone> {
    pub data: T,
    pub optimizable: bool,
    pub delta_cache: Option<Q>,
    pub storage: StorageT,
    pub _pd: PhantomData<MarkerT>,
}

impl<T: Clone, Q, StorageT: Default, MarkerT: Clone> BaseVertex<T, Q, StorageT, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            delta_cache: None,
            storage: StorageT::default(),
            _pd: PhantomData,
        }
    }
    pub fn new_with_storage(d: T, o: bool, st: StorageT) -> Self {
        Self {
            data: d,
            optimizable: o,
            delta_cache: None,
            storage: st,
            _pd: PhantomData,
        }
    }
}

impl<T, Q, StorageT, MarkerT> VertexMeta for BaseVertex<T, Q, StorageT, MarkerT>
where
    T: 'static,
    Q: 'static,
    StorageT: 'static,
    MarkerT: Clone + 'static,
{
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
}

pub trait VertexMeta: CastAsAny {
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool;
}

pub trait VertexTrait: VertexMeta + BoxCopyVertex + Send + Sync {
    fn get_optim_size(&self) -> usize;
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn delta_update_c(&mut self);
    fn delta_cache_c(&mut self, d: &na::DVector<f64>);
    fn cmp(&self, v: &dyn VertexTrait) -> f64;
}

pub trait BoxCopyVertex {
    fn clone_as_box(&self) -> Box<dyn VertexTrait>;
}

impl Clone for Box<dyn VertexTrait> {
    fn clone(&self) -> Self {
        (*self).clone_as_box()
    }
}

impl<T> BoxCopyVertex for T
where
    T: Clone + VertexTrait + 'static,
{
    fn clone_as_box(&self) -> Box<dyn VertexTrait> {
        Box::new(self.clone())
    }
}

// Blanket euclidean implementation
impl<const OSIZE: usize, MarkerT, StorageT> VertexTrait
    for BaseVertex<OVectorf<f64, OSIZE>, OVectorf<f64, OSIZE>, StorageT, MarkerT>
where
    MarkerT: 'static + Clone + Send + Sync,
    StorageT: 'static + Clone + Send + Sync + Default,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn delta_update(&mut self, d: &na::DVector<f64>) {
        self.data += d;
    }
    fn delta_update_c(&mut self) {
        let d = self
            .delta_cache
            .unwrap_or_else(|| panic!("delta_cache missing: call delta_update_c before update"));
        self.data += d;
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(OVectorf::<f64, OSIZE>::from_iterator(d.iter().copied()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in cmp"));
        (self.data - v2.data).norm_f64()
    }
}

// Blanket PointW implementation
impl<LieType, MarkerT, StorageT> VertexTrait
    for BaseVertex<PointW<LieType>, PointW<LieType>, StorageT, MarkerT>
where
    MarkerT: 'static + Clone + Send + Sync,
    LieType: LieTrait + Send + Sync,
    PointW<LieType>: FromDMatrix + crate::lie_types::lie::VertexDataFamily,
    StorageT: 'static + Clone + Send + Sync + Default,
{
    fn get_optim_size(&self) -> usize {
        <PointW<LieType> as crate::lie_types::lie::VertexDataFamily>::OPTIM_SIZE
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        self.data = self.data + PointW::<LieType>::from_dv(delta.clone());
    }
    fn delta_update_c(&mut self) {
        self.data = self.data
            + self.delta_cache.unwrap_or_else(|| {
                panic!("delta_cache missing: call delta_update_c before update")
            });
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(PointW::<LieType>::from_dv(d.clone()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in delta_cache_c"));
        (self.data - v2.data).norm_f64()
    }
}

// Blanket ManifoldW implementation
impl<LieType, StorageT, MarkerT> VertexTrait
    for BaseVertex<ManifoldW<LieType>, TangentW<LieType>, StorageT, MarkerT>
where
    LieType: LieTrait,
    ManifoldW<LieType>: FromDMatrix + crate::lie_types::lie::VertexDataFamily,
    TangentW<LieType>: FromDMatrix,
    MarkerT: 'static + Clone + Send + Sync,
    StorageT: 'static + Clone + Send + Sync + Default,
{
    fn get_optim_size(&self) -> usize {
        <ManifoldW<LieType> as crate::lie_types::lie::VertexDataFamily>::OPTIM_SIZE
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let t = TangentW::<LieType>::from_dv(delta.clone());
        self.data.delta_update(t);
    }
    fn delta_update_c(&mut self) {
        let t = self
            .delta_cache
            .unwrap_or_else(|| panic!("delta_cache missing: call delta_update_c before update"));
        self.data.delta_update(t);
    }
    fn delta_cache_c(&mut self, d: &na::DVector<f64>) {
        self.delta_cache = Some(TangentW::<LieType>::from_dv(d.clone()));
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v
            .as_any()
            .downcast_ref::<Self>()
            .unwrap_or_else(|| panic!("vertex type mismatch in delta_update_c"));
        (self.data * v2.data.inverse()).log().norm_f64()
    }
}

// //
// // ------------------ CUSTOM IMPLEMENTATIONS ------------------
// //

pub type LieVertex<LieType> =
    BaseVertex<ManifoldW<LieType>, TangentW<LieType>, PhantomData<NoneT>, LieType>;
pub type PointLieVertex<LieType> =
    BaseVertex<PointW<LieType>, PointW<LieType>, PhantomData<NoneT>, LieType>;

pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;

pub type CamVertex = BaseVertex<ManifoldW<SE3>, TangentW<SE3>, CameraIntrinsics, SE3>;
// pub type CamVertex = VertexCam<ManifoldW<SE3>, CameraIntrinsics>;
