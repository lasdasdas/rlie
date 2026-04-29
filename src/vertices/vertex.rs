use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::lie_types::lie::{
    FromDMatrix, LieTrait, ManifoldW, PointW, SqMatrixTrait, TangentW, ToDMatrix,
};
use crate::lie_types::se2::SE2;
use crate::lie_types::se3::SE3;
use crate::lie_types::so3::SO3;
use crate::na::types::OVectorf;

use crate::utils::CastAsAny;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraIntrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub baseline: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexCam<T, MarkerT: Clone> {
    pub id: usize,
    pub data: T,
    pub intrinsics: CameraIntrinsics,
    pub optimizable: bool,
    pub _pd: PhantomData<MarkerT>,
}

#[derive(Default, PartialEq, Clone)]
pub struct BaseVertex<T, MarkerT: Clone> {
    pub data: T,
    pub optimizable: bool,
    _pd: PhantomData<MarkerT>,
}

impl<T: Clone, MarkerT: Clone> BaseVertex<T, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            _pd: PhantomData,
        }
    }
}

pub trait VertexTrait: CastAsAny + BoxCopyVertex + Send + Sync {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool;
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
impl<const OSIZE: usize, MarkerT: 'static + Clone> VertexTrait
    for BaseVertex<OVectorf<f64, OSIZE>, MarkerT>
where
    MarkerT: 'static + Clone + Send + Sync,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn delta_update(&mut self, d: &na::DVector<f64>) {
        self.data += d;
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v.as_any().downcast_ref::<Self>().unwrap();
        (self.data - v2.data).to_dm().norm()
    }
}

// Blanket PointW implementation
impl<LieType, MarkerT: 'static + Clone> VertexTrait for BaseVertex<PointW<LieType>, MarkerT>
where
    MarkerT: 'static + Clone + Send + Sync,
    LieType: LieTrait + Send + Sync,
    PointW<LieType>: FromDMatrix,
{
    fn get_optim_size(&self) -> usize {
        LieType::PTOSIZE
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        self.data = self.data + PointW::<LieType>::from_dv(delta.clone());
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v.as_any().downcast_ref::<Self>().unwrap();
        (self.data - v2.data).to_dm().norm()
    }
}

// Blanket ManifoldW implementation
impl<LieType, MarkerT> VertexTrait for BaseVertex<ManifoldW<LieType>, MarkerT>
where
    LieType: LieTrait,
    ManifoldW<LieType>: FromDMatrix,
    TangentW<LieType>: FromDMatrix,
    MarkerT: 'static + Clone + Send + Sync,
{
    fn get_optim_size(&self) -> usize {
        LieType::OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let t = TangentW::<LieType>::from_dv(delta.clone());
        self.data.delta_update(t);
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v.as_any().downcast_ref::<Self>().unwrap();
        (self.data * v2.data.inverse()).log().to_dm().norm()
    }
}

// Blanket VertexCam ManifoldW implementation
impl<LieType, MarkerT> VertexTrait for VertexCam<ManifoldW<LieType>, MarkerT>
where
    LieType: LieTrait,
    ManifoldW<LieType>: FromDMatrix,
    TangentW<LieType>: FromDMatrix,
    MarkerT: 'static + Clone + Send + Sync,
{
    fn get_optim_size(&self) -> usize {
        6
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let t = TangentW::<LieType>::from_dv(delta.clone());
        self.data.delta_update(t);
    }
    fn is_same_type(&self, other: &dyn VertexTrait) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }
    fn cmp(&self, v: &dyn VertexTrait) -> f64 {
        let v2 = v.as_any().downcast_ref::<Self>().unwrap();
        (self.data * v2.data.inverse()).to_dm().norm()
    }
}

// //
// // ------------------ CUSTOM IMPLEMENTATIONS ------------------
// //

pub type LieVertex<LieType> = BaseVertex<ManifoldW<LieType>, LieType>;
pub type PointLieVertex<LieType> = BaseVertex<PointW<LieType>, LieType>;

pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;

pub type CamVertex = VertexCam<ManifoldW<SE3>, CameraIntrinsics>;
