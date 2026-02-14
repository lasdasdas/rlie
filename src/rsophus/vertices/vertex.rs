#![allow(dead_code)]
#![allow(non_snake_case)]

use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::lie_types::lie::{
    FromDMatrix, LieTrait, ManifoldW, PointW, TangentW, ToDMatrix,
};
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::lie_types::so3::SO3;
use crate::rsophus::na::types::OVectorf;

use super::super::utils::CastAsAny;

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

pub struct VV<A, B> {
    pub data0: A,
    pub data1: B,
}

type Onleone = VV<usize, PhantomData<usize>>;
type Both = VV<usize, usize>;

#[derive(Default, PartialEq, Clone)]
pub struct BaseVertex<T, MarkerT: Clone> {
    pub data: T,
    pub local_delta: na::DVector<f64>,
    pub optimizable: bool,
    _pd: PhantomData<MarkerT>,
}

impl<T: Clone, MarkerT: Clone> BaseVertex<T, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            local_delta: na::DVector::<f64>::zeros(0),
            _pd: PhantomData,
        }
    }
}

pub trait VertexTrait: CastAsAny + BoxCopyVertex + Send + Sync {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn get_local_delta(&self) -> na::DVector<f64>;
    fn set_local_delta(&mut self, v: na::DVector<f64>);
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
    fn get_local_delta(&self) -> na::DVector<f64> {
        self.local_delta.clone()
    }
    fn set_local_delta(&mut self, v: na::DVector<f64>) {
        self.local_delta = v;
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
        //TODO: addassing
        self.data = self.data + PointW::<LieType>::from_dv(delta.clone());
    }
    fn get_local_delta(&self) -> na::DVector<f64> {
        self.local_delta.clone()
    }
    fn set_local_delta(&mut self, v: na::DVector<f64>) {
        self.local_delta = v;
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
    fn get_local_delta(&self) -> na::DVector<f64> {
        self.local_delta.clone()
    }
    fn set_local_delta(&mut self, v: na::DVector<f64>) {
        self.local_delta = v;
    }
}

// Blanket ManifoldW implementation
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
    fn get_local_delta(&self) -> na::DVector<f64> {
        unimplemented!();
        // self.data.Log().to_dv()
    }
    fn set_local_delta(&mut self, v: na::DVector<f64>) {
        unimplemented!();
    }
}

// //
// // ------------------ CUSTOM IMPLEMENTATIONS ------------------
// //
//

pub type LieVertex<LieType> = BaseVertex<ManifoldW<LieType>, LieType>;
pub type PointLieVertex<LieType> = BaseVertex<PointW<LieType>, LieType>;

pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;

pub type CamVertex = VertexCam<ManifoldW<SE3>, CameraIntrinsics>;
