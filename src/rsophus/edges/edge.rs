#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unreachable_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::matrixsqroot;
// use crate::nalgebra_lie::lie::{matrixsqroot, matrixsqroot_pd};
use crate::rsophus::lie_types::lie::{
    ActJacobianPointW, JacobianW, LieTrait, ManifoldW, SqMatrixTrait, ToDMatrix, Wrapper,
};
use crate::rsophus::utils::{CastAsAny, smatrix_to_dmatrix};
use crate::rsophus::vertices::vertex::VertexTrait;

use crate::assert_is_symetric_d;

#[derive(Clone)]
pub struct BaseEdge<T: Copy, I: Copy, const V: usize, ImplMarkerT: Copy> {
    pub data: T,
    info_m: I,
    pub vertices: [usize; V],
    _pd1: PhantomData<ImplMarkerT>,
}

impl<T: Copy, I: Copy, const V: usize, ImplMarkerT: Copy> BaseEdge<T, I, V, ImplMarkerT> {
    pub const fn new(d: T, v: [usize; V], info: I) -> Self {
        Self {
            data: d,
            info_m: info,
            vertices: v,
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
    fn get_residual_size(&self) -> usize;
    fn get_info(&self) -> na::DMatrix<f64>;
    fn get_info_sqrt(&self) -> na::DMatrix<f64>;
}

// Blanket implementation for any LieType with underlying square SMatrix types
// No need to have special impls as these are meant to be struct
// properties.
impl<T, Marker: LieTrait, Info, const M: usize, const V: usize, ImplMarkerT> EdgeTraitBase
    for BaseEdge<Wrapper<T, Marker, M>, Info, V, ImplMarkerT>
where
    Marker: Copy + 'static,
    T: Copy + 'static,
    Info: ToDMatrix + SqMatrixTrait + Copy + 'static,
    ImplMarkerT: 'static + Copy,
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        unimplemented!();
        // Info::LieType::OSIZE
    }
    fn get_info(&self) -> na::DMatrix<f64> {
        self.info_m.to_dm()
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        self.info_m.sq_root().to_dm()
    }
}

// EdgeTrait will be implemented with different impl traits.
// Only get_jacobians and get_residuals are mandatory
pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        assert_is_symetric_d!(&self.get_info());
        self.get_info() * self.get_residual(v)
    }
}
