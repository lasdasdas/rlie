#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unreachable_code)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{CastAsAny, smatrix_to_dmatrix};
use crate::nalgebra_lie::lie::{matrixsqroot, matrixsqroot_pd};
use crate::sophus_na::lie_types::core::{LieTrait, ManifoldW};
use crate::sophus_na::vertices::sophus_vertex::VertexTrait;

use crate::sophus_na::utils::is_symetric_d;

// Rsize -> Size of residual
// N -> Size of underlying mapping
// V -> Number of out vertices
#[derive(PartialEq, Copy, Clone)]
pub struct BaseEdge<T: Copy, const RSIZE: usize, const N: usize, const V: usize, MarkerT> {
    pub data: T,
    info_m: na::SMatrix<f64, RSIZE, RSIZE>,
    vertices: [usize; V],
    _pd1: PhantomData<MarkerT>,
}

impl<T: 'static + Copy, const RSIZE: usize, const N: usize, const V: usize, MarkerT: 'static>
    BaseEdge<T, RSIZE, N, V, MarkerT>
{
    pub const fn new(d: T, v: [usize; V], info: na::SMatrix<f64, RSIZE, RSIZE>) -> Self {
        Self {
            data: d,
            info_m: info,
            vertices: v,
            _pd1: PhantomData,
        }
    }
    pub fn new_easy(d: T) -> Self {
        Self {
            data: d,
            info_m: na::SMatrix::<f64, RSIZE, RSIZE>::identity(),
            vertices: [0; V],
            _pd1: PhantomData,
        }
    }
}

pub trait BoxCopyEdge {
    fn clone_as_box_edge(&self) -> Box<dyn EdgeTrait>;
}

// TODO, no need to duplify. Bad bad bad
impl<T> BoxCopyEdge for T
where
    T: Clone + EdgeTrait + 'static,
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

impl<T: 'static + Copy, const RSIZE: usize, const N: usize, const V: usize, MarkerT: 'static>
    EdgeTraitBase for BaseEdge<T, RSIZE, N, V, MarkerT>
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        RSIZE
    }
    fn get_info(&self) -> na::DMatrix<f64> {
        // smatrix_to_dmatrix(&matrixsqroot_pd(self.info_m))
        smatrix_to_dmatrix(&self.info_m)
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        smatrix_to_dmatrix(&matrixsqroot(self.info_m))
    }
}

pub trait EdgeTrait: EdgeTraitBase + BoxCopyEdge {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        //TODO: change disable this macro on release mode, or add as feautre
        assert!(is_symetric_d(&self.get_info()));
        self.get_info() * self.get_residual(v)
    }
    // Equation 23 in g2o paper
    fn get_hessian_i(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        unimplemented!("I am not sure about this:");
        // let js = self.get_jacobians(_v);
        // let i = self.get_info();
        // js.iter().map(|x| x.transpose() * &i * x).collect()
    }

    // Equation 23 in g2o paper
    fn get_hessian_r(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DVector<f64>> {
        unimplemented!("I am not sure about this:");
        // TODO will change because of maybe whitening error strategy
        // Equation 23 in g2o paper
        // let js = self.get_jacobians(v);
        // let i = self.get_info_sqrt();
        // let r = self.get_residual(v);

        // js.iter().map(|x| x.transpose() * &i * &r).collect()
    }
}
