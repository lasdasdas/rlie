#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unreachable_code)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{CastAsAny, smatrix_to_dmatrix};
use crate::nalgebra_lie::lie::matrixsqroot;
use crate::sophus_na::utils::svec_to_dvec;
use crate::sophus_na::vertices::sophus_vertex::*;

// Rsize -> Size of residual
// N -> Size of underlying mapping
// V -> Number of out vertices
#[derive(PartialEq, Clone)]
pub struct BaseEdge<T: Clone, const RSIZE: usize, const N: usize, const V: usize, MarkerT> {
    pub data: T,
    info_m: na::SMatrix<f64, RSIZE, RSIZE>,
    vertices: Vec<usize>,
    _pd: PhantomData<MarkerT>,
}

impl<T: 'static + Clone, const RSIZE: usize, const N: usize, const V: usize, MarkerT: 'static>
    BaseEdge<T, RSIZE, N, V, MarkerT>
{
    pub fn new(d: T, v: Vec<usize>, info: na::SMatrix<f64, RSIZE, RSIZE>) -> Self {
        Self {
            data: d,
            info_m: info,
            vertices: v,
            _pd: PhantomData,
        }
    }
}

pub trait BoxCopyE {
    fn clone_as_box_e(&self) -> Box<dyn EdgeTrait>;
}

// TODO, no need to duplify. Bad bad bad
impl<T> BoxCopyE for T
where
    T: Clone + EdgeTrait + 'static,
{
    fn clone_as_box_e(&self) -> Box<dyn EdgeTrait> {
        Box::new(self.clone())
    }
}

impl Clone for Box<dyn EdgeTrait> {
    fn clone(&self) -> Self {
        (*self).clone_as_box_e()
    }
}

pub trait EdgeTraitBase: Any + CastAsAny {
    fn get_vertices(&self) -> Vec<usize>;
    fn get_residual_size(&self) -> usize;
    fn get_info(&self) -> na::DMatrix<f64>;
    fn get_info_sqrt(&self) -> na::DMatrix<f64>;
}

impl<T: 'static + Clone, const RSIZE: usize, const N: usize, const V: usize, MarkerT: 'static>
    EdgeTraitBase for BaseEdge<T, RSIZE, N, V, MarkerT>
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        RSIZE
    }
    fn get_info(&self) -> na::DMatrix<f64> {
        smatrix_to_dmatrix(&self.info_m)
    }
    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        smatrix_to_dmatrix(&matrixsqroot(self.info_m))
    }
}

pub trait EdgeTrait: EdgeTraitBase + BoxCopyE {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        // This works
        self.get_info().transpose() * self.get_residual(v)

        // let m = self.get_residual(v).transpose() * self.get_info_sqrt();
        // m.transpose()
    }
    // Equation 23 in g2o paper
    fn get_hessian_i(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>> {
        unimplemented!("I am not sure about this:");
        // let js = self.get_jacobians(v);
        // let i = self.get_info_sqrt();
        // js.iter().map(|x| x.transpose() * &i * x).collect()
    }

    // Equation 23 in g2o paper
    fn get_hessian_r(&self, _v: &[&dyn VertexTrait]) -> Vec<na::DVector<f64>> {
        unimplemented!("I am not sure about this:");
        // Equation 23 in g2o paper
        // let js = self.get_jacobians(v);
        // let i = self.get_info_sqrt();
        // let r = self.get_residual(v);

        // js.iter().map(|x| x.transpose() * &i * &r).collect()
    }
}
