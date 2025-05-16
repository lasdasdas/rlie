#![allow(dead_code)]
#![allow(non_snake_case)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{CastAsAny, smatrix_to_dmatrix};
use crate::nalgebra_lie::lie::matrixsqroot;
use crate::sophus_na::vertices::sophus_vertex::*;

pub struct BaseEdge<T, const RSIZE: usize, MarkerT> {
    pub data: T,
    info_m: na::SMatrix<f64, RSIZE, RSIZE>,
    vertices: Vec<usize>,
    _pd: PhantomData<MarkerT>,
}

impl<T: 'static, const RSIZE: usize, MarkerT: 'static> BaseEdge<T, RSIZE, MarkerT> {
    pub fn new(d: T, v: Vec<usize>, info: na::SMatrix<f64, RSIZE, RSIZE>) -> Self {
        Self {
            data: d,
            //TODO add
            info_m: info,
            vertices: v,
            _pd: PhantomData,
        }
    }
}

pub trait EdgeTraitBase: Any + CastAsAny {
    fn get_vertices(&self) -> Vec<usize>;
    fn get_residual_size(&self) -> usize;
    fn get_info(&self) -> na::DMatrix<f64>;
    fn get_info_sqrt(&self) -> na::DMatrix<f64>;
}

impl<T: 'static, const RSIZE: usize, MarkerT: 'static> EdgeTraitBase
    for BaseEdge<T, RSIZE, MarkerT>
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

pub trait EdgeTrait: EdgeTraitBase {
    fn get_jacobians(&self, v: &[&dyn VertexTrait]) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.get_info_sqrt().transpose() * self.get_residual(v)
    }
}
