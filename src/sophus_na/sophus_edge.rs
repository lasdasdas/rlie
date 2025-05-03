#![allow(dead_code)]
#![allow(non_snake_case)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use super::utils::{c3to4, smatrix_to_dmatrix, svec_to_dvec};
use crate::sophus_na::sophus_vertex::*;

pub struct BaseEdge<T, const N: usize, const RSIZE: usize, MarkerT> {
    data: T,
    vertices: Vec<usize>,
    _pd: PhantomData<MarkerT>,
}

impl<T: 'static, const N: usize, const RSIZE: usize, MarkerT: 'static>
    BaseEdge<T, N, RSIZE, MarkerT>
{
    pub fn new(d: T, v: Vec<usize>) -> Self {
        Self {
            data: d,
            vertices: v,
            _pd: PhantomData,
        }
    }
}

pub trait EdgeTraitBase: Any + Adder {
    fn get_vertices(&self) -> Vec<usize>;
    fn get_residual_size(&self) -> usize;
}

impl<T: 'static, const N: usize, const RSIZE: usize, MarkerT: 'static> EdgeTraitBase
    for BaseEdge<T, N, RSIZE, MarkerT>
{
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.to_vec()
    }
    fn get_residual_size(&self) -> usize {
        RSIZE
    }
}

pub trait EdgeTrait: EdgeTraitBase {
    fn get_jacobians(&self, v: &Vec<&Box<dyn VertexTrait>>) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &Vec<&Box<dyn VertexTrait>>) -> na::DVector<f64>;
    // fn get_residual_size(&self) -> usize {
    //     <Self as EdgeTraitBase>::get_residual_size(&self)
    // }

    // fn get_vertices(&self) -> Vec<usize> {
    //     <Self as EdgeTraitBase>::get_vertices(&self)
    // }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

pub struct EdgeSE3PointMarker;
pub type EdgeSE3Point = BaseEdge<na::SMatrix<f64, 3, 1>, 2, 3, EdgeSE3PointMarker>;
impl EdgeTrait for EdgeSE3Point {
    fn get_jacobians(&self, v: &Vec<&Box<dyn VertexTrait>>) -> Vec<na::DMatrix<f64>> {
        let se3_vertex = v[0]
            .as_ref()
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");
        let pt_vertex = v[1]
            .as_ref()
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("PointVertex failed to cast");

        let r1 = pt_vertex.data - se3_vertex.data.get_rotation() * self.data
            + se3_vertex.data.get_translation();

        let r2 = se3_vertex.data.get_translation();

        vec![smatrix_to_dmatrix(&r1), smatrix_to_dmatrix(&r2)]
    }
    fn get_residual(&self, v: &Vec<&Box<dyn VertexTrait>>) -> na::DVector<f64> {
        let se3_vertex = v[0]
            .as_ref()
            .as_any()
            .downcast_ref::<SE3Vertex>()
            .expect("SE3 vertex failed to cast");
        let pt_vertex = v[1]
            .as_ref()
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("PointVertex failed to cast");

        let r = pt_vertex.data - se3_vertex.data.get_rotation() * self.data
            + se3_vertex.data.get_translation();
        svec_to_dvec(&r)
    }
}
