#![allow(dead_code)]
#![allow(non_snake_case)]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use super::super::utils::{c3to4, c4to3, smatrix_to_dmatrix, svec_to_dvec};
use crate::nalgebra_lie::lie::*;
use crate::sophus::sophus_base::LieCommon;
use crate::sophus_na::vertices::sophus_vertex::*;

pub struct BaseEdge<T, const RSIZE: usize, MarkerT> {
    data: T,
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

pub trait EdgeTraitBase: Any + Adder {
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
    fn get_jacobians(&self, v: &Vec<&Box<dyn VertexTrait>>) -> Vec<na::DMatrix<f64>>;
    fn get_residual(&self, v: &Vec<&Box<dyn VertexTrait>>) -> na::DVector<f64>;
    fn get_residual_i(&self, v: &Vec<&Box<dyn VertexTrait>>) -> na::DVector<f64> {
        self.get_info_sqrt().transpose() * self.get_residual(v)
    }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

pub struct EdgeSE3PointMarker;
pub type EdgeSE3Point = BaseEdge<na::SMatrix<f64, 3, 1>, 3, EdgeSE3PointMarker>;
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

        let j1 = se3_vertex.data.app_jacobian(c3to4(&self.data));
        let j2 = se3_vertex.data.get_rotation();

        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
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

        let pt_vertex_4 = c3to4(&pt_vertex.data);
        let x = se3_vertex.data.get_x();
        let r = c4to3(&(x * pt_vertex_4)) - self.data;

        svec_to_dvec(&r)
    }
}

pub struct EdgeSE3PointMarkerUnary;
pub type EdgeSE3PointUnary = BaseEdge<na::SMatrix<f64, 3, 1>, 3, EdgeSE3PointMarkerUnary>;
impl EdgeTrait for EdgeSE3PointUnary {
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

        let pt_local = self.data;

        let j1 = se3_vertex.data.app_jacobian(c3to4(&pt_local));
        let j2 = se3_vertex.data.get_rotation();
        vec![smatrix_to_dmatrix(&j1), smatrix_to_dmatrix(&j2)]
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

        let pt_vertex_4 = c3to4(&pt_vertex.data);
        let x = se3_vertex.data.get_x();
        let r = c4to3(&(x * pt_vertex_4)) - self.data;
        svec_to_dvec(&r)
    }
}

pub struct EdgePointMarker;
pub type EdgePoint = BaseEdge<na::SMatrix<f64, 3, 1>, 3, EdgePointMarker>;
impl EdgeTrait for EdgePoint {
    fn get_jacobians(&self, _v: &Vec<&Box<dyn VertexTrait>>) -> Vec<na::DMatrix<f64>> {
        let j1 = na::SMatrix::<f64, 3, 3>::identity();
        vec![smatrix_to_dmatrix(&j1)]
    }
    fn get_residual(&self, v: &Vec<&Box<dyn VertexTrait>>) -> na::DVector<f64> {
        let pt_vertex = v[0]
            .as_ref()
            .as_any()
            .downcast_ref::<Point3dVertex>()
            .expect("PointVertex failed to cast");

        let r = pt_vertex.data - self.data;
        svec_to_dvec(&r)
    }
}
