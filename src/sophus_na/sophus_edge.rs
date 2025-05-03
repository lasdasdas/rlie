#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

extern crate nalgebra;
// use faer::sparse::*;
// // use faer::{Mat, Scale, mat};
use nalgebra as na;
// use std::collections::BTreeMap;
// use std::ops::Deref;
//
// use crate::sophus_na::se3::SE3;
// use std::any::Any;
// use std::marker::PhantomData;

// use super::utils::{c3to4, smatrix_to_dmatrix};

struct BaseEdge2<T, const N: usize, const RSIZE: usize, MarkerT> {
    data: T,
    vertices: [usize; N],
    _pd: std::marker::PhantomData<MarkerT>,
}

struct BaseVertex2<T, const OSIZE: usize, MarkerT> {
    data: T,
    optimizable: bool,
    _pd: std::marker::PhantomData<MarkerT>,
}

pub trait EdgeTraitAuto<T, const N: usize, const RSIZE: usize> {
    fn get_vertices(&self) -> [usize; N];
    fn get_residual_size(&self) -> usize;
}

impl<T, const N: usize, const RSIZE: usize, MarkerT> EdgeTraitAuto<T, N, RSIZE>
    for BaseEdge2<T, N, RSIZE, MarkerT>
{
    fn get_vertices(&self) -> [usize; N] {
        self.vertices
    }
    fn get_residual_size(&self) -> usize {
        RSIZE
    }
}

pub trait EdgeTrait<T, const N: usize, const RSIZE: usize>: EdgeTraitAuto<T, N, RSIZE> {
    fn get_jacobians(&self) -> [na::DMatrix<f64>; N];
    fn get_residuals(&self) -> [na::DVector<f64>; N];
}

struct EdgeSE3VertexMarker;

type EdgeSE3Vertex = BaseEdge2<na::SMatrix<f64, 3, 1>, 2, 3, EdgeSE3VertexMarker>;

impl EdgeTrait<na::SMatrix<f64, 3, 1>, 2, 3> for EdgeSE3Vertex {
    fn get_jacobians(&self) -> [na::DMatrix<f64>; 2] {
        unimplemented!();
    }
    fn get_residuals(&self) -> [na::DVector<f64>; 2] {
        unimplemented!();
    }
}
