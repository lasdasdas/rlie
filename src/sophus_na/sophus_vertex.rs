#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

use std::any::Any;
use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::sophus_na::se3::SE3;

pub struct BaseVertex<T, const OSIZE: usize, MarkerT> {
    pub data: T,
    pub optimizable: bool,
    _pd: PhantomData<MarkerT>,
}

impl<T: 'static, const OSIZE: usize, MarkerT: 'static> BaseVertex<T, OSIZE, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            _pd: PhantomData,
        }
    }
}

pub trait Adder {
    fn as_any(&self) -> &dyn Any;
}
impl<T: 'static> Adder for T {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub trait VertexTrait: Any + Adder {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
}

impl<T: 'static, const OSIZE: usize, MarkerT: 'static> VertexTrait
    for BaseVertex<T, OSIZE, MarkerT>
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

pub struct Point3dVertexMarker;

pub type Point3dVertex = BaseVertex<na::SMatrix<f64, 3, 1>, 3, Point3dVertexMarker>;
pub type SE3Vertex = BaseVertex<SE3, 6, SE3>;
