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

use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::se3::SE3;

use super::utils::{skew, svec_to_dvec};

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
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn set(&mut self, d: &na::DVector<f64>);
    fn get(&self) -> na::DVector<f64>;
}

impl<const OSIZE: usize, MarkerT: 'static> VertexTrait
    for BaseVertex<na::SVector<f64, OSIZE>, OSIZE, MarkerT>
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn delta_update(&mut self, d: &na::DVector<f64>) {
        //self.data.copy_from(d);
        self.data += d;
    }
    fn set(&mut self, d: &na::DVector<f64>) {
        self.data.copy_from(d);
    }
    fn get(&self) -> na::DVector<f64> {
        svec_to_dvec(&self.data)
    }
}

// Implemntation where storage type is of LieTypes generic
// SVector of any size where the vector respresents the DOF
impl<T: 'static, const OSIZE: usize, MarkerT: 'static, const M: usize> VertexTrait
    for BaseVertex<T, OSIZE, MarkerT>
where
    T: LieTypes<Ttype = na::SMatrix<f64, OSIZE, 1>, Xtype = na::SMatrix<f64, M, M>> + LieCommon,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn set(&mut self, d: &na::DVector<f64>) {
        // Copy into a static matrix of know size
        let a = na::SMatrix::<f64, OSIZE, 1>::from_iterator_generic(
            na::Const::<OSIZE>,
            na::Const::<1>,
            d.iter().copied(),
        );
        self.data.set(a);
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let deltastatic = delta.fixed_view::<OSIZE, 1>(0, 0);
        self.data.delta_update(&deltastatic.into());
    }
    fn get(&self) -> na::DVector<f64> {
        svec_to_dvec(&self.data.get())
    }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

pub struct Point3dVertexMarker;

pub type Point3dVertex = BaseVertex<na::SMatrix<f64, 3, 1>, 3, Point3dVertexMarker>;
pub type SE3Vertex = BaseVertex<SE3, 6, SE3>;
