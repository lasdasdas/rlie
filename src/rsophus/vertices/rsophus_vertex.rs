#![allow(dead_code)]
#![allow(non_snake_case)]

use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::lie_types::rsophus_lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::lie_types::so3::SO3;

use super::super::utils::CastAsAny;

#[derive(Default, PartialEq, Clone, Copy)]
pub struct BaseVertex<T, MarkerT: Clone> {
    pub data: T,
    pub optimizable: bool,
    _pd: PhantomData<MarkerT>,
}

impl<T: Clone, MarkerT: Clone> BaseVertex<T, MarkerT> {
    pub fn new(d: T, o: bool) -> Self {
        Self {
            data: d,
            optimizable: o,
            _pd: PhantomData,
        }
    }
}

pub trait VertexTrait: CastAsAny + BoxCopyVertex {
    fn get_optim_size(&self) -> usize;
    fn is_optimizable(&self) -> bool;
    fn optimizable(&mut self, optimizable: bool);
    fn delta_update(&mut self, d: &na::DVector<f64>);
    fn print(&self);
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
    for BaseVertex<na::SVector<f64, OSIZE>, MarkerT>
{
    fn get_optim_size(&self) -> usize {
        // x y theta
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
    fn print(&self) {
        println!("{}", self.data);
    }
}

// Implemntation where storage type is of LieTypes generic
// SVector of any size where the vector respresents the DOF
impl<LieType, const OSIZE: usize, MarkerT, const M: usize> VertexTrait
    for BaseVertex<ManifoldW<LieType>, MarkerT>
where
    LieType: LieTrait<
            TangentT = na::SMatrix<f64, OSIZE, 1>,
            ManifoldT = na::SMatrix<f64, M, M>,
            AlgebraT = na::SMatrix<f64, M, M>,
            JacobianT = na::SMatrix<f64, OSIZE, OSIZE>,
        > + Clone
        + 'static,
    MarkerT: 'static + Clone,
{
    fn get_optim_size(&self) -> usize {
        OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let deltastatic = delta.fixed_view::<OSIZE, 1>(0, 0).into_owned();
        self.data.delta_update(deltastatic.into());
    }
    fn print(&self) {
        unimplemented!();
        // self.data.print();
    }
}

impl<MarkerT> VertexTrait for BaseVertex<ManifoldW<SE2>, MarkerT>
where
    MarkerT: 'static + Clone,
{
    fn get_optim_size(&self) -> usize {
        SE2::OSIZE
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let deltastatic = delta.fixed_view::<3, 1>(0, 0).into_owned();
        self.data.delta_update(deltastatic.into());
    }
    fn print(&self) {
        unimplemented!();
        // self.data.print();
    }
}

//
// ------------------ CUSTOM IMPLEMENTATIONS ------------------
//

// #[derive(Default, PartialEq, Clone)]
// pub struct PointXYZVertexMarker;
// pub type PointXYZVertex = BaseVertex<na::SMatrix<f64, 3, 1>, PointXYZVertexMarker>;
//
// #[derive(Default, PartialEq, Clone)]
// pub struct Point2dVertexMarker;
// pub type PointXYVertex = BaseVertex<na::SMatrix<f64, 2, 1>, Point2dVertexMarker>;

pub type SE3Vertex = BaseVertex<ManifoldW<SE3>, SE3>;
pub type SE2Vertex = BaseVertex<ManifoldW<SE2>, SE2>;
pub type SO3Vertex = BaseVertex<ManifoldW<SO3>, SO3>;
// pub type SE2Vertex = BaseVertex<ManifoldW<SE2>, 3, 3, SE2>;
// pub type QuaternionVertex = BaseVertex<Quaternion, 6, 4, Quaternion>;
