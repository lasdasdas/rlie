#![allow(dead_code)]
#![allow(non_snake_case)]

use std::marker::PhantomData;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::lie_types::lie::*;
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
}

// Blanket euclidean implementation
impl<T, MarkerT: 'static + Clone, const N: usize> VertexTrait for BaseVertex<PointW<T>, MarkerT>
where
    T: LieTrait<PointT = na::SMatrix<f64, N, 1>> + 'static,
{
    fn get_optim_size(&self) -> usize {
        // x y theta
        T::OSIZE
    }
    fn optimizable(&mut self, optimizable: bool) {
        self.optimizable = optimizable;
    }
    fn is_optimizable(&self) -> bool {
        self.optimizable
    }
    fn delta_update(&mut self, delta: &na::DVector<f64>) {
        let mut z = T::PointT::zeros();
        z.view_mut((0, 0), delta.shape()).copy_from(delta);
        let zt: PointW<T> = z.into();
        self.data = self.data + zt;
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
}

// //
// // ------------------ CUSTOM IMPLEMENTATIONS ------------------
// //
//

pub type LieVertex<LieType> = BaseVertex<ManifoldW<LieType>, LieType>;
pub type PointLieVertex<LieType> = BaseVertex<PointW<LieType>, LieType>;

pub type SE2Vertex = LieVertex<SE2>;
pub type SE3Vertex = LieVertex<SE3>;
pub type SO3Vertex = LieVertex<SO3>;

pub type SE2PtVertex = PointLieVertex<SE2>;
pub type SE3PtVertex = PointLieVertex<SE3>;
pub type SO3PtVertex = PointLieVertex<SO3>;
