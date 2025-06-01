#![allow(dead_code)]
#![allow(non_snake_case)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::sophus::sophus_base::*;
use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::utils::skew;
use nalgebra::geometry::UnitQuaternion as qtn;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct Quaternion {
    pub data: qtn<f64>,
}
//
// struct QtnCompositionMarker {}
// impl<T> CompositionTrait<QtnCompositionMarker, T::Xtype> for T
// where
//     T: LieTypes,
//     T::Xtype: Clone,
// {
//     fn compose(a: &Self::Xtype, b: &Self::Xtype) -> Self::Xtype {
//         a.clone()
//     }
// }

//THIS could be just for T in Quaternion class, no need extern
//for a marker like this:
// impl CompositionTrait<Quaternion> for Quaternion {
//     fn compose(a: &Self::Xtype, b: &Self::Xtype) -> Self::Xtype {
//         //TODO!
//         a.clone()
//     }
// }
//
// impl CompositionTrait<Quaternion> for Quaternion {
//     fn compose(a: &Self::Xtype, b: &Self::Xtype) -> Self::Xtype {
//         //TODO!
//         a.clone()
//     }
// }

// impl LieTypes for Quaternion {
//     type Compositiontype = QtnCompositionMarker;
//     const TSIZE: usize = 3;
//     type Xtype = na::SMatrix<f64, 4, 1>;
//     type Thattype = na::SMatrix<f64, 3, 1>;
//     type Ttype = na::SMatrix<f64, 3, 1>;
//
//     type Pttype = na::SMatrix<f64, 3, 1>;
//     type Ptarrtype =
//         na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;
//
//     type Adjtype = na::SMatrix<f64, 3, 3>;
//     type Appjtype = na::SMatrix<f64, 3, 3>;
//
//     fn get(&self) -> Self::Ttype {
//         self.data
//             .into_inner()
//             .coords
//             .fixed_view::<3, 1>(0, 0)
//             .into()
//     }
//
//     fn hat(a: &Self::Ttype) -> Self::Thattype {
//         //TODO
//         Self::Thattype::new(0.0, -a[2], a[1])
//     }
//
//     fn vee(a: &Self::Thattype) -> Self::Ttype {
//         //TODO
//         Self::Ttype::new(0.0, -a[2], a[1])
//     }
//
//     fn set(&mut self, a: Self::Ttype) {
//         self.data = qtn::<f64>::new(a);
//     }
// }

//impl<T> LieCommon for T where T: LieTypes {}
// impl Quaternion {
//     pub fn get_rotation(&self) -> na::SMatrix<f64, 3, 3> {
//         self.get_x().fixed_view::<3, 3>(0, 0).into()
//     }
// }

// impl LieCommon for Quaternion {
//     fn adjoint_matrix(&self) -> Self::Adjtype {
//         //
//         // Implemented from eq 139 in "AmicroLieTheory"
//         //
//
//         self.get_rotation()
//     }
// }
