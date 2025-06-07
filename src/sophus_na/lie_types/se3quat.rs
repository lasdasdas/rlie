#![allow(dead_code)]
#![allow(non_snake_case)]
// #![warn(
//     clippy::all,
//     clippy::pedantic,
//     clippy::nursery,
//     clippy::cargo,
// )]

use rand::Rng;
use rand::prelude::*;

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::*;
use crate::sophus::sophus_base::*;
use crate::sophus_na::lie_types::core::*;
use crate::sophus_na::lie_types::quat::Quaternion;
use crate::sophus_na::utils::{c4to3, skew};
use nalgebra::geometry::UnitQuaternion as qtn;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE3quat {
    pub point: na::SMatrix<f64, 3, 1>,
    pub qtn: qtn<f64>,
}

impl LieTypes for SE3quat {
    type Ptcompositiontype = PtCompostitionSOM;
    type Compositiontype = MultCompositionM;
    type SqMatrixtype = NumericSqNa;

    type Xtype = SSMatrix<f64, 4>;
    type Thattype = SSMatrix<f64, 4>;
    type Ttype = na::SMatrix<f64, 6, 1>;
    type Pttype = na::SMatrix<f64, 4, 1>;
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<4>, na::VecStorage<f64, na::Dyn, na::Const<4>>>;
    type Adjtype = na::SMatrix<f64, 6, 6>;
    type Appjtype = na::SMatrix<f64, 3, 6>;

    fn get(&self) -> Self::Ttype {
        // TODO There is def way to grab this:
        let q = self.qtn.into_inner().coords;
        let w = <Quaternion as LieCommon>::Log(&<Quaternion as LieTypes>::Xtype::new(
            q[1], q[2], q[3], q[0],
        ));
        Self::Ttype::from_iterator(
            [
                self.point[0],
                self.point[1],
                self.point[2],
                w[0],
                w[1],
                w[2],
            ]
            .iter()
            .cloned(),
        )
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[5], a[4], a[0], //
            a[5], 0.0, -a[3], a[1], //
            -a[4], a[3], 0.0, a[2], //
            0.0, 0.0, 0.0, 0.0,
        )
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        let w = a.fixed_view::<3, 1>(3, 0);
        // let q = Quaternion::Exp(&w.into());
        // new is only unimplemented untill size 6

        Self::Ttype::from_iterator(
            [a[(0, 3)], a[(1, 3)], a[(2, 3)], w[0], w[1], w[2]]
                .iter()
                .cloned(),
        )
    }

    fn set(&mut self, a: Self::Ttype) {
        self.qtn = qtn::<f64>::new(<Quaternion as LieTypes>::Ttype::new(a[3], a[4], a[5]));
        self.point = a.fixed_view::<3, 1>(3, 0).into();
    }
}

impl LieCommon for SE3quat {}
// impl SE3 {
//     pub fn get_rotation(&self) -> na::SMatrix<f64, 3, 3> {
//         self.get_x().fixed_view::<3, 3>(0, 0).into()
//     }
//
//     pub fn get_translation(&self) -> na::SVector<f64, 3> {
//         self.get_x().fixed_view::<3, 1>(0, 3).into()
//     }
// }

// impl LieCommon for SE3 {}
