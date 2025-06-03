#![allow(dead_code)]
#![allow(non_snake_case)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::sophus::sophus_base::{LieCommon, /*LieJacobianTrait,*/ LieTypes};
use crate::sophus_na::lie_types::core::{QtnCompositionNa, QuaterionSqNa};
use nalgebra::geometry::UnitQuaternion as qtn;

use super::core::PtCompostitionQTM;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct Quaternion {
    pub data: qtn<f64>,
}

impl LieTypes for Quaternion {
    type Ptcompositiontype = PtCompostitionQTM;
    type Compositiontype = QtnCompositionNa;
    type SqMatrixtype = QuaterionSqNa;
    const TSIZE: usize = 3;
    type Xtype = na::SMatrix<f64, 4, 1>;
    type Thattype = na::SMatrix<f64, 3, 1>;
    type Ttype = na::SMatrix<f64, 3, 1>;

    type Pttype = na::SMatrix<f64, 4, 1>;
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;

    type Adjtype = na::SMatrix<f64, 3, 3>;
    type Appjtype = na::SMatrix<f64, 3, 3>;

    fn get(&self) -> Self::Ttype {
        self.data
            .into_inner()
            .coords
            .fixed_view::<3, 1>(0, 0)
            .into()
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        0.5 * a
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        2.0 * a
    }

    fn set(&mut self, a: Self::Ttype) {
        self.data = qtn::<f64>::new(a);
    }
}

impl LieCommon for Quaternion {}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn veehat() {
        let X = Quaternion {
            data: qtn::from_euler_angles(0.1, 0.2, 0.3),
        };
        assert_eq!(X.get(), Quaternion::vee(&Quaternion::hat(&X.get())));
    }
    #[test]
    fn pmlr() {}

    #[test]
    fn logexp_test() {}

    #[test]
    fn adjtest() {}

    #[test]
    fn sanitycheck() {}

    #[test]
    fn normtest() {}
}
