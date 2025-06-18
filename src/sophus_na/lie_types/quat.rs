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
    const USIZE: usize = 4;
    type Ptcompositiontype = PtCompostitionQTM;
    type Compositiontype = QtnCompositionNa;
    type SqMatrixtype = QuaterionSqNa;
    type Xtype = na::SMatrix<f64, 4, 1>;
    type Thattype = na::SMatrix<f64, 3, 1>;
    type Ttype = na::SMatrix<f64, 3, 1>;

    type Pttype = na::SMatrix<f64, 4, 1>;
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;

    type Adjtype = na::SMatrix<f64, 3, 3>;
    type Appjtype = na::SMatrix<f64, 3, 3>;

    // TODO There is  def way to grab this:
    fn get_x(&self) -> Self::Xtype {
        let q = self.data.into_inner().coords;
        Self::Xtype::new(q[1], q[2], q[3], q[0])
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        0.5 * a
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        2.0 * a
    }

    fn set(&mut self, a: &Self::Xtype) {
        self.data = qtn::<f64>::new(na::SMatrix::<f64, 3, 1>::new(a[1], a[2], a[3]));
    }
    fn from_x(a: &Self::Xtype) -> Self {
        Quaternion {
            data: qtn::<f64>::new(na::SMatrix::<f64, 3, 1>::new(a[1], a[2], a[3])),
        }
    }
    fn inverse(&self) -> Self {
        Self {
            data: self.data.inverse(),
        }
    }
    fn from_iterator(a: &[f64]) -> Self {
        Quaternion {
            data: na::geometry::UnitQuaternion::new_normalize(na::geometry::Quaternion::new(
                a[3], a[4], a[5], a[6],
            )),
        }
    }
    // impl Iterator< Item = f64>
    fn into_iterator(self) -> impl Iterator<Item = f64> {
        let q = self.data.quaternion().clone();
        [q[0], q[1], q[2], q[3]].into_iter()
    }
}

impl LieCommon for Quaternion {}

impl Quaternion {
    fn to_rotation(self) -> na::SMatrix<f64, 3, 3> {
        self.data.to_rotation_matrix().into()
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::sophus_na::utils::eq;

    #[test]
    fn ExpLog() {
        let X = Quaternion {
            data: qtn::from_euler_angles(0.1, 0.2, 0.3),
        };
        assert!(eq(
            X.get_x(),
            Quaternion::Exp(&Quaternion::Log(&X.get_x())),
            1e-7
        ));

        let X = Quaternion {
            data: qtn::from_euler_angles(0.0, 0.0, 0.0),
        };
        assert!(eq(
            X.get_x(),
            Quaternion::Exp(&Quaternion::Log(&X.get_x())),
            1e-7
        ));
    }
    #[test]
    fn explog() {}

    #[test]
    fn logexp_test() {}

    #[test]
    fn adjtest() {}

    #[test]
    fn sanitycheck() {}

    #[test]
    fn normtest() {}
}
