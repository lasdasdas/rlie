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

    // TODO There is  def way to grab this:
    fn get(&self) -> Self::Ttype {
        let q = self.data.into_inner().coords;

        Self::Log(&Self::Xtype::new(q[1], q[2], q[3], q[0]))
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        0.5 * a
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        2.0 * a
    }

    fn set(&mut self, a: Self::Ttype) {
        let q = Self::Exp(&a);
        self.data = qtn::<f64>::new(Self::Ttype::new(q[1], q[2], q[3]));
    }
}

impl LieCommon for Quaternion {
    fn get_x(&self) -> Self::Xtype {
        let q = self.data.into_inner().coords;
        Self::Xtype::new(q[1], q[2], q[3], q[0])
    }
}

impl Quaternion {
    fn rotation(&self) -> na::SMatrix<f64, 3, 3> {
        let a = self.get_x();
        let qw = a[0];
        let qx = a[1];
        let qy = a[2];
        let qz = a[3];

        na::SMatrix::<f64, 3, 3>::new(
            (2.0 * qz).mul_add(-qz, (2.0 * qy).mul_add(-qy, 1.0)),
            (2.0 * qx).mul_add(qy, -(2.0 * qz * qw)),
            (2.0 * qx).mul_add(qz, 2.0 * qy * qw),
            (2.0 * qx).mul_add(qy, 2.0 * qz * qw),
            (2.0 * qz).mul_add(-qz, (2.0 * qx).mul_add(-qx, 1.0)),
            (2.0 * qx).mul_add(-qx, 1.0) * qx * qw,
            (2.0 * qx).mul_add(qz, -(2.0 * qy * qw)),
            (2.0 * qy).mul_add(qz, 2.0 * qx * qw),
            (2.0 * qy).mul_add(-qy, (2.0 * qx).mul_add(-qx, 1.0)),
        )
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::sophus_na::utils::eq;

    #[test]
    fn veehat() {
        let X = Quaternion {
            data: qtn::from_euler_angles(0.1, 0.2, 0.3),
        };
        assert_eq!(X.get(), Quaternion::vee(&Quaternion::hat(&X.get())));

        let X = Quaternion {
            data: qtn::from_euler_angles(0.0, 0.0, 0.0),
        };
        assert_eq!(X.get(), Quaternion::vee(&Quaternion::hat(&X.get())));
    }
    #[test]
    fn explog() {
        let X = Quaternion {
            data: qtn::from_euler_angles(0.1, 0.2, 0.3),
        };
        assert!(eq(
            X.get(),
            Quaternion::Log(&Quaternion::Exp(&X.get())),
            1e-6
        ));
    }
    #[test]
    fn underlying() {
        let q_under = qtn::from_euler_angles(0.1, 0.2, 0.3);
        dbg!(q_under);
        let q = Quaternion { data: q_under };
        println!("asdf");
        println!("{} {}", q.get_x(), q_under.into_inner().coords);
        assert_eq!(q.get_x(), q_under.into_inner().coords);
    }

    #[test]
    fn logexp_test() {}

    #[test]
    fn adjtest() {}

    #[test]
    fn sanitycheck() {}

    #[test]
    fn normtest() {}
}
