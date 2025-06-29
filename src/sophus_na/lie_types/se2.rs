#![allow(dead_code)]

extern crate nalgebra;
use nalgebra::geometry::*;
use nalgebra::{self as na, SimdComplexField};

use crate::nalgebra_lie::lie::SSMatrix;
use crate::sophus::sophus_base::*;
use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::lie_types::core::*;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE2 {
    // Rigid motion, tangent vector with dimension 3 (2 translation + 1 rotation)
    // Reference: Table I, row 4, column 4
    pub data: na::geometry::Isometry2<f64>,
}

impl LieTypes for SE2 {
    const USIZE: usize = 3;
    type Xtype = SSMatrix<f64, 3>; // 3x3; Table I, row 4, column 4
    type Thattype = SSMatrix<f64, 3>; // 3x3; Table I, row 4, column 6, matrix exponental, eq. 153 (left)
    type Ttype = na::SMatrix<f64, 3, 1>; // Tangent 3x1: Table I, row 4, column 8, eq. 153 (right)

    type Ptcompositiontype = PtCompostitionSOM;
    type Compositiontype = MultCompositionM;
    type SqMatrixtype = NumericSqNa;
    // Note:
    // This could also be 2x1 vector, but convention is 3 for pure matrix operation
    // because additional dimension refers addition which inherits to matrix operation
    // this is faster, but due to this dimension needs more memory
    // in comparison to two dimensions, which occupies less memory but is slower
    // due to more operations
    // When 3x1: action would be M[3x3]xPt[3x1]
    // When 2x1: action would be R[2x2]xPt[2x1] + t[2x1]
    type Pttype = na::SMatrix<f64, 3, 1>; // Point 2x1 x,y und 1.0 ex.: {2.1, -0.14, 1.0}

    // Note:
    // VecStorage is the only one that works with dynamic matrices
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;

    type Adjtype = na::SMatrix<f64, 3, 3>; // tau x tau

    type Appjtype = na::SMatrix<f64, 2, 4>; // TODO: ??

    // 1. M: square(size); number of rows of X
    // 2: x, y, omega; size of tau
    // <3, 3>

    fn get_x(&self) -> Self::Xtype {
        self.data.to_matrix()
    }

    fn set(&mut self, a: &Self::Xtype) {
        self.data = Self::from_x(a).data;
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[2], a[0], //
            a[2], 0.0, a[1], //
            0.0, 0.0, 0.0,
        )
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        Self::Ttype::new(a[(0, 2)], a[(1, 2)], a[(1, 0)])
    }

    fn inverse(&self) -> Self {
        Self {
            data: self.data.inverse(),
        }
    }
    fn from_x(a: &Self::Xtype) -> Self {
        let r = UnitComplex::from_matrix(&a.fixed_view::<2, 2>(0, 0).into());
        let t = Translation2::new(a[(0, 2)], a[(1, 2)]);
        SE2 {
            data: Isometry2::from_parts(t, r),
        }
    }
    fn from_iterator(a: &[f64]) -> Self {
        let t = Translation2::new(a[0], a[1]);
        let r = UnitComplex::new(a[2]);
        SE2 {
            data: Isometry2::from_parts(t, r),
        }
    }
    // impl Iterator< Item = f64>
    fn into_iterator(self) -> impl Iterator<Item = f64> {
        let theta = self.data.rotation.angle();
        let t = self.data.translation.vector;
        [t[0], t[1], theta].into_iter()
    }
}

impl LieCommon for SE2 {
    // fn Exp(in_: &Self::Ttype) -> Self::Xtype {
    //     let mut ret = <Self as LieTypes>::Xtype::zeros();
    //     let theta = in_[2];
    //     let t = na::SMatrix::<f64, 2, 1>::new(in_[0], in_[1]);
    //     ret[(0, 0)] = theta.cos();
    //     ret[(0, 1)] = -theta.sin();
    //     ret[(1, 0)] = theta.sin();
    //     ret[(1, 1)] = theta.cos();
    //
    //     let I = na::SMatrix::<f64, 2, 2>::zeros();
    //     let one_skew = na::SMatrix::<f64, 2, 2>::new(0.0, -1.0, 1.0, 0.0);
    //
    //     let V = i
    //
    //     ret
    // }
}

impl SE2 {
    pub fn get_rotation(&self) -> na::SMatrix<f64, 2, 2> {
        self.get_x().fixed_view::<2, 2>(0, 0).into()
    }

    pub fn get_translation(&self) -> na::SVector<f64, 2> {
        // TODO inefficient
        self.get_x().fixed_view::<2, 1>(0, 2).into()
    }

    pub fn from_xytheta(x: f64, y: f64, theta: f64) -> SE2 {
        let q = UnitComplex::new(theta);
        let t = Translation2::new(x, y);
        SE2 {
            data: Isometry2::from_parts(t, q),
        }
    }
    pub fn adjoint_matrix(&self) -> <Self as LieTypes>::Adjtype {
        // let p1 = self.data.translation.vector[0];
        // let p2 = self.data.translation.vector[1];
        // let theta = self.data.rotation.angle();
        //
        // let cos_theta = theta.cos();
        // let sin_theta = theta.sin();
        //
        // <Self as LieTypes>::Adjtype::new(
        //     cos_theta,
        //     -sin_theta,
        //     p2 * sin_theta - p1 * cos_theta,
        //     sin_theta,
        //     cos_theta,
        //     -p2 * cos_theta - p1 * sin_theta,
        //     0.0,
        //     0.0,
        //     1.0,
        // )
        let R = self.get_rotation();
        let t = self.get_translation();
        let one_skew = na::SMatrix::<f64, 2, 2>::new(0.0, -1.0, 1.0, 0.0);

        let tone_skew = one_skew * t;
        let mut ret = <Self as LieTypes>::Adjtype::zeros();

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<2, 1>(0, 2).copy_from(&tone_skew);

        ret[(2, 2)] = 1.0;
        ret
    }
    fn right_jacobian_internal(p1: f64, p2: f64, theta: f64) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 163 in "amicrolietheory"

        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        const EPSILON: f64 = 1e-6;

        if theta.abs() < EPSILON {
            <Self as LieTypes>::Adjtype::new(
                1.0,
                0.0,
                -p2 / 2.0 + p1 * theta / 6.0,
                -theta / 2.0,
                1.0 - theta * theta / 6.0,
                p1 / 2.0 + p2 * theta / 6.0,
                0.0,
                0.0,
                1.0,
            )
        } else {
            <Self as LieTypes>::Adjtype::new(
                sin_theta / theta,
                (1.0 - cos_theta) / theta,
                (theta * p1 - p2 + p2 * cos_theta - p1 * sin_theta) / (theta * theta),
                (cos_theta - 1.0) / theta,
                sin_theta / theta,
                (theta * p2 + p1 - p1 * cos_theta - p2 * sin_theta) / (theta * theta),
                0.0,
                0.0,
                1.0,
            )
        }
    }
    fn left_jacobian_internal(p1: f64, p2: f64, theta: f64) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 163 in "amicrolietheory"

        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        const EPSILON: f64 = 1e-9;

        if theta.abs() < EPSILON {
            // Taylor series approximations for theta -> 0
            // Self::Adjtype::new(
            //     1.0 - theta * theta / 6.0,
            //     theta / 2.0,
            //     p1 / 2.0 + p2 * theta / 6.0,
            //     -theta / 2.0,
            //     1.0 - theta * theta / 6.0,
            //     p2 / 2.0 - p1 * theta / 6.0,
            //     0.0,
            //     0.0,
            //     1.0,
            // )
            <Self as LieTypes>::Adjtype::identity()
        } else {
            <Self as LieTypes>::Adjtype::new(
                sin_theta / theta,
                (cos_theta - 1.0) / theta,
                (theta * p1 + p2 - p2 * cos_theta - p1 * sin_theta) / (theta * theta),
                (1.0 - cos_theta) / theta,
                sin_theta / theta,
                (-p1 + theta * p2 + p1 * cos_theta - p2 * sin_theta) / (theta * theta),
                0.0,
                0.0,
                1.0,
            )
        }
    }
}

impl LieJacobianTrait for SE2 {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        unimplemented!()
    }

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype {
        unimplemented!()
    }

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        unimplemented!();
    }

    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 164 in "amicrolietheory"
        let p1 = self.data.translation.vector[0];
        let p2 = self.data.translation.vector[1];
        let theta = self.data.rotation.angle();
        SE2::left_jacobian_internal(p1, p2, theta)
    }

    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 163 in "amicrolietheory"
        let p1 = self.data.translation.vector[0];
        let p2 = self.data.translation.vector[1];
        let theta = self.data.rotation.angle();

        SE2::right_jacobian_internal(p1, p2, theta)
    }

    fn right_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO
        // There is no closed option on AmicroLieTheory, this will do for now
        let inverse = self.inverse();
        let p1 = inverse.data.translation.vector[0];
        let p2 = inverse.data.translation.vector[1];
        let theta = inverse.data.rotation.angle();

        SE2::right_jacobian_internal(p1, p2, theta)
            .try_inverse()
            .expect("inversion failed")
    }

    fn left_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO
        // There is no closed option on AmicroLieTheory, this will do for now
        self.left_jacobian()
            .try_inverse()
            .expect("inversion failed")
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn se2structure() {
        // Create an instance of SE2; a point in manifold
        // x and y at 1.0; phi rotated by 0.0
        let X = SE2::from_xytheta(1.0, 1.0, 0.0);

        // Test structure of data array
        assert_eq!(X.get_t()[0], 1.0);
    }

    #[test]
    fn se2rotation() {
        let X = SE2::from_xytheta(1.0, 1.0, 0.0);

        let rot = X.get_rotation();

        // Expects rotation matrix
        // cos 0.0  sin 0.0
        // -sin 0.0 cos 0.0
        // Which is the identity matrix in this case
        assert_eq!(rot[(0, 0)], 1.0);
        assert_eq!(rot[(1, 1)], 1.0);
        assert_eq!(rot[(0, 1)], 0.0);
        assert_eq!(rot[(1, 0)], 0.0);
    }

    #[test]
    fn se2_hat_test() {
        let X = SE2::from_xytheta(1.0, 1.0, 0.0);

        let x_hat = SE2::hat(&X.get_t());
        assert_eq!(x_hat[(2, 2)], 0.0); // always 0
        assert_eq!(x_hat[(2, 1)], 0.0); // always 0
        assert_eq!(x_hat[(0, 0)], 0.0); // angle phi is 0
        assert_eq!(x_hat[(0, 1)], 0.0); // angle phi is 0
        assert_eq!(x_hat[(1, 0)], 0.0); // angle phi is 0
        assert_eq!(x_hat[(1, 1)], 0.0); // angle phi is 0
    }

    #[test]
    fn se2_veehat_test() {
        let X = SE2::from_xytheta(1.0, 1.0, 0.0);

        let x_hat = SE2::hat(&X.get_t());
        let x_vee = SE2::vee(&x_hat);

        // Expects the serial application of hat and vee
        // to be equal to original input data
        assert_eq!(x_vee[0], 1.0);
        assert_eq!(x_vee[1], 1.0);
        assert_eq!(x_vee[2], 0.0);
    }
}
