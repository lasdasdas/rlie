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
use crate::sophus_na::lie_types::so3::*;
use crate::sophus_na::utils::{c4to3, skew};
use nalgebra::geometry::UnitQuaternion as qtn;
use nalgebra::geometry::*;
use std::ops::Mul;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE3 {
    pub data: na::geometry::Isometry3<f64>,
}
impl Mul for SE3 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        let prov = self.data * rhs.data;

        let q1 = qtn::new_normalize(prov.rotation.into_inner().normalize());

        SE3 {
            data: Isometry3::from_parts(prov.translation, q1),
        }
    }
}

pub fn getsamplepointcloud(
    N: usize,
    prt: SE3,
    seed: u64,
) -> (<SE3 as LieTypes>::Ptarrtype, <SE3 as LieTypes>::Ptarrtype) {
    let mut rng = StdRng::seed_from_u64(seed);

    let mut pts = <SE3 as LieTypes>::Ptarrtype::zeros(N);

    for i in 0..N {
        pts[(i, 0)] = rng.random_range(0.0..10.0);
        pts[(i, 1)] = rng.random_range(0.0..10.0);
        pts[(i, 2)] = rng.random_range(0.0..10.0);
        pts[(i, 3)] = 1.0;
    }

    let pts_clone = prt.apply_n(&pts);
    (pts, pts_clone)
}

impl SE3 {
    pub fn apply_n(&self, pts: &<Self as LieTypes>::Ptarrtype) -> <Self as LieTypes>::Ptarrtype {
        let mut pts_clone = <Self as LieTypes>::Ptarrtype::zeros(pts.nrows());

        for i in 0..pts.nrows() {
            let ptrot = self.apply(&pts.row(i).transpose());
            pts_clone
                .fixed_view_mut::<1, 4>(i, 0)
                .copy_from(&ptrot.transpose());
        }
        pts_clone
    }
}

impl LieAdjointTrait for SE3 {
    fn adjoint_matrix(&self) -> <Self as LieTypes>::Adjtype {
        let mut ret = <Self as LieTypes>::Adjtype::zeros();

        let t = self.get_translation();
        let R = self.get_rotation();

        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&t) * R));
        ret
    }
}

impl LieTypes for SE3 {
    const USIZE: usize = 7;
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

    fn get_x(&self) -> Self::Xtype {
        self.data.to_matrix()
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
        Self::Ttype::new(
            a[(0, 3)],
            a[(1, 3)],
            a[(2, 3)],
            a[(2, 1)],
            a[(0, 2)],
            a[(1, 0)],
        )
    }

    // fn set(&mut self, a: &Self::Xtype) {
    //     assert_no_nan!(a);
    //
    //     let q = qtn::from_matrix(&a.fixed_view::<3, 3>(0, 0).into());
    //     let t = Translation3::new(a[(0, 3)], a[(1, 3)], a[(2, 3)]);
    //     self.data = Isometry3::from_parts(t, q);
    // }

    fn inverse(&self) -> Self {
        Self {
            data: self.data.inverse(),
        }
    }

    fn from_x(a: &Self::Xtype) -> Self {
        let r = a.fixed_view::<3, 3>(0, 0) + a.fixed_view::<3, 3>(0, 0).transpose() / 2.0;
        let q = qtn::from_matrix(&r);
        let t = Translation3::new(a[(0, 3)], a[(1, 3)], a[(2, 3)]);
        SE3 {
            data: Isometry3::from_parts(t, q),
        }
    }

    fn from_iterator(a: &[f64]) -> Self {
        let t = Translation3::new(a[0], a[1], a[2]);
        let q = na::geometry::UnitQuaternion::new_normalize(na::geometry::Quaternion::new(
            a[3], a[4], a[5], a[6],
        ));
        SE3 {
            data: Isometry3::from_parts(t, q),
        }
    }
    // impl Iterator< Item = f64>
    fn into_iterator(self) -> impl Iterator<Item = f64> {
        let q = self.data.rotation.quaternion();
        let t = self.data.translation.vector;
        //TODO reivew order
        [t[0], t[1], t[2], q[0], q[1], q[2], q[3]].into_iter()
    }
}

impl SE3 {
    pub fn LogD(&self) -> <Self as LieTypes>::Ttype {
        let q = self.data.rotation.into_inner().normalize();
        let q1 = qtn::new_normalize(q.normalize());
        let R: na::SMatrix<f64, 3, 3> = q1.to_homogeneous().fixed_view::<3, 3>(0, 0).into();

        let t = self.data.translation.vector;

        let cos_theta = ((R.trace() - 1.0) * 0.5).clamp(-1.0, 1.0);
        let theta = cos_theta.acos();

        let w = if theta.abs() < 1e-9 {
            na::Vector3::zeros()
        } else {
            let skew = (R - R.transpose()) * (0.5 / theta.sin());
            na::Vector3::new(skew[(2, 1)], skew[(0, 2)], skew[(1, 0)]) * theta
        };

        let w_norm = w.norm();
        let w_hat = hat(&w);

        let Vinv = if w_norm < SE3::EPS {
            na::Matrix3::identity() - 0.5 * w_hat
        } else {
            let half_theta = 0.5 * w_norm;
            let cot_half = (half_theta.cos()) / (half_theta.sin());
            na::Matrix3::identity() - 0.5 * w_hat
                + (1.0 / (w_norm * w_norm)) * (1.0 - 0.5 * w_norm * cot_half) * (w_hat * w_hat)
        };

        let v = Vinv * t;
        na::Vector6::new(v[0], v[1], v[2], w[0], w[1], w[2])
    }
    pub fn get_so3(&self) -> SO3 {
        SO3 {
            data: self.data.rotation.to_rotation_matrix(),
        }
    }

    pub fn from_xyzrpy(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> SE3 {
        let q = Rotation3::from_euler_angles(roll, pitch, yaw);
        let t = Translation3::new(x, y, z);
        SE3 {
            data: Isometry3::from_parts(t, q.into()),
        }
    }

    pub fn from_xyzrpy_v(d: &na::SMatrix<f64, 1, 6>) -> SE3 {
        let q = Rotation3::from_euler_angles(d[3], d[4], d[5]);
        let t = Translation3::new(d[0], d[1], d[2]);
        SE3 {
            data: Isometry3::from_parts(t, q.into()),
        }
    }
    pub fn get_rotation(&self) -> na::SMatrix<f64, 3, 3> {
        self.get_x().fixed_view::<3, 3>(0, 0).into()
    }

    pub fn get_translation(&self) -> na::SVector<f64, 3> {
        self.get_x().fixed_view::<3, 1>(0, 3).into()
    }

    fn left_jacobian_inner(tau: &<Self as LieTypes>::Ttype) -> <Self as LieTypes>::Adjtype {
        let pt: na::SMatrix<f64, 3, 1> = tau.fixed_view::<3, 1>(0, 0).into();
        let thetas: na::SMatrix<f64, 3, 1> = tau.fixed_view::<3, 1>(3, 0).into();
        let theta = thetas.norm();

        let so3 = SO3::from_x(&SO3::Exp(&thetas));

        let th_skew = skew(&thetas);
        let p_skew = skew(&pt);

        let Jl = so3.left_jacobian();

        let pqtheta = if theta < <Self as LieTypes>::EPS {
            0.5 * p_skew
        } else {
            // Arg 1
            0.5 * p_skew +

            //Arg 2: scalar
            ((theta - f64::sin(theta)) / theta.powi(3))
            //Arg 2: matrices
            * (th_skew * p_skew + p_skew * th_skew + th_skew * p_skew * th_skew)

            //Arg 3: scalar
            - ((1.0 - theta.powi(2) / 2.0  - f64::cos(theta)) / theta.powi(4))
            //Arg 3: matrices
            * (th_skew * th_skew * p_skew + p_skew * th_skew * th_skew
                - 3.0 * th_skew * p_skew * th_skew)
            //Arg 4: scalar
            -0.5
                * ((1.0 - theta.powi(2) /2.0 - f64::cos(theta)) / theta.powi(4)
                    - 3.0 * (theta - f64::sin(theta) - theta.powi(3) / 6.0) / theta.powi(5))
            //Arg 4: matrices
                    * (th_skew * p_skew * th_skew * th_skew + th_skew * th_skew * p_skew * th_skew)
        };

        let mut ret = nalgebra::SMatrix::<f64, 6, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(pqtheta));

        ret
    }

    fn left_jacobian_inner_inv(tau: &<Self as LieTypes>::Ttype) -> <Self as LieTypes>::Adjtype {
        let pt: na::SMatrix<f64, 3, 1> = tau.fixed_view::<3, 1>(0, 0).into();
        let thetas: na::SMatrix<f64, 3, 1> = tau.fixed_view::<3, 1>(3, 0).into();
        let theta = thetas.norm();

        let th_skew = skew(&thetas);
        let p_skew = skew(&pt);
        let so3 = SO3::from_x(&SO3::Exp(&thetas));

        let Jlinv = so3.left_jacobian_inv();

        let pqtheta = if theta < <Self as LieTypes>::EPS {
            0.5 * p_skew
        } else {
            // Arg 1
            0.5 * p_skew +

            //Arg 2: scalar
            ((theta - f64::sin(theta)) / theta.powi(3))
            //Arg 2: matrices
            * (th_skew * p_skew + p_skew * th_skew + th_skew * p_skew * th_skew)

            //Arg 3: scalar
            - ((1.0 - theta.powi(2) / 2.0  - f64::cos(theta)) / theta.powi(4))
            //Arg 3: matrices
            * (th_skew * th_skew * p_skew + p_skew * th_skew * th_skew
                - 3.0 * th_skew * p_skew * th_skew)
            //Arg 4: scalar
            -0.5
                * ((1.0 - theta.powi(2) /2.0 - f64::cos(theta)) / theta.powi(4)
                    - 3.0 * (theta - f64::sin(theta) - theta.powi(3) / 6.0) / theta.powi(5))
            //Arg 4: matrices
                    * (th_skew * p_skew * th_skew * th_skew + th_skew * th_skew * p_skew * th_skew)
        };

        let mut ret = nalgebra::SMatrix::<f64, 6, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&Jlinv);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&Jlinv);
        ret.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-Jlinv * pqtheta * Jlinv));

        ret
    }
}

fn hat(v: &na::Vector3<f64>) -> na::Matrix3<f64> {
    na::Matrix3::new(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0)
}

impl LieCommon for SE3 {
    fn Log(in_: &Self::Xtype) -> Self::Ttype {
        let R: na::SMatrix<f64, 3, 3> = in_.fixed_view::<3, 3>(0, 0).into();
        let t: na::SMatrix<f64, 3, 1> = in_.fixed_view::<3, 1>(0, 3).into();

        let cos_theta = ((R.trace() - 1.0) * 0.5).clamp(-1.0, 1.0);
        let theta = cos_theta.acos();

        let w = if theta.abs() < 1e-9 {
            na::Vector3::zeros()
        } else {
            let skew = (R - R.transpose()) * (0.5 / theta.sin());
            na::Vector3::new(skew[(2, 1)], skew[(0, 2)], skew[(1, 0)]) * theta
        };

        let w_norm = w.norm();
        let w_hat = hat(&w);

        let Vinv = if w_norm < SE3::EPS {
            na::Matrix3::identity() - 0.5 * w_hat
        } else {
            let half_theta = 0.5 * w_norm;
            let cot_half = (half_theta.cos()) / (half_theta.sin());
            na::Matrix3::identity() - 0.5 * w_hat
                + (1.0 / (w_norm * w_norm)) * (1.0 - 0.5 * w_norm * cot_half) * (w_hat * w_hat)
        };

        let v = Vinv * t;
        na::Vector6::new(v[0], v[1], v[2], w[0], w[1], w[2])
    }

    fn Exp(xi: &na::Vector6<f64>) -> na::SMatrix<f64, 4, 4> {
        let v = xi.fixed_rows::<3>(0).into_owned();
        let w = xi.fixed_rows::<3>(3).into_owned();

        let theta = w.norm();
        let w_hat = hat(&w);

        let R = if theta < 1e-9 {
            na::Matrix3::identity() + w_hat
        } else {
            na::Matrix3::identity()
                + (theta.sin() / theta) * w_hat
                + ((1.0 - theta.cos()) / (theta * theta)) * (w_hat * w_hat)
        };

        let V = if theta < 1e-9 {
            na::Matrix3::identity() + 0.5 * w_hat
        } else {
            na::Matrix3::identity()
                + ((1.0 - theta.cos()) / (theta * theta)) * w_hat
                + ((theta - theta.sin()) / (theta * theta * theta)) * (w_hat * w_hat)
        };

        let t = V * v;

        na::SMatrix::<f64, 4, 4>::from_row_slice(&[
            R[(0, 0)],
            R[(0, 1)],
            R[(0, 2)],
            t[0],
            R[(1, 0)],
            R[(1, 1)],
            R[(1, 2)],
            t[1],
            R[(2, 0)],
            R[(2, 1)],
            R[(2, 2)],
            t[2],
            0.0,
            0.0,
            0.0,
            1.0,
        ])
    }
    fn print(&self) {
        let (r, p, y) = self.data.rotation.euler_angles();
        println!("t{} r{} {} {}", self.get_translation(), r, p, y);
    }

    // fn delta_update(&mut self, d: &Self::Ttype) {
    //     let a = Self::Exp(d) * self.get_x();
    //
    //     *self = Self::from_x(&a);
    // }
    // fn Exp(in_: &Self::Ttype) -> Self::Xtype {
    //     let mut in_2 = in_.clone();
    //     let q = in_.fixed_view::<4, 1>(3, 0);
    //     let q2 = q.normalize();
    //     in_2.fixed_view_mut::<4, 1>(0, 0).copy_from(&q2);
    //
    //     println!(" before{} ", in_);
    //     println!(" after{} ", in_2);
    //
    //     Self::Exp_inner(&in_2)
    // }
}

impl LieJacobianTrait for SE3 {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 176 in "AmicroLieTheory"

        let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
        let R = self.get_rotation();
        let t = self.get_translation();

        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&t) * R));
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);

        -ret
    }

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype {
        // Implemented from eq 182 in "amicrolietheory"

        let px = skew(&c4to3(p));
        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        let R = self.get_rotation();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-R * px));
        ret
    }

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        unimplemented!();
    }

    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // From rigth below eq 180 in "amicrolietheory"
        SE3::left_jacobian_inner(&-self.get_t())
    }

    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq 170a in "amicrolietheory"
        SE3::left_jacobian_inner(&self.get_t())
    }

    fn right_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // SE3::left_jacobian_inner_inv(&-self.get_t())
        self.right_jacobian().try_inverse().unwrap()
    }

    fn left_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        SE3::left_jacobian_inner_inv(&self.get_t())
        // self.left_jacobian().try_inverse().unwrap()
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::assert_matrices_approx_eq;
    use crate::assert_no_nan;
    use crate::sophus_na::utils::eq;

    #[test]
    fn sanity() {
        let s = SE3::from_xyzrpy(1.0, 1.2, 1.1, 0.1, 0.2, 0.3);

        let s2 = SE3::from_x(&s.get_x());
        let sinv = s.inverse();

        let I = <SE3 as LieTypes>::Xtype::identity();
        assert!(eq(s.get_x(), s.get_x(), 1e-6));
        assert!(eq(s.get_x(), s2.get_x(), 1e-6));
        assert!(eq(
            I,
            SE3::inner_composition(&sinv.get_x(), &s2.get_x()),
            1e-6
        ));
    }
    #[test]
    fn jacobian_fundamental() {
        let X = SE3::from_xyzrpy(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        let lj = X.left_jacobian();
        let lji = X.left_jacobian_inv();
        let I = <SE3 as LieTypes>::Adjtype::identity();
        println!("{:.4}", lj * lji);
        assert_matrices_approx_eq!(lj * lji, I, 1e-5);
    }
    #[test]
    fn left_compare() {
        let X = SE3::from_xyzrpy(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        let lj = X.left_jacobian();
        let lji = X.left_jacobian_inv();
        let lji_sin = lj.try_inverse().unwrap();

        println!("{lji:.4}");
        println!("{lji_sin:.4}");
        assert_matrices_approx_eq!(lji, lji_sin, 1e-5);
    }
    #[test]
    fn right_compare() {
        let X = SE3::from_xyzrpy(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        let rj = X.right_jacobian();
        let rji = X.right_jacobian_inv();
        let rji_sin = rj.try_inverse().unwrap();
        assert_matrices_approx_eq!(rji, rji_sin, 1e-5);
    }
    #[test]
    fn jacobian_properties() {
        let X = SE3::from_xyzrpy(0.0, 0.0, 0.0, 0.0, 0.0, 1.0);
        let adj = X.adjoint_matrix();

        let lj = X.left_jacobian();
        let lji = X.left_jacobian_inv();
        assert_matrices_approx_eq!(lj.try_inverse().unwrap(), lji, 1e-5);

        let rj = X.right_jacobian();
        let _rji = X.right_jacobian_inv();

        println!("{lj:.4}");
        println!("{:.4}", adj * rj);

        assert_matrices_approx_eq!(adj * rj, lj, 1e-5);
        //assert_matrices_approx_eq!(lji * adj, rj, 1e-5);
    }
    #[test]
    fn no_nans() {
        let X = SE3::from_xyzrpy(1.0, 1.0, 1.0, 1.0, 1.0, 1.0);

        assert_no_nan!(X.get_x());
        assert_no_nan!(X.left_jacobian());
        assert_no_nan!(X.left_jacobian_inv());
        assert_no_nan!(X.right_jacobian());
        assert_no_nan!(X.right_jacobian_inv());
        assert_no_nan!(X.adjoint_matrix());

        let X = SE3::from_xyzrpy(1.0, 1.0, 1.0, 0.0, 0.0, 0.0);

        assert_no_nan!(X.get_x());
        assert_no_nan!(X.left_jacobian());
        assert_no_nan!(X.left_jacobian_inv());
        assert_no_nan!(X.right_jacobian());
        assert_no_nan!(X.right_jacobian_inv());
        assert_no_nan!(X.adjoint_matrix());
    }
    #[test]
    fn toy_rotation() {
        let q = Rotation3::from_euler_angles(1.0, 1.0, 1.0);
        println!("{q}");
    }

    #[test]
    fn infinite_loop() {
        let A = SE3::from_x(&na::Matrix4::<f64>::identity());
        dbg!(A.data);
        SE3::log(&A.get_x());
    }
    use nalgebra as na;
    use std::fs::File;
    use std::io::{BufRead, BufReader};

    fn read_csv_to_matrices(
        filename: &str,
    ) -> Vec<(na::SMatrix<f64, 6, 1>, na::SMatrix<f64, 6, 6>)> {
        let file = File::open(filename).unwrap();
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let mut result = Vec::new();

        while let Some(Ok(tau_line)) = lines.next() {
            if tau_line.trim_start().starts_with("//") {
                continue;
            }
            let tau_values: Vec<f64> = tau_line
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(tau_values.len(), 6);
            let tau = na::SMatrix::<f64, 6, 1>::from_row_slice(&tau_values);

            let mat_line = lines.next().unwrap().unwrap();
            let mat_values: Vec<f64> = mat_line
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(mat_values.len(), 36);
            let mat = na::SMatrix::<f64, 6, 6>::from_row_slice(&mat_values);

            result.push((tau, mat));
        }

        result
    }

    #[test]
    fn test_right_jacobians() {
        let matrices =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_se3/right_jacobians.csv");
        println!("right_jacobians.csv: {} tau-matrix pairs", matrices.len());
    }

    #[test]
    fn test_right_jacobians_inv() {
        let data =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_se3/right_jacobians_inv.csv");

        for e in data {
            let m = SE3::from_x(&SE3::Exp(&e.0)).right_jacobian_inv();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_left_jacobians_reg() {
        let data = read_csv_to_matrices("./src/sophus_na/lie_types/data_se3/left_jacobians.csv");
        for e in data {
            let m = SE3::from_x(&SE3::Exp(&e.0)).left_jacobian();
            let rt = SE3::from_x(&SE3::Exp(&e.0)).get_t();
            // assert_matrices_approx_eq!(rt, e.0, 1e-6);
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_left_jacobians_inv() {
        let data =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_se3/left_jacobians_inv.csv");
        for e in data {
            let m = SE3::from_x(&SE3::Exp(&e.0)).left_jacobian_inv();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_adjoints() {
        let data = read_csv_to_matrices("./src/sophus_na/lie_types/data_se3/adjoints.csv");
        for e in data {
            let m = SE3::from_x(&SE3::Exp(&e.0)).adjoint_matrix();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }
}

//     #[test]
//     fn pmlr() {
//         let X = SE3 {
//             data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
//         };
//
//         let Y = SE3 {
//             data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
//         };
//
//         let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
//         let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());
//
//         let Y2 = SE3::right_plus(&X.get_x(), &tau_x);
//         let Y3 = SE3::left_plus(&tau_eps, &X.get_x());
//
//         assert!(eq(Y2, Y.get_x(), 1e-6));
//         assert!(eq(Y3, Y.get_x(), 1e-6));
//     }
//
//     #[test]
//     fn logexp_test() {
//         let mut X = SE3 {
//             data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
//         };
//         assert!(eq(X.get_t(), SE3::Log(&SE3::Exp(&X.get_t())), 1e-6));
//
//         X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
//         assert!(eq(X.get_t(), SE3::Log(&SE3::Exp(&X.get_t())), 1e-6));
//
//         // This fails
//         //X.data = [1.0, 3.0, 1.0, 0.0, 0.0, 2.0].into();
//         //assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));
//     }
//
//     #[test]
//     fn adjtest() {
//         // let X = SE3 {
//         //     data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
//         // };
//         //
//         // let Y = SE3 {
//         //     data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
//         // };
//         //
//         // let adj = X.adjoint_matrix();
//         //
//         // let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());
//         // let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
//         //
//         // let tau_eps2 = adj.transpose() * tau_x;
//         //
//         // assert!(eq(tau_eps2, tau_eps, 1e6));
//     }
//
//     #[test]
//     fn sanitycheck() {
//         // let X = SE3 {
//         //     data: [1.0, 2.0, 3.0, 1.0, 2.0, 3.0].into(),
//         // };
//         //
//         // let _XporXinv = X.get_x() * X.get_x().inv();
//         //
//         // let Y = SE3 {
//         //     data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
//         // };
//         //
//         // let adj = X.adjoint_matrix();
//         //
//         // let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());
//         // let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
//         //
//         // let tau_eps2 = adj.transpose() * tau_x;
//         //
//         // assert!(eq(tau_eps2, tau_eps, 1e6));
//     }
//
//     #[test]
//     fn normtest() {
//         let x : na::SMatrix<f64, 6, 1>  = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into();
//         let norm : f64=  x.norm();
//         dbg!(norm);
//
//         assert!(norm == 2.0_f64.powf(0.5));
//     }
// }
