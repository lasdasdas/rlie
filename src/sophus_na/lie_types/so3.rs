#![allow(dead_code)]
#![allow(non_snake_case)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::lie::SSMatrix;
use crate::sophus::sophus_base::{
    LieAdjointTrait, LieCommon, LieJacobianTrait, LieTypes, MultCompositionM, PtCompostitionSOM,
};
use crate::sophus_na::lie_types::core::NumericSqNa;
use crate::sophus_na::utils::skew;
use nalgebra::geometry::Rotation3;

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SO3 {
    pub data: na::geometry::Rotation3<f64>,
}

impl LieTypes for SO3 {
    const USIZE: usize = 3;
    type Ptcompositiontype = PtCompostitionSOM;
    type Compositiontype = MultCompositionM;
    type SqMatrixtype = NumericSqNa;
    type Xtype = SSMatrix<f64, 3>;
    type Thattype = SSMatrix<f64, 3>;
    type Ttype = na::SMatrix<f64, 3, 1>;

    type Pttype = na::SMatrix<f64, 3, 1>;
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;

    type Adjtype = na::SMatrix<f64, 3, 3>;
    type Appjtype = na::SMatrix<f64, 3, 3>;

    fn get_x(&self) -> Self::Xtype {
        *(self.data.clone()).matrix()
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[2], a[1], //
            a[2], 0.0, -a[0], //
            -a[1], a[0], 0.0, //
        )
    }

    fn vee(a: &Self::Thattype) -> Self::Ttype {
        Self::Ttype::new(a[(2, 1)], a[(0, 2)], a[(1, 0)])
    }

    // fn set(&mut self, a: &Self::Xtype) {
    //     self.data = na::geometry::Rotation3::<f64>::from_matrix(a);
    // }
    fn inverse(&self) -> Self {
        Self {
            data: self.data.inverse(),
        }
    }
    fn from_x(a: &Self::Xtype) -> Self {
        Self {
            data: na::geometry::Rotation3::<f64>::from_matrix(a),
        }
    }
    fn from_iterator(_a: &[f64]) -> Self {
        unimplemented!();
    }

    fn into_iterator(self) -> impl Iterator<Item = f64> {
        self.get_t().as_slice().to_vec().into_iter()
        //TODO
    }
}

impl SO3 {
    pub fn get_rotation(&self) -> na::SMatrix<f64, 3, 3> {
        self.get_x().fixed_view::<3, 3>(0, 0).into()
    }

    pub fn from_rpy(roll: f64, pitch: f64, yaw: f64) -> Self {
        let q = Rotation3::from_euler_angles(roll, pitch, yaw);
        Self { data: q }
    }
}

impl LieAdjointTrait for SO3 {
    fn adjoint_matrix(&self) -> <Self as LieTypes>::Adjtype {
        self.get_rotation()
    }
}

impl LieCommon for SO3 {
    fn Exp(xi: &na::Vector3<f64>) -> na::SMatrix<f64, 3, 3> {
        const EPS: f64 = 1e-6;
        let theta = xi.norm();

        let hat_xi = na::SMatrix::<f64, 3, 3>::new(
            0.0, -xi[2], xi[1], xi[2], 0.0, -xi[0], -xi[1], xi[0], 0.0,
        );

        let hat_xi_squared = hat_xi * hat_xi;

        // Threshold for near-zero rotation

        if theta < EPS {
            let term1 = 1.0 - theta.powi(2) / 6.0;
            let term2 = 0.5 - theta.powi(2) / 24.0;
            na::SMatrix::<f64, 3, 3>::identity() + hat_xi * term1 + hat_xi_squared * term2
        } else {
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();
            na::SMatrix::<f64, 3, 3>::identity()
                + hat_xi * (sin_theta / theta)
                + hat_xi_squared * ((1.0 - cos_theta) / theta.powi(2))
        }
    }

    fn Log(R: &na::SMatrix<f64, 3, 3>) -> na::Vector3<f64> {
        let trace = R.trace();

        // Thresholds for special cases
        const EPS_ZERO: f64 = 1e-6;
        const EPS_PI: f64 = 1e-6;

        // Case 1: Angle is close to zero
        if (trace - 3.0).abs() < EPS_ZERO {
            // Use Taylor expansion approximation
            let r_minus_rt = R - R.transpose();
            let xi_hat = 0.5 * r_minus_rt;
            na::Vector3::new(xi_hat[(2, 1)], xi_hat[(0, 2)], xi_hat[(1, 0)])
        }
        // Case 2: Angle is close to pi
        else if (trace + 1.0).abs() < EPS_PI {
            let theta = std::f64::consts::PI;

            // Find the component of the axis with the largest magnitude for numerical stability
            let mut u_vec = na::Vector3::zeros();
            let mut max_diag_idx = 0;
            let var_name = R[(1, 1)];
            if var_name > R[(0, 0)] {
                max_diag_idx = 1;
            }
            if R[(2, 2)] > R[(max_diag_idx, max_diag_idx)] {
                max_diag_idx = 2;
            }

            u_vec[max_diag_idx] = ((R[(max_diag_idx, max_diag_idx)] + 1.0) / 2.0).sqrt();

            // Determine the signs of the other components
            let i = max_diag_idx;
            let j = (max_diag_idx + 1) % 3;
            let k = (max_diag_idx + 2) % 3;

            let u_i_u_j = (R[(i, j)] + R[(j, i)]) / 2.0;
            let u_i_u_k = (R[(i, k)] + R[(k, i)]) / 2.0;

            u_vec[j] = u_i_u_j / u_vec[i];
            u_vec[k] = u_i_u_k / u_vec[i];

            theta * u_vec
        }
        // Case 3: General case
        else {
            let theta = ((trace - 1.0) / 2.0).acos();
            let r_minus_rt = R - R.transpose();
            let xi_hat = theta / (2.0 * theta.sin()) * r_minus_rt;
            na::Vector3::new(xi_hat[(2, 1)], xi_hat[(0, 2)], xi_hat[(1, 0)])
        }
    }
}

impl LieJacobianTrait for SO3 {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        //
        // Implemented from eq 140 in "AmicroLieTheory"
        //

        -self.get_rotation()
    }

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype {
        //
        // Implemented from eq 150 in "amicrolietheory"
        //

        let vx = skew(p);
        let R = self.get_rotation();
        -R * vx
    }

    // fn app_jacobian_wrt_p(&self) -> <Self as LieTypes>::Appjtype{
    //     self.get_rotation()
    // }

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        //
        // Implemented from eq 141 in "AmicroLieTheory"
        //

        self.get_rotation().transpose()
    }

    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        //
        // Implemented from eq 147l in "AmicroLieTheory"
        //

        self.left_jacobian().transpose()
    }

    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        //
        // Implemented from eq 145 in "AmicroLieTheory"
        //

        let I = na::SMatrix::<f64, 3, 3>::identity();
        let thetas: na::SMatrix<f64, 3, 1> = self.get_t();
        let theta = thetas.norm();
        let th_skew = skew(&thetas);

        if theta < 1e-6 {
            I + 0.5 * th_skew
        } else {
            I //  Arg1
            + (1.0 - f64::cos(theta)) / theta.powi(2) * th_skew // arg2
            + ((theta - f64::sin(theta)) / theta.powi(3)) * th_skew * th_skew
        }
    }

    fn left_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO
        // There is no closed option on AmicroLieTheory, this will do for now
        self.left_jacobian()
            .try_inverse()
            .expect("inversion failed")
    }

    fn right_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO
        // There is no closed option on AmicroLieTheory, this will do for now
        self.right_jacobian()
            .try_inverse()
            .expect("inversion failed")
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    // use crate::sophus_na::utils::eq;

    // use crate::assert_matrices_approx_eq;
    use crate::assert_no_nan;
    #[test]
    fn no_nans() {
        let X = SO3::from_rpy(1.0, 1.0, 1.0);

        assert_no_nan!(X.get_x());
        assert_no_nan!(X.left_jacobian());
        assert_no_nan!(X.left_jacobian_inv());
        assert_no_nan!(X.right_jacobian());
        assert_no_nan!(X.right_jacobian_inv());
        assert_no_nan!(X.adjoint_matrix());

        let X = SO3::from_rpy(0.0, 0.0, 0.0);

        assert_no_nan!(X.get_x());
        assert_no_nan!(X.left_jacobian());
        assert_no_nan!(X.left_jacobian_inv());
        assert_no_nan!(X.right_jacobian());
        assert_no_nan!(X.right_jacobian_inv());
        assert_no_nan!(X.adjoint_matrix());
    }
    use nalgebra as na;
    use std::fs::File;
    use std::io::{self, BufRead, BufReader};

    fn read_csv_to_matrices(
        filename: &str,
    ) -> Vec<(na::SMatrix<f64, 3, 1>, na::SMatrix<f64, 3, 3>)> {
        let file = File::open(filename).unwrap();
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let mut result = Vec::new();

        while let Some(Ok(vec_line)) = lines.next() {
            if vec_line.trim_start().starts_with("//") {
                continue;
            }
            let vec_values: Vec<f64> = vec_line
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(vec_values.len(), 3);
            let vec = na::SMatrix::<f64, 3, 1>::from_row_slice(&vec_values);

            let mat_line = lines.next().unwrap().unwrap();
            let mat_values: Vec<f64> = mat_line
                .split(',')
                .map(|s| s.parse::<f64>().unwrap())
                .collect();
            assert_eq!(mat_values.len(), 9);
            let mat = na::SMatrix::<f64, 3, 3>::from_row_slice(&mat_values);

            result.push((vec, mat));
        }

        result
    }

    use crate::assert_matrices_approx_eq;
    #[test]
    fn test_right_jacobians() {
        let matrices =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_so3/right_jacobians.csv");
        println!("right_jacobians.csv: {} tau-matrix pairs", matrices.len());
    }

    #[test]
    fn test_right_jacobians_inv() {
        let data =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_so3/right_jacobians_inv.csv");

        for e in data {
            let m = SO3::from_x(&SO3::Exp(&e.0)).right_jacobian_inv();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_left_jacobians_reg() {
        let data = read_csv_to_matrices("./src/sophus_na/lie_types/data_so3/left_jacobians.csv");
        for e in data {
            println!("{}", e.0);
            let m = SO3::from_x(&SO3::Exp(&e.0)).left_jacobian();
            let rt = SO3::from_x(&SO3::Exp(&e.0)).get_t();
            println!("{}", rt);
            // assert_matrices_approx_eq!(rt, e.0, 1e-6);
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_left_jacobians_inv() {
        let data =
            read_csv_to_matrices("./src/sophus_na/lie_types/data_so3/left_jacobians_inv.csv");
        for e in data {
            let m = SO3::from_x(&SO3::Exp(&e.0)).left_jacobian_inv();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }

    #[test]
    fn test_adjoints() {
        let data = read_csv_to_matrices("./src/sophus_na/lie_types/data_so3/adjoints.csv");
        for e in data {
            let m = SO3::from_x(&SO3::Exp(&e.0)).adjoint_matrix();
            assert_matrices_approx_eq!(m, e.1, 1e-6);
        }
    }
    // #[test]
    // fn veehat() {
    //     let mut X = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //     assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
    //     X.data = [0.0, 0.0, 2.0].into();
    //     assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
    //
    //     X.data = [0.0, 1.0, 2.0].into();
    //     assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
    //
    //     X.data = [1.0, 2.1, 2.0].into();
    //     assert_eq!(X.data, SO3::vee(&SO3::hat(&X.data)));
    // }
    // #[test]
    // fn pmlr() {
    //     let X = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //
    //     let Y = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //
    //     let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());
    //     let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());
    //
    //     let Y2 = SO3::right_plus(&X.get_x(), &tau_x);
    //     let Y3 = SO3::left_plus(&tau_eps, &X.get_x());
    //
    //     assert!(eq(Y2, Y.get_x(), 1e-6));
    //     assert!(eq(Y3, Y.get_x(), 1e-6));
    // }
    //
    // #[test]
    // fn logexp_test() {
    //     let mut X = SO3 {
    //         data: [1.0, 1.0, 2.0].into(),
    //     };
    //     println!("{}", X.data);
    //     println!("{}", SO3::Log(&SO3::Exp(&X.get_t())));
    //
    //     assert!(eq(X.get_t(), SO3::Log(&SO3::Exp(&X.get_t())), 1e-6));
    //
    //     X.data = [1.0, 2.0, 2.0].into();
    //     assert!(eq(X.get_t(), SO3::Log(&SO3::Exp(&X.get_t())), 1e-6));
    // }
    //
    // #[test]
    // fn adjtest() {
    //     let X = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //
    //     let Y = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //
    //     let adj = X.adjoint_matrix();
    //
    //     let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());
    //     let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());
    //
    //     let tau_eps2 = adj.transpose() * tau_x;
    //
    //     assert!(eq(tau_eps2, tau_eps, 1e6));
    // }
    //
    // #[test]
    // fn sanitycheck() {
    //     let X = SO3 {
    //         data: [1.0, 2.0, 3.0].into(),
    //     };
    //
    //     let _XporXinv = X.get_x() * X.get_x().inv();
    //
    //     let Y = SO3 {
    //         data: [0.0, 0.0, 2.0].into(),
    //     };
    //
    //     let adj = X.adjoint_matrix();
    //
    //     let tau_eps = SO3::left_minus(&Y.get_x(), &X.get_x());
    //     let tau_x = SO3::right_minus(&Y.get_x(), &X.get_x());
    //
    //     let tau_eps2 = adj.transpose() * tau_x;
    //
    //     assert!(eq(tau_eps2, tau_eps, 1e6));
    // }
}
