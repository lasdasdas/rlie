#![allow(dead_code)]
#![allow(non_snake_case)]

extern crate nalgebra;
use crate::nalgebra_lie::lie::SSMatrix;
use crate::sophus::sophus_base::*;
use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::lie_types::core::*;
use nalgebra as na;
use nalgebra::geometry::*;
use std::f64::consts::PI as pi;
use std::ops::Mul;

/// A Special Euclidean element: SE2
///
/// This is a 2D rigid motion element, which consists of a translation in 2D space
/// and a rotation around the origin.
/// SE2 as a set, together with group action $\cdot$, here **multiplication** (eq. 6, eq. 7)
/// forms a Lie group. A group $\mathbf{G}$ is a set with a
/// composition operation $\circ$ that fullfills 4 group axioms:
/// Closure, Identity, Inverse, and Associativity (eq. 1, eq. 2, eq. 3, eq. 4).
///
/// # References
///
/// * [A micro Lie theory for state estimation in robotics](https://arxiv.org/pdf/1812.01537):
/// p. 4, table I, row 4
///
/// # Examples
///
/// ```
/// use rophus::SE2;
/// // Create an instance of SE2; a point in manifold with
/// // x and y at 1.0 and 2.0; theta rotated by 3.0
/// let point = SE2::from_xytheta(1.0, 2.0, 3.0);
/// let operation = SE2::from_xytheta(2.0, 2.0, 0.0);
/// let operation2 = SE2::from_xytheta(1.0, 3.0, 4.0);
/// let identity = SE2::from_xytheta(0.0, 0.0, 0.0);
/// let inverse_operation = SE2::from_xytheta(-2.0, -2.0, 0.0);
///
/// // Tests group axiom from eq.1: Closure
/// // Two samples from set G, here point and operation
/// // result in a new point that lies also in G
/// let point2 = point * operation;
/// assert!(point2.data.translation.x.abs() > point.data.translation.x.abs());
///
/// // Tests group axiom from eq.2: Identity
/// let identity_point = point.data * identity.data;
/// assert_eq!(identity_point, point.data);
///
/// // Tests group axiom from eq.3: Inverse
/// let inverse = operation * inverse_operation;
/// assert_eq!(inverse.data, identity.data);
///
/// // Tests group axiom from eq.4: Associativity
/// let point3 = (point * operation) * operation2;
/// let point4 = point * (operation * operation2);
/// assert!(point3.data.translation.x - point4.data.translation.x < 1e-5);
/// ```

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE2 {
    /// The data of the SE2 element, which spans out on a 2D plane
    /// and consists of a translation and a rotation
    /// therefore $dim=3$ and size is 3x3=9
    pub data: na::geometry::Isometry2<f64>,
}

impl SE2 {
    /// Returns SE2 element's rotation $\theta$ in form of a 2x2 rotation matrix
    pub fn get_rotation(&self) -> na::SMatrix<f64, 2, 2> {
        self.get_x().fixed_view::<2, 2>(0, 0).into()
    }

    /// Returns SE2 element's translation $x$ and $y$ in form of a 2x1 vector
    pub fn get_translation(&self) -> na::SVector<f64, 2> {
        self.get_x().fixed_view::<2, 1>(0, 2).into()
    }

    /// Initializes a SE2 element with translation $x$ and $y$ and rotation $\theta$
    pub fn from_xytheta(x: f64, y: f64, theta: f64) -> SE2 {
        let q = UnitComplex::new(theta);
        let t = Translation2::new(x, y);
        SE2 {
            data: Isometry2::from_parts(t, q),
        }
    }

    /// Implemented $\mathbb{J_r}$ from eq.163 in [A micro Lie theory for state estimation in robotics](https://arxiv.org/pdf/1812.01537)
    /// Returns a 3x3 matrix that represents the left Jacobian
    fn right_jacobian_internal(p1: f64, p2: f64, theta: f64) -> <Self as LieTypes>::Adjtype {
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        // Differentiate between very small rotations theta and larger ones to avoid
        // numerical instability
        if theta.abs() < <SE2 as LieTypes>::EPS {
            // L'Hopital's rule for very small rotations
            // Until 3rd order Taylor expansion
            <Self as LieTypes>::Adjtype::new(
                1.0,
                0.0,
                -p2 / 2.0 + p1 * theta / 6.0,
                0.0, //-theta / 2.0,
                1.0, // 1.0 - theta * theta / 6.0,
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

    /// Implemented $\mathbb{J_l}$ from eq.164 in [A micro Lie theory for state estimation in robotics](https://arxiv.org/pdf/1812.01537)
    /// Returns a 3x3 matrix that represents the left Jacobian
    fn left_jacobian_internal(p1: f64, p2: f64, theta: f64) -> <Self as LieTypes>::Adjtype {
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();

        // Differentiate between very small rotations theta and larger ones
        // to avoid numerical instability.
        // This refers to eq.40
        if theta.abs() < <SE2 as LieTypes>::EPS {
            // Taylor expansion for very small rotations and L'Hopital's rule
            // Until maximum 3rd order Taylor expansion, to smooth a bit
            <Self as LieTypes>::Adjtype::new(
                1.0 - theta * theta / 6.0,
                -theta / 2.0,
                (p2 / 2.0) + p1 * (theta / 6.0),
                -theta / 2.0,
                1.0 - theta * theta / 6.0,
                -(p1 / 2.0) + p2 * (theta / 6.0),
                0.0,
                0.0,
                1.0,
            )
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

/// Multiplication for SE2 elements
impl Mul for SE2 {
    type Output = Self;

    fn mul(self, right_hand_elem: Self) -> Self {
        let result = self.data * right_hand_elem.data;
        Self::from_x(&result.to_matrix())
    }
}

/// Implements Lie Algebra traits for SE2
impl LieTypes for SE2 {
    /// SE2 dimension is 3; p. 4, Table I, row 4, column 4 (dim)
    const USIZE: usize = 3;

    /// SE2 set element is a quadratic 3x3 matrix from p. 4, table I, row 4, column 5
    type Xtype = SSMatrix<f64, 3>;

    /// SE2 set element's Lie algebra is a 3x3 vector with skew-symmetric matrix element from p.4, table I, row 4, column 7
    type Thattype = SSMatrix<f64, 3>;

    /// SE2 set element's Lie algebra abstraction as a vector is a 3x1 vector from p.4, table I, row 4, column 8
    type Ttype = na::SMatrix<f64, 3, 1>;

    // TODO: Describe those parameters
    type Ptcompositiontype = PtCompostitionSOM;
    type Compositiontype = MultCompositionM;
    type SqMatrixtype = NumericSqNa;
    type Pttype = na::SMatrix<f64, 3, 1>; // Point 2x1 x,y und 1.0 ex.: {2.1, -0.14, 1.0}
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<3>, na::VecStorage<f64, na::Dyn, na::Const<3>>>;
    type Adjtype = na::SMatrix<f64, 3, 3>; // tau x tau
    type Appjtype = na::SMatrix<f64, 2, 4>; // TODO: ??

    /// Initializes a SE2 element from an Xtype (3x3 matrix) element
    /// with R rotation matrix and t translation vector
    fn from_x(a: &Self::Xtype) -> Self {
        let r = UnitComplex::from_matrix(&a.fixed_view::<2, 2>(0, 0).into());
        let t = Translation2::new(a[(0, 2)], a[(1, 2)]);
        SE2 {
            data: Isometry2::from_parts(t, r),
        }
    }

    /// Creates a SE2 element from a vector of 3 elements
    /// with x, y translation and theta rotation
    fn from_iterator(a: &[f64]) -> Self {
        if a.len() < Self::USIZE {
            panic!(
                "Not enough arguments. Expected {} but got {}",
                Self::USIZE,
                a.len()
            );
        }
        let t = Translation2::new(a[0], a[1]);
        let r = UnitComplex::new(a[2]);

        SE2 {
            data: Isometry2::from_parts(t, r),
        }
    }

    /// Modifies SE2 set element with a quadratic 3x3 matrix
    fn set(&mut self, a: &Self::Xtype) {
        assert!(
            a[(2, 0)] == 0.0,
            "Expected 0.0 for (2, 0) matrix element, got {}",
            a[(2, 0)]
        );
        assert!(
            a[(2, 1)] == 0.0,
            "Expected 0.0 for (2, 1) matrix element, got {}",
            a[(2, 1)]
        );
        assert!(
            a[(2, 2)] == 1.0,
            "Expected 1.0 for (2, 2) matrix element, got {}",
            a[(2, 2)]
        );

        self.data = Self::from_x(a).data;
    }

    /// Returns a SE2 set's element as a 3x3 matrix
    /// with R rotation matrix and t translation vector
    fn get_x(&self) -> Self::Xtype {
        self.data.to_matrix()
    }

    /// Returns the 3x3 vector with 2x2 skew-symmetric matrix
    /// and translation vector t from p. 4, table I, row 4, column 7; eq.10
    /// The hat operator is a linear map from the
    /// euclidean space $\mathbb{R}^3$ to the manifold space $\mathfrak{se}(2)$
    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0, -a[2], a[0], //
            a[2], 0.0, a[1], //
            0.0, 0.0, 0.0,
        )
    }

    // Return a 3x1 vector with translation vector t and rotation angle theta
    // as the euclidean tangent vector from p.4, table I, row 4, column 8; eq.11
    fn vee(a: &Self::Thattype) -> Self::Ttype {
        Self::Ttype::new(a[(0, 2)], a[(1, 2)], a[(1, 0)])
    }

    // SE2 as a set element's inverse has to be part of set (eq. 3)
    fn inverse(&self) -> Self {
        Self {
            data: self.data.inverse(),
        }
    }

    // impl Iterator< Item = f64>
    fn into_iterator(self) -> impl Iterator<Item = f64> {
        unimplemented!();
        let theta = self.data.rotation.angle();
        let t = self.data.translation.vector;
        [t[0], t[1], theta].into_iter()
    }
}

/// Implements common traits for SE2
// TODO: Implement Exp and Log functions
impl LieCommon for SE2 {
    // fn Exp(in_: &Self::Ttype) -> Self::Xtype {
    //     let theta = in_[2];
    //     let rho = na::SMatrix::<f64, 2, 1>::new(in_[0], in_[1]);
    //
    //     // let I = na::SMatrix::<f64, 2, 2>::identity();
    //     // let one_skew = na::SMatrix::<f64, 2, 2>::new(0.0, -1.0, 1.0, 0.0);
    //     //
    //     // let V = if theta.abs() < <SE2 as LieTypes>::EPS {
    //     //     I
    //     // } else {
    //     //     (theta.sin() / theta) * I + ((1.0 - theta.cos()) / theta) * one_skew
    //     // };
    //     //
    //     // let V_rho = V * rho;
    //     //
    //     // #[rustfmt::skip]
    //     // let ret = <Self as LieTypes>::Xtype::new(
    //     //     theta.cos(),-theta.sin(), V_rho[0], //
    //     //     theta.sin(),theta.cos(), V_rho[1], //
    //     //     0.0, 0.0,1.0,
    //     // );
    //     #[rustfmt::skip]
    //     let ret = <Self as LieTypes>::Xtype::new(
    //         theta.cos(),-theta.sin(), in_[0], //
    //         theta.sin(),theta.cos(), in_[1], //
    //         0.0, 0.0,1.0,
    //     );
    //     ret
    // }
    //
    // fn Log(in_: &Self::Xtype) -> Self::Ttype {
    //     let theta = f64::atan2(in_[(1, 0)], in_[(0, 0)]);
    //
    //     <Self as LieTypes>::Ttype::new(in_[(0, 2)], in_[(1, 2)], theta)
    //     // let t = na::SMatrix::<f64, 2, 1>::new(in_[(0, 2)], in_[(1, 2)]);
    //     // let I = na::SMatrix::<f64, 2, 2>::identity();
    //     // let one_skew = na::SMatrix::<f64, 2, 2>::new(0.0, -1.0, 1.0, 0.0);
    //     //
    //     // let V = if theta.abs() < <SE2 as LieTypes>::EPS {
    //     //     I
    //     // } else {
    //     //     (theta.sin() / theta) * I + ((1.0 - theta.cos()) / theta) * one_skew
    //     // };
    //     // let Vinv = V.try_inverse().unwrap();
    //     //
    //     // let mut ret = <Self as LieTypes>::Ttype::zeros();
    //     // let Vinvt = Vinv * t;
    //
    //     // ret[0] = Vinvt[0];
    //     // ret[1] = Vinvt[1];
    //     // ret[2] = theta;
    //     // ret
    // }
    fn delta_update(&mut self, d: &Self::Ttype) {
        let approx_delta = Self::Thattype::identity() + Self::hat(d);
        let a = (self.get_x() * approx_delta);
        self.set(&a);
    }
}

/// Implements adjoint traits for SE2
impl LieAdjointTrait for SE2 {
    /// Implements eq.30, the adjoint matrix maps within the euclidean space
    /// from the local frame tau_x to the origin frame tau_epsilon.
    /// This returns a 3x3 matrix
    fn adjoint_matrix(&self) -> <Self as LieTypes>::Adjtype {
        let R = self.get_rotation();
        let t = self.get_translation();

        let mut ret = <Self as LieTypes>::Adjtype::zeros();

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&R);

        ret[(0, 2)] = t[1];
        ret[(1, 2)] = -t[0];

        ret[(2, 2)] = 1.0;
        ret
    }
}
/// Implements Jacobian traits for SE2
impl LieJacobianTrait for SE2 {
    fn inv_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        unimplemented!()
    }

    fn app_jacobian(&self, _p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype {
        unimplemented!()
    }

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        unimplemented!();
    }

    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq.163 in "amicrolietheory"
        let x = self.get_t();
        SE2::right_jacobian_internal(x[0], x[1], x[2])
    }

    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype {
        // Implemented from eq.164 in "amicrolietheory"
        let x = self.get_t();
        SE2::left_jacobian_internal(x[0], x[1], x[2])
    }

    fn right_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO: There is no closed option on AmicroLieTheory, this will do for now
        self.right_jacobian()
            .try_inverse()
            .expect("inversion failed")
    }

    fn left_jacobian_inv(&self) -> <Self as LieTypes>::Adjtype {
        // TODO: There is no closed option on AmicroLieTheory, this will do for now
        self.left_jacobian()
            .try_inverse()
            .expect("inversion failed")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assert_matrices_approx_eq;
    use crate::assert_no_nan;

    use regex::Regex;
    use std::str::FromStr;

    pub fn np_to_na<const R: usize, const C: usize>(input: &str) -> na::SMatrix<f64, R, C> {
        let clean_re = Regex::new(r"[\[\],]").unwrap();
        let number_re = Regex::new(r"[-+]?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?").unwrap();

        let joined_input = input.replace(['\n', '\r'], " ");
        let cleaned_joined_input = clean_re.replace_all(&joined_input, "").to_string();

        let iter = number_re
            .find_iter(&cleaned_joined_input)
            .map(|m| f64::from_str(m.as_str()).unwrap());

        na::SMatrix::<f64, C, R>::from_iterator_generic(na::Const::<C>, na::Const::<R>, iter)
            .transpose()
    }

    #[test]
    fn se2_structure_test() {
        // Create an instance of SE2; a point in manifold
        // x and y at 1.0; theta rotated by 0.0
        let x = SE2::from_xytheta(1.0, 1.0, 0.0);

        // Test structure of data array of type Thattype
        assert_eq!(x.get_t()[0], 1.0);
    }

    #[test]
    #[should_panic]
    fn set_test() {
        let mut init = SE2::from_iterator(&[1.0, 1.0, 1.0]);
        let x = SSMatrix::<f64, 3>::new(1.0, 1.1, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9);

        // Expects error when initializing SE2 element with such a matrix
        init.set(&x);
    }

    #[test]
    fn inverse_test() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let x = SE2::from_xytheta(2.0, 3.0, 0.3);
        let x_inverse = SE2::inverse(&x);

        // Expected output is the SE2 identity element
        let identity = SE2::from_xytheta(0.0, 0.0, 0.0);
        let test_identity: Isometry2<f64> = x.data * x_inverse.data;

        assert_matrices_approx_eq!(identity.data.to_matrix(), test_identity.to_matrix(), 1e-5);
    }

    #[test]
    fn se2_rotation_test() {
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
    fn se2_veehat_test() {
        let x = SE2::from_xytheta(1.0, 1.0, 0.0);

        // eq.10, linear mapping from euclidean space R^2 to manifold space m
        let x_hat = SE2::hat(&x.get_t());
        // eq.11, linear mapping from manifold space m to euclidean space R^2
        let x_vee = SE2::vee(&x_hat);

        // Expects the serial application of hat and vee
        // to be equal to original input data
        println!("{}", x.get_t());
        println!("{x_vee}");

        let tau1 = x.get_t();
        let tau2 = SE2::vee(&SE2::hat(&tau1));
        assert_matrices_approx_eq!(tau1, tau2, 1e-5);
    }

    #[test]
    fn se2_hat_test() {
        let X = SE2::from_xytheta(1.0, 1.0, 0.0);

        let x_hat = SE2::hat(&X.get_t());
        assert_eq!(x_hat[(2, 2)], 0.0); // always 0
        assert_eq!(x_hat[(2, 1)], 0.0); // always 0
        assert_eq!(x_hat[(0, 0)], 0.0); // angle theta is 0
        assert_eq!(x_hat[(0, 1)], 0.0); // angle theta is 0
        assert_eq!(x_hat[(1, 0)], 0.0); // angle theta is 0
        assert_eq!(x_hat[(1, 1)], 0.0); // angle theta is 0
    }

    #[test]
    fn left_jacobian_internal_test() {
        const EPSILON: f64 = 1e-4; // 1e-9;
        let jacobian_l = SE2::left_jacobian_internal(1.0, 1.0, pi / 2.0);
        let jacobian_l_small = SE2::left_jacobian_internal(1.0, 2.0, EPSILON);

        // This assertions refers to eq.164
        assert_eq!(jacobian_l[(0, 0)], 2.0 / pi); // sin(pi/2) = 1
        assert!(jacobian_l[(0, 1)] - 0.0 < EPSILON); // cos(pi/2) = 0
        assert_eq!(jacobian_l[(0, 2)], (2.0 / pi)); // ((pi/2) + 1 - 1 - 0)/(pi/2)^2 = 2/pi

        assert!(jacobian_l[(1, 0)] - 2.0 / pi < EPSILON); // 1 - cos(pi/2) = 1
        assert!(jacobian_l[(1, 1)] - 2.0 / pi < EPSILON); // sin(pi/2) = 1
        assert_eq!(jacobian_l[(1, 2)], (2.0 / pi) - (8.0 / (pi * pi))); // -1 + pi/2 + cos(pi/2) - sin(pi/2) = -2 + pi/2

        // The last row vector is always [0, 0, 1]
        assert_eq!(jacobian_l[(2, 0)], 0.0);
        assert_eq!(jacobian_l[(2, 1)], 0.0);
        assert_eq!(jacobian_l[(2, 2)], 1.0);

        // Check if the left Jacobian for very small rotations approximates the Taylor expansion
        assert!(1.0 - jacobian_l_small[(0, 0)] < EPSILON);
        assert!(jacobian_l_small[(0, 1)] - (EPSILON / 2.0) < EPSILON);
        assert!(jacobian_l_small[(0, 2)] - ((2.0 / 2.0) + 1.0 * (EPSILON / 6.0)) < EPSILON);
    }

    #[test]
    fn right_jacobian_internal_test() {
        let jacobian_r = SE2::right_jacobian_internal(1.0, 1.0, pi / 2.0);

        // This assertions refers to eq.163
        assert_eq!(jacobian_r[(0, 0)], 2.0 / pi); // sin(pi/2) = 1
        assert!(jacobian_r[(0, 1)] - 2.0 / pi < 1e-9); // 1 - cos(pi/2) = 1
        assert_eq!(jacobian_r[(0, 2)], (2.0 / pi) - (8.0 / (pi * pi))); // ((pi/2) - 1 + 0 -1)/(pi/2)^2

        assert!(jacobian_r[(1, 0)] - 0.0 < 1e-9); // cos(pi/2) = 0
        assert!(jacobian_r[(1, 1)] - 2.0 / pi < 1e-9); // sin(pi/2) = 1
        assert_eq!(jacobian_r[(1, 2)], 2.0 / pi); // 1 + pi/2 - 0 - 1 = pi/2

        // The last row vector is always [0, 0, 1]
        assert_eq!(jacobian_r[(2, 0)], 0.0); // always 0
        assert_eq!(jacobian_r[(2, 1)], 0.0); // always 0
        assert_eq!(jacobian_r[(2, 2)], 1.0); // always 1
    }

    #[test]
    fn right_jacobian_test() {
        let x = SE2::from_xytheta(1.0, 1.0, pi / 2.0);
        let x_adj = x.right_jacobian();

        assert_eq!(x_adj[(2, 0)], 0.0); // always 0
        assert_eq!(x_adj[(2, 1)], 0.0); // always 0
        assert_eq!(x_adj[(2, 2)], 1.0); // always 1
    }

    #[test]
    fn left_jacobian_test() {
        let x = SE2::from_xytheta(1.0, 1.0, pi / 2.0);
        let x_adj = x.left_jacobian();

        assert_eq!(x_adj[(2, 0)], 0.0); // always 0
        assert_eq!(x_adj[(2, 1)], 0.0); // always 0
        assert_eq!(x_adj[(2, 2)], 1.0); // always 1
    }

    #[test]
    fn right_jacobian_inv_test() {
        let x = SE2::from_xytheta(1.4, 1.2, 5.3);
        let jacobian_inv = x.right_jacobian_inv();
        let jacobian = x.right_jacobian();

        // The right jacobian inverse is the inverse of the right jacobian
        assert_matrices_approx_eq!(
            jacobian_inv * jacobian,
            na::SMatrix::<f64, 3, 3>::identity(),
            1e-5
        );
    }

    #[test]
    fn left_jacobian_inv_test() {
        let x = SE2::from_xytheta(67.0, 5.78, 78.9);
        let jacobian_inv = x.left_jacobian_inv();
        let jacobian = x.left_jacobian();

        // The right jacobian inverse is the inverse of the right jacobian
        assert_matrices_approx_eq!(
            jacobian_inv * jacobian,
            na::SMatrix::<f64, 3, 3>::identity(),
            1e-5
        );
    }

    #[test]
    fn se2_exp_log_test() {
        // let X = SE2::from_xytheta(1.0, 1.0, 2.0);
        // let tau1 = X.get_t();
        // let tau2 = SE2::Log(&SE2::Exp(&tau1));
        // assert_matrices_approx_eq!(tau1, tau2, 1e-5);

        let tau1 = <SE2 as LieTypes>::Ttype::new(2.0, 1.1, 1.0);
        println!("tau1{tau1}");
        let tau2 = SE2::Log(&SE2::Exp(&tau1));
        println!("tau2{tau2}");
        assert_matrices_approx_eq!(tau1, tau2, 1e-5);
    }

    #[test]
    fn jacobians_nan_test() {
        let X = SE2::from_xytheta(0.0, 0.0, 0.0);
        assert_no_nan!(X.right_jacobian());
        assert_no_nan!(X.left_jacobian());
        assert_no_nan!(X.right_jacobian_inv());
        assert_no_nan!(X.left_jacobian_inv());
    }

    // #[test]
    // fn adj_test() {
    //     let X = SE2::from_xytheta(1.0, 1.0, 0.0);
    //     let adj1 = <SE2 as LieAdjointTrait>::adjoint_matrix(&X);
    // }

    // TODO: Check this test
    #[test]
    fn se2_adj_test() {
        let X = SE2::from_x(&SE2::Exp(&<SE2 as LieTypes>::Ttype::new(1.0, 1.0, 1.0)));

        println!("x{}", X.get_x());
        println!("adj{}", X.adjoint_matrix());

        println!("rj{}", X.right_jacobian());
        println!("lj{}", X.left_jacobian());
        println!("rji{}", X.right_jacobian_inv());
        println!("lji{}", X.left_jacobian_inv());
    }

    #[test]
    fn adjoint_matrix_test() {
        let X = SE2::from_xytheta(1.2, 1.3, 1.4);
        let adj = X.adjoint_matrix();

        // Check if the adjoint matrix is a 3x3 matrix, derived with eq.154
        assert_eq!(adj.nrows(), 3);
        assert_eq!(adj.ncols(), 3);

        // Check if the adjoint matrix has the expected properties
        // assert_eq!(adj[(0, 0)], X.get_rotation()[(0, 0)]);
        // assert_eq!(adj[(1, 1)], X.get_rotation()[(1, 1)]);
    }

    #[test]
    fn jacobian_properties() {
        let X = SE2::from_xytheta(1.0, 1.0, 1.0);
        let adj = X.adjoint_matrix();

        let lj = X.left_jacobian();
        let lji = X.left_jacobian_inv();
        assert_matrices_approx_eq!(lj.try_inverse().unwrap(), lji, 1e-5);

        let rj = X.right_jacobian();
        let rji = X.right_jacobian_inv();
        println!("{rji}");
        println!("{}", rj.try_inverse().unwrap());

        assert_matrices_approx_eq!(rj.try_inverse().unwrap(), rji, 1e-5);
        println!("{adj}");
        println!("{}", lj * rji);
        assert_matrices_approx_eq!(adj, lj * rji, 1e-5);

        //assert_matrices_approx_eq!(lji * adj, rj, 1e-5);
    }

    #[test]
    fn jacobian_boundaries() {
        let local_eps = 1e-3;
        let t_out = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, <SE2 as LieTypes>::EPS * 1.01);
        let se2_out = SE2::from_x(&SE2::Exp(&t_out));

        let t_in = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, <SE2 as LieTypes>::EPS * 0.99);
        let se2_in = SE2::from_x(&SE2::Exp(&t_in));

        assert_matrices_approx_eq!(se2_out.left_jacobian(), se2_in.left_jacobian(), local_eps);
        assert_matrices_approx_eq!(se2_out.right_jacobian(), se2_in.right_jacobian(), local_eps);
        assert_matrices_approx_eq!(
            se2_out.left_jacobian_inv(),
            se2_in.left_jacobian_inv(),
            local_eps
        );
        assert_matrices_approx_eq!(
            se2_out.right_jacobian_inv(),
            se2_in.right_jacobian_inv(),
            local_eps
        );

        let local_eps = 1e-3;
        let t_out = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, -<SE2 as LieTypes>::EPS * 1.01);
        let se2_out = SE2::from_x(&SE2::Exp(&t_out));

        let t_in = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, -<SE2 as LieTypes>::EPS * 0.99);
        let se2_in = SE2::from_x(&SE2::Exp(&t_in));

        assert_matrices_approx_eq!(se2_out.left_jacobian(), se2_in.left_jacobian(), local_eps);
        assert_matrices_approx_eq!(se2_out.right_jacobian(), se2_in.right_jacobian(), local_eps);
        assert_matrices_approx_eq!(
            se2_out.left_jacobian_inv(),
            se2_in.left_jacobian_inv(),
            local_eps
        );
        assert_matrices_approx_eq!(
            se2_out.right_jacobian_inv(),
            se2_in.right_jacobian_inv(),
            local_eps
        );
    }
    #[test]
    fn cmp_pymlg1() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let t = <SE2 as LieTypes>::Ttype::new(1.0, 2.0, 0.1);
        let x = SE2::from_x(&SE2::Exp(&t));
        //exp
        let exp_test = np_to_na::<3, 3>(
            " 
            [[ 0.995004165278 -0.099833416647  0.898417472029]
            [ 0.099833416647  0.995004165278  2.046626680156]
            [ 0.              0.              1.            ]] ",
        );
        //ljac
        let test_lj = np_to_na::<3, 3>(
            " 
            [[ 0.998334166468 -0.04995834722   1.015825279712]
            [ 0.04995834722   0.998334166468 -0.466266801563]
            [ 0.              0.              1.            ]] ",
        );
        //rjac
        let test_rj = np_to_na::<3, 3>(
            " 
            [[ 0.998334166468  0.04995834722  -0.982508609078]
            [-0.04995834722   0.998334166468  0.532900142832]
            [ 0.              0.              1.            ]] ",
        );
        //lji
        let test_lji = np_to_na::<3, 3>(
            " 
            [[ 9.991665277447e-01  5.000000000000e-02 -9.916652774470e-01]
            [-5.000000000000e-02  9.991665277447e-01  5.166694451060e-01]
            [ 1.092927146822e-16  0.000000000000e+00  1.000000000000e+00]] ",
        );
        //rji
        let test_rji = np_to_na::<3, 3>(
            " 
            [[ 0.999166527745 -0.05            1.008334722553]
            [ 0.05            0.999166527745 -0.483330554894]
            [ 0.              0.              1.            ]] ",
        );
        //adj
        let test_adj = np_to_na::<3, 3>(
            " 
                [[ 0.995004165278 -0.099833416647  2.046626680156]
                [ 0.099833416647  0.995004165278 -0.898417472029]
                [ 0.              0.              1.            ]] ",
        );

        assert_matrices_approx_eq!(x.get_t(), t, 1e-5);
        assert_matrices_approx_eq!(x.get_x(), exp_test, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian(), test_lj, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian(), test_rj, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian_inv(), test_lji, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian_inv(), test_rji, 1e-5);
        assert_matrices_approx_eq!(x.adjoint_matrix(), test_adj, 1e-5);
    }

    #[test]
    fn cmp_pymlg2() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let t = <SE2 as LieTypes>::Ttype::new(0.0, 0.0, 0.0);
        let x = SE2::from_x(&SE2::Exp(&t));
        //exp
        let exp_test = np_to_na::<3, 3>(
            " 
            [[ 1. -0.  0.]
            [ 0.  1.  0.]
            [ 0.  0.  1.]] ",
        );
        //ljac
        let test_lj = np_to_na::<3, 3>(
            " 
            [[ 1. -0.  0.]
            [ 0.  1.  0.]
            [ 0.  0.  1.]] ",
        );
        //rjac
        let test_rj = np_to_na::<3, 3>(
            " 
            [[ 1. -0.  0.]
            [ 0.  1.  0.]
            [ 0.  0.  1.]] ",
        );
        //lji
        let test_lji = np_to_na::<3, 3>(
            " 
            [[1. 0. 0.]
            [0. 1. 0.]
            [0. 0. 1.]] ",
        );
        //rji
        let test_rji = np_to_na::<3, 3>(
            " 
            [[1. 0. 0.]
            [0. 1. 0.]
            [0. 0. 1.]] ",
        );
        //adj
        let test_adj = np_to_na::<3, 3>(
            " 
            [[ 1. -0. -0.]
            [ 0.  1. -0.]
            [ 0.  0.  1.]] ",
        );
        assert_matrices_approx_eq!(x.get_t(), t, 1e-5);
        assert_matrices_approx_eq!(x.get_x(), exp_test, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian(), test_lj, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian(), test_rj, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian_inv(), test_lji, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian_inv(), test_rji, 1e-5);
        assert_matrices_approx_eq!(x.adjoint_matrix(), test_adj, 1e-5);
    }

    #[test]
    fn cmp_pymlg3() {
        // This test verifies the group with
        // set element x and composition operation, here
        // multiplication, on eq. 3
        let t = <SE2 as LieTypes>::Ttype::new(-1.0, -3.0, -1.1);
        let x = SE2::from_x(&SE2::Exp(&t));
        //exp
        let exp_test = np_to_na::<3, 3>(
            " 
                [[ 0.453596121426  0.891207360061 -2.300380905259]
                [-0.891207360061  0.453596121426 -1.933834728736]
                [ 0.              0.              1.            ]] ",
        );
        //ljac
        let test_lj = np_to_na::<3, 3>(
            " 
                [[ 0.810188509147  0.496730798704 -1.182164459326]
                [-0.496730798704  0.810188509147  0.969241155694]
                [ 0.              0.              1.            ]] ",
        );
        //rjac
        let test_rj = np_to_na::<3, 3>(
            " 
                [[ 0.810188509147 -0.496730798704  1.527276260878]
                [ 0.496730798704  0.810188509147  0.06609424896 ]
                [ 0.              0.              1.            ]] ",
        );
        //lji
        let test_lji = np_to_na::<3, 3>(
            " 
                [[ 0.897072783071 -0.55            1.593570197208]
                [ 0.55            0.897072783071 -0.219289408377]
                [-0.             -0.              1.            ]] ",
        );
        //rji
        let test_rji = np_to_na::<3, 3>(
            " 
                [[ 8.970727830714e-01  5.500000000000e-01 -1.406429802792e+00]
                [-5.500000000000e-01  8.970727830714e-01  7.807105916233e-01]
                [-7.269300604379e-17 -3.634650302190e-17  1.000000000000e+00]] ",
        );
        //adj
        let test_adj = np_to_na::<3, 3>(
            " 
                [[ 0.453596121426  0.891207360061 -1.933834728736]
                [-0.891207360061  0.453596121426  2.300380905259]
                [ 0.              0.              1.            ]] ",
        );
        assert_matrices_approx_eq!(x.get_t(), t, 1e-5);
        assert_matrices_approx_eq!(x.get_x(), exp_test, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian(), test_lj, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian(), test_rj, 1e-5);
        assert_matrices_approx_eq!(x.left_jacobian_inv(), test_lji, 1e-5);
        assert_matrices_approx_eq!(x.right_jacobian_inv(), test_rji, 1e-5);
        assert_matrices_approx_eq!(x.adjoint_matrix(), test_adj, 1e-5);
    }
}
