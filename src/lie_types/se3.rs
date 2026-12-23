#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use crate::io::Iter;
use crate::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, ForceInto, JacobianW, LieTrait, ManifoldW,
    PointW, SqMatrixTrait, TangentW, Wrapper, lie_part,
};
use crate::lie_types::ops::{CompositionProductEuclidean, CompositionProductEuclideanExtra};
use crate::lie_types::ops_na::skew_symmetric3;
use crate::lie_types::so3::SO3;
use crate::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SE3;

impl CompositionProductEuclideanExtra<Self> for SE3 {
    fn get_rotation(rhs: ManifoldW<Self>) -> ActJacobianPointW<Self> {
        rhs.into_inner()
            .fixed_view::<3, 3>(0, 0)
            .into_owned()
            .into()
    }
    fn get_translation(rhs: ManifoldW<Self>) -> PointW<Self> {
        rhs.into_inner()
            .fixed_view::<3, 1>(0, 3)
            .into_owned()
            .into()
    }
}
impl ManifoldW<SE3> {
    #[must_use]
    pub fn get_rotation(&self) -> ActJacobianPointW<SE3> {
        SE3::get_rotation(*self)
    }
    #[must_use]
    pub fn get_translation(&self) -> PointW<SE3> {
        SE3::get_translation(*self)
    }
}

impl AlgebraW<SE3> {
    fn get_rotation(&self) -> AlgebraW<SO3> {
        // TODO implement into for views in nalgebra
        self.as_inner().fixed_view::<3, 3>(0, 0).into_owned().into()
    }
    fn get_translation(&self) -> OMatrixf<f64, 3, 1> {
        self.as_inner().fixed_view::<3, 1>(0, 3).into()
    }
}

impl TangentW<SE3> {
    fn get_rotation(&self) -> TangentW<SO3> {
        // TODO implement into for views in nalgebra
        self.as_inner().fixed_view::<3, 1>(3, 0).into_owned().into()
    }
}

//JLBlanco 2.20: A tutorial on SE(3) transformation parameterizations and on-manifold optimization
// quaternion is in  x y z w
#[allow(clippy::similar_names)]
fn xyzquat_to_manifold(a: &OVectorf<f64, 7>) -> ManifoldW<SE3> {
    let x = a[0];
    let y = a[1];
    let z = a[2];

    let qw = a[6];
    let qx = a[3];
    let qy = a[4];
    let qz = a[5];

    let qw2 = qw * qw;
    let qx2 = qx * qx;
    let qy2 = qy * qy;
    let qz2 = qz * qz;
    let qxqy = qx * qy;
    let qxqz = qx * qz;
    let qyqz = qy * qz;
    let qwqx = qw * qx;
    let qwqy = qw * qy;
    let qwqz = qw * qz;

    #[rustfmt::skip]
    let ret = OMatrixf::<f64, 4, 4>::new(
        qw2 + qx2 - qy2 - qz2 , 2.0 * (qxqy - qwqz)   , 2.0 * (qxqz + qwqy)   , x,    //
        2.0 * (qxqy + qwqz)   , qw2 - qx2 + qy2 - qz2 , 2.0 * (qyqz - qwqx)   , y,    //
        2.0 * (qxqz - qwqy)   , 2.0 * (qyqz + qwqx)   , qw2 - qx2 - qy2 + qz2 , z,    //
        0.0                   , 0.0                   , 0.0                   , 1.0,  //
    );
    ManifoldW::<SE3>::na_new(ret)
}
impl Iter for ManifoldW<SE3> {
    fn from_iterator(i: &[f64]) -> Self {
        let d = OVectorf::<f64, 7>::from_column_slice(i);
        xyzquat_to_manifold(&d)
    }
}

impl SE3 {
    #[allow(clippy::useless_let_if_seq)]
    fn get_q(inpt: TangentW<Self>) -> OMatrixf<f64, 3, 3> {
        let p: OVectorf<f64, 3> = inpt.as_inner().fixed_view::<3, 1>(0, 0).into();
        let theta: OVectorf<f64, 3> = inpt.as_inner().fixed_view::<3, 1>(3, 0).into();

        let p_x = skew_symmetric3(p);
        let t_x = skew_symmetric3(theta);
        let t_x_2 = t_x * t_x;
        let t_p_t = t_x * p_x * t_x;

        let t_norm = theta.norm();

        let a_arg = 0.5;
        let b_arg;
        let c_arg;
        let d_arg;
        if t_norm < Self::EPS {
            b_arg = 1.0 / 6.0 - t_norm.powi(2) / 120.0;
            c_arg = -(1.0 / 24.0 - t_norm.powi(2) / 720.0);
            d_arg = -(1.0 / 120.0 - t_norm.powi(2) / 5040.0);
        } else {
            let t2 = t_norm.powi(2);
            let t3 = t_norm.powi(3);
            let t4 = t_norm.powi(4);
            let t5 = t_norm.powi(5);

            b_arg = (t_norm - t_norm.sin()) / t3;

            c_arg = -((1.0 - t2 / 2.0 - t_norm.cos()) / t4);

            d_arg = -0.5
                * ((1.0 - t2 / 2.0 - t_norm.cos()) / t4
                    - 3.0 * (t_norm - t_norm.sin() - t3 / 6.0) / t5);
        }

        #[rustfmt::skip]
        let ret =
            a_arg * (p_x) +
            b_arg * (t_x * p_x + p_x * t_x + t_p_t) +
            c_arg * (t_x_2 * p_x + p_x * t_x_2 - 3.0 * t_p_t ) +
            d_arg * (t_p_t * t_x + t_x * t_p_t);

        ret
    }
}

pub trait CamLie {
    type ActJacobianCamT;
    type ActJacobianCamPointT;
    type JacobianInfoT;
}

impl CamLie for SE3 {
    type ActJacobianCamT = OMatrixf<f64, 2, 6>;
    type ActJacobianCamPointT = OMatrixf<f64, 2, 3>;
    type JacobianInfoT = OMatrixf<f64, 2, 2>;
}
pub type ActJacobianCamW<T> = Wrapper<<T as CamLie>::ActJacobianCamT, T, lie_part::ACTJACOBIANCAM>;

pub type ActJacobianCamPointW<T> =
    Wrapper<<T as CamLie>::ActJacobianCamPointT, T, lie_part::ACTJACOBIANCAMPOINT>;

pub type CamInfo<T> = Wrapper<<T as CamLie>::JacobianInfoT, T, lie_part::INFO>;

impl LieTrait for SE3 {
    type ActJacobianManifoldT = OMatrixf<f64, 3, 6>;
    type ActJacobianPointT = OMatrixf<f64, 3, 3>;

    type AlgebraT = OMatrixf<f64, 4, 4>;
    type JacobianT = OMatrixf<f64, 6, 6>;
    type ManifoldT = OMatrixf<f64, 4, 4>;
    type PointT = OVectorf<f64, 3>;
    type TangentT = OMatrixf<f64, 6, 1>;

    const OSIZE: usize = 6; // Optimization parameters
    const USIZE: usize = 7; // Underlying representation size (parsing)
    const PTSIZE: usize = 4; // Optimization parameters
    const PTOSIZE: usize = 3; // Underlying representation size (parsing)

    type CompositionT = CompositionProductEuclidean;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let r: ManifoldW<SO3> = inpt.get_rotation().finto();
        let t = inpt.get_translation().into_inner();

        let phi = r.llog();
        let phi_vec: OVectorf<f64, 3> = *phi.as_inner();
        let theta = phi_vec.norm();

        let first = phi_vec.cross(&t);
        let second = phi_vec.cross(&first);
        let rho = if theta < Self::EPS {
            t - 0.5 * first + (1.0 / 12.0) * second
        } else {
            let half = 0.5 * theta;
            let c = (1.0 - half * half.cos() / half.sin()) / (theta * theta);
            t - 0.5 * first + c * second
        };

        let mut ret = Self::TangentT::zeros();

        ret.fixed_view_mut::<3, 1>(3, 0).copy_from(phi.as_inner());

        ret.fixed_view_mut::<3, 1>(0, 0).copy_from(&rho);

        TangentW::<Self>::new(ret).hat()
    }
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
        let m = inpt.get_rotation();
        let t = inpt.get_translation();

        let vp = m.vee().left_jacobian().as_inner() * t;
        let exp_theta = m.exp();

        let mut ret = Self::ManifoldT::identity();

        ret.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(exp_theta.as_inner());

        ret.fixed_view_mut::<3, 1>(0, 3).copy_from(&vp);
        ret.into()
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let a = inpt.as_inner();
        TangentW::<Self>::na_new([
            a[(0, 3)],
            a[(1, 3)],
            a[(2, 3)],
            a[(2, 1)],
            a[(0, 2)],
            a[(1, 0)],
        ])
    }

    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let a = inpt.as_inner();
        let data = OMatrixf::<f64, 4, 4>::new(
            0.0, -a[5], a[4], a[0], //
            a[5], 0.0, -a[3], a[1], //
            -a[4], a[3], 0.0, a[2], //
            0.0, 0.0, 0.0, 0.0,
        );
        AlgebraW::<Self>::na_new(data)
    }
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let thetas = a.get_rotation();
        let jl = thetas.left_jacobian();
        let ql = Self::get_q(*a);

        let mut j = Self::JacobianT::zeros();

        j.fixed_view_mut::<3, 3>(0, 0).copy_from(jl.as_inner());
        j.fixed_view_mut::<3, 3>(3, 3).copy_from(jl.as_inner());
        j.fixed_view_mut::<3, 3>(0, 3).copy_from(&ql);
        j.into()
    }

    fn left_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        let a_inv = a.get_rotation().left_jacobian_inv().into_inner();
        let q = Self::get_q(*a);
        let mut j = Self::JacobianT::zeros();
        j.fixed_view_mut::<3, 3>(0, 0).copy_from(&a_inv);
        j.fixed_view_mut::<3, 3>(3, 3).copy_from(&a_inv);
        j.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-a_inv * q * a_inv));
        j.into()
    }

    fn right_jacobian_inv(a: &TangentW<Self>) -> JacobianW<Self> {
        Self::left_jacobian_inv(&-*a)
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let t = a.get_translation().into_inner();

        // TODO implement into for views in nalgebra
        let r: ManifoldW<SO3> = a.get_rotation().finto();
        let r = r.into_inner();
        let t_sk = skew_symmetric3(t);

        let mut adj = Self::JacobianT::zeros();

        adj.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        adj.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        adj.fixed_view_mut::<3, 3>(0, 3).copy_from(&(t_sk * r));
        adj.into()
    }
    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let mut ret = Self::ActJacobianManifoldT::zeros();
        let r = a.get_rotation().into_inner();

        let pt3 = pt.into_inner().fixed_view::<3, 1>(0, 0).into_owned();

        let sk = skew_symmetric3(pt3);

        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-r * sk));

        ret.into()
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        a.get_rotation().finto()
    }
}

impl SE3 {
    #[must_use]
    pub fn from_xyzrpy(x: f64, y: f64, z: f64, roll: f64, pitch: f64, yaw: f64) -> ManifoldW<Self> {
        TangentW::<Self>::na_new([x, y, z, roll, pitch, yaw]).eexp()
    }
}

#[cfg(test)]
mod tests {

    #![allow(unused_variables)]
    #![allow(warnings)]
    use core::f64;

    use super::*;
    use crate::assert_matrices_approx_eq;

    const CMP_E: f64 = 1e-5;
    const CMP_HIGH: f64 = 1e-3;

    const EPS_DOUBLE: f64 = SO3::EPS * 2.0;
    const EPS_HALF: f64 = SO3::EPS * 0.5;

    fn test_log_exp_back_and_forth(t: TangentW<SE3>, tol: f64) {
        println!("inner {}", t.as_inner());
        let _new_t = t.eexp().llog();
        println!("exp {}", t.eexp().as_inner());
        println!("log {}", t.eexp().llog().as_inner());
        assert_matrices_approx_eq!(t.as_inner(), _new_t.as_inner(), tol);
    }

    fn test_log_exp(t: TangentW<SE3>, index: usize, tol: f64) {
        let mut tplus_before_eps = t;
        tplus_before_eps.inner[index] += EPS_HALF;

        let mut tplus_after_eps = t;
        tplus_after_eps.inner[index] += EPS_DOUBLE;

        let mut tminus_before_eps = t;
        tminus_before_eps.inner[index] -= EPS_HALF;

        let mut tminus_after_eps = t;
        tminus_after_eps.inner[index] -= EPS_DOUBLE;

        let t_center = t;

        test_log_exp_back_and_forth(tplus_before_eps, tol);
        test_log_exp_back_and_forth(tplus_after_eps, tol);
        test_log_exp_back_and_forth(tminus_before_eps, tol);
        test_log_exp_back_and_forth(tminus_after_eps, tol);
        test_log_exp_back_and_forth(t_center, tol);
    }

    #[test]
    fn se3_left_jacobian_inv() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, 0.5, 0.5, 0.5]);
        let jl = t1.left_jacobian();
        let jl_inv = SE3::left_jacobian_inv(&t1);
        let identity = OMatrixf::<f64, 6, 6>::identity();
        assert_matrices_approx_eq!(jl_inv.as_inner() * jl.as_inner(), identity, 1e-5);
    }

    #[test]
    fn test_around_0() {
        let z: TangentW<SE3> = <SE3 as LieTrait>::TangentT::zeros().into();
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[test]
    fn test_around_ones() {
        let z: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[ignore = "incorrect_test"]
    #[test]
    fn test_around_pi() {
        let z: TangentW<SE3> = TangentW::na_new([1.0, 1.0, 1.0, f64::consts::PI, 0.0, 0.0]);
        test_log_exp(z, 3, CMP_E);
        test_log_exp(z, 4, CMP_E);
        test_log_exp(z, 5, CMP_E);
    }

    #[test]
    fn se3_na_new() {
        let t = TangentW::<SE3>::na_new([1.0, 1.0, 2.0, 3.0, 0.1, 0.2]);
    }

    #[test]
    fn se3_vee_hat() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }

    #[test]
    fn se3_hat_vee() {
        let algebra: AlgebraW<SE3> = AlgebraW::na_new(OMatrixf::<f64, 4, 4>::new(
            0.0, -0.3, 0.2, 1.0, 0.3, 0.0, -0.1, 2.0, -0.2, 0.1, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0,
        ));
        let algebra2 = algebra.vee().hat();
        assert_matrices_approx_eq!(algebra.as_inner(), algebra2.as_inner(), 1e-6);
    }

    #[test]
    fn se3_adjoint() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let se3 = t1.eexp();
        let adj = se3.adjoint();
        println!("adjoint: {}", adj.as_inner());
    }

    #[test]
    fn se3_point_jacobians() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let se3 = t1.eexp();
        let pt: PointW<SE3> = PointW::na_new([2.0, 3.0, 1.0]);

        let j_manifold = se3.point_jacobian_wrt_manifold(&pt);
        let j_point = se3.point_jacobian_wrt_point();
        println!("jacobian manifold: {}", j_manifold.as_inner());
        println!("jacobian point: {}", j_point.as_inner());
    }

    #[test]
    fn se3_from_xyzrpy() {
        let se3_1 = SE3::from_xyzrpy(1.0, 2.0, 3.0, 0.1, 0.2, 0.3);
        let se3_2: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.1, 0.2, 0.3]);
        let se3_2_exp = se3_2.eexp();
        assert_matrices_approx_eq!(se3_1.as_inner(), se3_2_exp.as_inner(), 1e-10);
    }

    #[test]
    fn se3_identity() {
        let identity = ManifoldW::<SE3>::identity();
        let identity_matrix = <SE3 as LieTrait>::ManifoldT::identity();
        assert_matrices_approx_eq!(identity.as_inner(), identity_matrix, 1e-10);
    }

    #[test]
    fn se3_rotation_translation() {
        let t1: TangentW<SE3> = TangentW::na_new([1.0, 2.0, 3.0, 0.3, 0.2, 0.1]);
        let se3 = t1.eexp();

        let R = se3.get_rotation();
        let t = se3.get_translation();

        println!("rotation: {}", R.as_inner());
        println!("translation: {}", t.as_inner());
    }

    #[test]
    fn compositiontest() {
        let t: TangentW<SE3> = TangentW::na_new([1.1, 1.2, 1.3, 0.1, 0.2, 0.3]);
        let x = t.eexp();

        // Original point
        let pt_us: PointW<SE3> = PointW::na_new([2.0, 3.0, 1.3]);

        // Original point in na
        let mut pt_na = OMatrixf::<f64, 4, 1>::zeros();
        pt_na.fixed_rows_mut::<3>(0).copy_from(pt_us.as_inner());
        pt_na[(3, 0)] = 1.0;

        // Transformed points
        let ptr_us = x * pt_us;

        let ptr_us_inner = ptr_us.into_inner();
        let ptr_na = x.into_inner() * pt_na;

        let epsilon = 1e-4;
        assert!((ptr_us_inner[0] - ptr_na[0]).abs() < epsilon);
        assert!((ptr_us_inner[1] - ptr_na[1]).abs() < epsilon);
        assert!((ptr_us_inner[2] - ptr_na[2]).abs() < epsilon);
    }
}
