#![allow(dead_code)]
#![allow(non_snake_case)]
#![warn(clippy::all, clippy::pedantic, clippy::nursery, clippy::cargo)]

extern crate nalgebra;
use nalgebra::{self as na};

use crate::rsophus::lie_types::lie::{
    ActJacobianManifoldW, ActJacobianPointW, AlgebraW, JacobianW, LieTrait, ManifoldW, PointW,
    TangentW,
};
use crate::rsophus::lie_types::ops::{CompositionProductSpecial, CompositionProductSpecialExtra};
use crate::rsophus::na::types::{OMatrixf, OVectorf};

#[derive(Debug, Copy, Clone)]
pub struct SE2;

fn wrap_to_pi(angle: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
    const PI: f64 = std::f64::consts::PI;
    let mut result = angle.rem_euclid(TWO_PI);
    if result > PI {
        result -= TWO_PI;
    }
    result
}

#[rustfmt::skip]
//TODO: inconsistent skew functions across the codebase
fn skew_symmetric(th: f64) -> OMatrixf<f64, 2, 2> {
    OMatrixf::<f64,2,2>::new(
        0.0, -th,
        th, 0.0,
    )
}
impl SE2 {
    fn get_v(theta: f64) -> OMatrixf<f64, 2, 2> {
        let I = OMatrixf::<f64, 2, 2>::identity();
        let x1 = skew_symmetric(1.0);

        if theta.abs() < Self::EPS {
            return I;
        }

        theta.sin() / theta * I + (1.0 - theta.cos()) / theta * x1
    }
}

impl CompositionProductSpecialExtra<Self> for SE2 {
    fn get_rotation(rhs: ManifoldW<Self>) -> ActJacobianPointW<Self> {
        rhs.into_inner()
            .fixed_view::<2, 2>(0, 0)
            .into_owned()
            .into()
    }
    fn get_translation(rhs: ManifoldW<Self>) -> PointW<Self> {
        rhs.into_inner()
            .fixed_view::<2, 1>(0, 2)
            .into_owned()
            .into()
    }
}
impl ManifoldW<SE2> {
    #[must_use]
    pub fn from_x(a: OMatrixf<f64, 3, 3>) -> Self {
        a.into()
    }
    fn get_rotation(&self) -> ActJacobianPointW<SE2> {
        SE2::get_rotation(*self)
    }
    fn get_translation(&self) -> PointW<SE2> {
        SE2::get_translation(*self)
    }
}

impl LieTrait for SE2 {
    type ActJacobianManifoldT = OMatrixf<f64, 2, 3>;
    type ActJacobianPointT = OMatrixf<f64, 2, 2>;
    type AlgebraT = OMatrixf<f64, 3, 3>;
    type JacobianT = OMatrixf<f64, 3, 3>;
    type ManifoldT = OMatrixf<f64, 3, 3>;
    type PointT = OVectorf<f64, 2>;
    type TangentT = OMatrixf<f64, 3, 1>;

    type CompositionT = CompositionProductSpecial;
    const OSIZE: usize = 3;
    const USIZE: usize = 3;
    const PTSIZE: usize = 3;
    const PTOSIZE: usize = 2;

    fn log(inpt: &ManifoldW<Self>) -> AlgebraW<Self> {
        let M = inpt.as_inner();

        let cos_th = M[(0, 0)].clamp(-1.0, 1.0);
        let sin_th = M[(1, 0)].clamp(-1.0, 1.0);

        let theta = f64::atan2(sin_th, cos_th);

        let Vinv = Self::get_v(theta).try_inverse().unwrap();
        let Vinvp = Vinv * inpt.get_translation().into_inner();

        Self::new_t(Self::TangentT::new(Vinvp[0], Vinvp[1], theta)).hat()
    }

    #[rustfmt::skip]
    fn exp(inpt: &AlgebraW<Self>) -> ManifoldW<Self> {
                //TODO: copy not needed but used
        let t = inpt.vee().into_inner();

        let cos_th = t[2].cos();
        let sin_th = t[2].sin();


        let V = Self::get_v(t[2]);
        let Vp = V * t.fixed_view::<2, 1>(0, 0);

        OMatrixf::<f64,3,3>::new(
            cos_th, -sin_th, Vp[0],
            sin_th, cos_th, Vp[1],
            0.0, 0.0, 1.0,
        ).into()


    }

    fn delta_update_impl(self_: &ManifoldW<Self>, a: TangentW<Self>) -> ManifoldW<Self> {
        *self_ * a.Exp()
    }

    fn vee(inpt: &AlgebraW<Self>) -> TangentW<Self> {
        let m = inpt.as_inner();
        OMatrixf::<f64, 3, 1>::new(m[(0, 2)], m[(1, 2)], m[(1, 0)]).into()
    }

    #[rustfmt::skip]
    fn hat(inpt: &TangentW<Self>) -> AlgebraW<Self> {
        let t = inpt.as_inner();
     let ang = wrap_to_pi(t[2]);

        OMatrixf::<f64,3,3>::new(
            0.0, -ang, t[0],
            ang, 0.0, t[1],
            0.0, 0.0, 0.0,
        ).into()
    }
    #[allow(clippy::suboptimal_flops)]
    fn left_jacobian(a: &TangentW<Self>) -> JacobianW<Self> {
        let t = a.as_inner();
        let p1 = t[0];
        let p2 = t[1];
        let theta: f64 = t[2];
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();
        if theta.abs() < Self::EPS {
            // Taylor expansion for very small rotations and L'Hopital's rule
            // Until maximum 3rd order Taylor expansion, to smooth a bit
            <Self as LieTrait>::JacobianT::new(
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
            .into()
        } else {
            <Self as LieTrait>::JacobianT::new(
                sin_theta / theta,
                (cos_theta - 1.0) / theta,
                (theta * p1 + p2 - p2 * cos_theta - p1 * sin_theta) / (theta.powi(2)),
                (1.0 - cos_theta) / theta,
                sin_theta / theta,
                (-p1 + theta * p2 + p1 * cos_theta - p2 * sin_theta) / (theta.powi(2)),
                0.0,
                0.0,
                1.0,
            )
            .into()
        }
    }

    fn adjoint(a: &ManifoldW<Self>) -> JacobianW<Self> {
        let mut ret = OMatrixf::<f64, 3, 3>::zeros();

        let R = a.get_rotation().into_inner();
        let t = a.get_translation().into_inner();

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&R);

        ret[(0, 2)] = t[1];
        ret[(1, 2)] = -t[0];

        ret[(2, 2)] = 1.0;

        ret.into()
    }
    fn point_jacobian_wrt_manifold(
        a: &ManifoldW<Self>,
        pt: &PointW<Self>,
    ) -> ActJacobianManifoldW<Self> {
        let mut ret = Self::ActJacobianManifoldT::zeros();
        let R = a.get_rotation().into_inner();
        let mut ones = na::Vector2::<f64>::default();
        ones.fill(1.0);

        let sk = skew_symmetric(1.0);

        ret.fixed_view_mut::<2, 2>(0, 0).copy_from(&R);

        let col = R * sk * pt.into_inner().fixed_view::<2, 1>(0, 0);
        ret.fixed_view_mut::<2, 1>(0, 2).copy_from(&col);
        ret.into()
    }

    fn point_jacobian_wrt_point(a: &ManifoldW<Self>) -> ActJacobianPointW<Self> {
        // Micro Lie Theory 166.
        a.get_rotation()
    }
}

#[cfg(test)]
mod test_se2 {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        lie_types::lie::{FromDMatrix, ToDMatrix},
    };

    use super::*;
    #[test]
    fn se2_vee_hat() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 3.0).into();
        let t2 = t1.hat().vee();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-6);
    }
    #[test]
    fn se2_exp_log() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 1e-10).into();
        let t2 = t1.Exp().Log();
        assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }

    #[test]
    fn se2_adj() {
        let t1: TangentW<SE2> = <SE2 as LieTrait>::TangentT::new(1.0, 1.0, 1.0).into();
        let t2 = t1.Exp();
        println!("{}", t2.as_inner());

        let t2 = t1.Exp().adjoint();
        println!("{}", t2.as_inner());
        // assert_matrices_approx_eq!(t1.as_inner(), t2.as_inner(), 1e-13);
    }
    #[test]
    fn dimtest() {
        let t1 = <SE2 as LieTrait>::TangentT::new(1.0, 1.2, 1.3);
        let t1w: TangentW<SE2> = t1.into();

        dbg!(t1);
        dbg!(&t1w.as_inner());
        dbg!(&t1w.to_dm());

        let shape = t1w.as_inner().shape();
        let dshape = t1w.to_dm().shape();

        dbg!(shape);
        dbg!(dshape);
        let t1fdm = TangentW::<SE2>::from_dm(t1w.to_dm());
        dbg!(&t1fdm.to_dm());
        assert!(shape == dshape);

        let mut a = na::DVector::<f64>::zeros(2);
        a[0] = 4.0;
        a[1] = 5.0;

        dbg!(&a);

        let ptfdm = PointW::<SE2>::from_dv(a);
        dbg!(&ptfdm.as_inner());
    }
}
