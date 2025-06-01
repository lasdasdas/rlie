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
use crate::sophus_na::utils::{skew, c4to3};



#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE3 {
    pub data: na::SMatrix<f64, 6, 1>,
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

impl  SE3 {
    pub fn apply_n(&self, pts: &<Self as LieTypes>::Ptarrtype) -> <Self as LieTypes>::Ptarrtype{
        let mut pts_clone = <Self as LieTypes>::Ptarrtype::zeros(pts.nrows());

        for i in 0..pts.nrows(){
            let ptrot = self.apply(pts.row(i).transpose());
            pts_clone.fixed_view_mut::<1, 4>(i, 0).copy_from(&ptrot.transpose());
        }
        pts_clone
    }
    //
    // pub fn inverse(&self) -> Self {
    //     Self{
    //         data: Self::Log(&self.get_x().inv())
    //     }
    // }
    // pub fn apply3(&self, pt: &na::SVector<f64,3>) -> na::SVector<f64,3> {
    //     self.get_rotation() * pt + self.get_translation()
    // }
}

impl LieTypes for SE3 {
    type Compositiontype = MultCompositionM;
    type SqMatrixtype  = NumericSq;
    type Xtype = SSMatrix<f64, 4>;
    type Thattype = SSMatrix<f64, 4>;
    type Ttype = na::SMatrix<f64, 6, 1>;

    type Pttype = na::SMatrix<f64, 4, 1>; 
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<4>, na::VecStorage<f64, na::Dyn, na::Const<4>>>;

    type Adjtype = na::SMatrix<f64, 6, 6>;

    type Appjtype = na::SMatrix<f64, 3, 6>;

    const TSIZE :usize = 6;

    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: &Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0  , -a[5], a[4] , a[0], //
            a[5] , 0.0  , -a[3], a[1], //
            -a[4], a[3] , 0.0  , a[2], //
            0.0  , 0.0  , 0.0  , 0.0 ,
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

    fn set(&mut self, a: Self::Ttype) {
        self.data = a;
    }
}

impl  SE3 {

    pub fn get_rotation(&self) -> na::SMatrix<f64,3,3> {
        self.get_x().fixed_view::<3, 3>(0, 0).into()
    }

    pub fn get_translation(&self) -> na::SVector<f64,3> {
        self.get_x().fixed_view::<3, 1>(0, 3).into()
    }

}


impl LieCommon for SE3 {

    // TODO this should be implemented in fue future
    // fn Exp(in_: Self::Ttype) -> Self::Xtype {
    //     let mut ret = na::SMatrix::<f64, 4, 4>::identity();
    //
    //     let r : na::SVector<f64,3> = in_.fixed_view::<3, 1>(3, 0).into();
    //
    //     let t : na::SVector<f64,3>= in_.fixed_view::<3, 1>(0, 0).into();
    //
    //     ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&(expR(r)));
    //     let q = Vrot(r)*t;
    //     ret.fixed_view_mut::<3, 1>(0, 3).copy_from(&q);
    //
    //     ret
    // }
    
    //Closed form "reimplementation" for adjoint_matrix fn
    // fn adjoint_matrix(&self) -> Self::Adjtype {
    //     let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
    //     let R = self.get_rotation();
    //
    //     let t_skew = skew(&self.get_translation());
    //     ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
    //     ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);
    //     ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(t_skew * R));
    //
    //     ret
    // }
}


impl LieJacobianTrait for SE3{

    fn inv_jacobian(&self,) -> <SE3 as LieTypes>::Adjtype {

        // Implemented from eq 176 in "AmicroLieTheory"

        let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
        let R = self.get_rotation();
        let t = self.get_translation();

        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&t)*R));
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);

        -ret
    }

    fn app_jacobian(&self, p: &<Self as LieTypes>::Pttype) -> <Self as LieTypes>::Appjtype{

        // Implemented from eq 182 in "amicrolietheory"

        let px = skew(&c4to3(p));
        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        let R = self.get_rotation();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&( -R * px));
        ret
    }

    // fn app_jacobian_wrt_p(&self) -> <Self as LieTypes>::Appjtype{
    //     self.get_rotation()
    // }

    fn composition_jacobian(&self) -> <Self as LieTypes>::Adjtype{

        // Implemented from eq 182 in "amicrolietheory"

        let R_t = self.get_rotation();
        let t = self.get_translation();
        let t_skew = skew(&t);
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R_t);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R_t);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(& (-R_t *t_skew));
        ret
    }

    fn right_jacobian(&self) -> <Self as LieTypes>::Adjtype{

        // From rigth below eq 180 in "amicrolietheory"

        let nself = Self{
            data: -self.get(),
        };

        nself.left_jacobian()
    }

    fn left_jacobian(&self) -> <Self as LieTypes>::Adjtype{

        // Implemented from eq 170a in "amicrolietheory"

        let x = self.get();

        let I = na::SMatrix::<f64, 3, 3>::identity();

        let thetas : na::SMatrix<f64,3,1> = x.fixed_view::<3, 1>(3, 0).into();

        let theta = thetas.norm();
        let th_skew = skew(&thetas);

        let p_skew = skew(&x.fixed_view::<3, 1>(0, 0).into());


        let Jl = I
            + (1.0 - f64::cos(theta) / theta.powi(2)) * th_skew
            + ((theta - f64::sin(theta)) / theta.powi(3)) * th_skew * th_skew;

        let pqtheta =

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
                * (th_skew * p_skew * th_skew * th_skew + th_skew * th_skew * p_skew * th_skew);
        
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(pqtheta));

        ret
    }
}




#[cfg(test)]
mod tests {

    use crate::sophus_na::utils::eq;
    use super::*;

    #[test]
    fn veehat() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert_eq!(X.data, SE3::vee(&SE3::hat(&X.data)));
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(&SE3::hat(&X.data)));

        X.data = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(&SE3::hat(&X.data)));

        X.data = [1.0, 1.0, 0.01, 1.0, 2.1, 2.0].into();
        assert_eq!(X.data, SE3::vee(&SE3::hat(&X.data)));
    }
    #[test]
    fn pmlr() {
        let X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let Y = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
        let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());

        let Y2 = SE3::right_plus(&X.get_x(), &tau_x);
        let Y3 = SE3::left_plus(&tau_eps, &X.get_x());

        assert!(eq(Y2, Y.get_x(), 1e-6));
        assert!(eq(Y3, Y.get_x(), 1e-6));
    }

    #[test]
    fn logexp_test() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert!(eq(X.get_t(), SE3::Log(&SE3::Exp(&X.get_t())), 1e-6));

        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert!(eq(X.get_t(), SE3::Log(&SE3::Exp(&X.get_t())), 1e-6));

        // This fails
        //X.data = [1.0, 3.0, 1.0, 0.0, 0.0, 2.0].into();
        //assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));
    }

    #[test]
    fn adjtest() {
        // let X = SE3 {
        //     data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        // };
        //
        // let Y = SE3 {
        //     data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
        // };
        //
        // let adj = X.adjoint_matrix();
        //
        // let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());
        // let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
        //
        // let tau_eps2 = adj.transpose() * tau_x;
        //
        // assert!(eq(tau_eps2, tau_eps, 1e6));
    }

    #[test]
    fn sanitycheck() {
        // let X = SE3 {
        //     data: [1.0, 2.0, 3.0, 1.0, 2.0, 3.0].into(),
        // };
        //
        // let _XporXinv = X.get_x() * X.get_x().inv();
        //
        // let Y = SE3 {
        //     data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
        // };
        //
        // let adj = X.adjoint_matrix();
        //
        // let tau_eps = SE3::left_minus(&Y.get_x(), &X.get_x());
        // let tau_x = SE3::right_minus(&Y.get_x(), &X.get_x());
        //
        // let tau_eps2 = adj.transpose() * tau_x;
        //
        // assert!(eq(tau_eps2, tau_eps, 1e6));
    }

    #[test]
    fn normtest() {
        let x : na::SMatrix<f64, 6, 1>  = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into();
        let norm : f64=  x.norm();
        dbg!(norm);

        assert!(norm == 2.0_f64.powf(0.5));
    }
}
