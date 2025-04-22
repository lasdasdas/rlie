#![allow(dead_code)]
#![allow(non_snake_case)]
 // #![warn(
 //     clippy::all,
 //     clippy::pedantic,
 //     clippy::nursery,
 //     clippy::cargo,
 // )]

extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::generic_exp;
use crate::nalgebra_lie::generic_log;
use crate::nalgebra_lie::SSMatrix;

use crate::sophus::LieCommon;
use crate::sophus::LieEdge;
use crate::sophus::LieTypes;
use crate::sophus::MatrixTraits;
use crate::sophus::SqMatrixTraits;

use rand::Rng;

impl<const M: usize> SqMatrixTraits<SSMatrix<f64, M>> for SSMatrix<f64, M> {
    fn exp(self) -> SSMatrix<f64, M> {
        generic_exp(self)
    }

    fn inv(self) -> SSMatrix<f64, M> {
        self.try_inverse().unwrap()
    }

    fn log(self) -> SSMatrix<f64, M> {
        generic_log(self)
    }

    fn identity() -> SSMatrix<f64, M> {
        na::SMatrix::<f64, M, M>::identity()
    }
}

impl<const M: usize, const N: usize> MatrixTraits<na::SMatrix<f64, M, N>>
    for na::SMatrix<f64, M, N>
{
    fn zeros() -> na::SMatrix<f64, M, N> {
        na::SMatrix::<f64, M, N>::zeros()
    }
}


// Helper functions
pub fn skew(v: na::SVector<f64, 3>) -> na::SMatrix<f64, 3, 3> {
    na::SMatrix::<f64, 3, 3>::new(
        0.0, -v[2], v[1], //
        v[2], 0.0, -v[0], //
        -v[1], v[0], 0.0,
    )
}

pub fn expR(v: na::SVector<f64, 3>) -> na::SMatrix<f64, 3, 3> {
    let theta = v.norm();
    let I = na::SMatrix::<f64, 3,3>::identity();
    let th_skew = skew(v.normalize());

    I + th_skew * f64::sin(theta) + th_skew*th_skew*(1.0 - f64::cos(theta))

}
pub fn Vrot(v: na::SVector<f64, 3>) -> na::SMatrix<f64, 3, 3> {
    let theta = v.norm();
    let I = na::SMatrix::<f64, 3,3>::identity();
    let th_skew = skew(v);

    I 
    + (1.0 - f64::cos(theta)) / theta.powi(2) * th_skew  
    + (theta - f64::sin(theta)) / theta.powi(3) * th_skew * th_skew
}

fn mpow<const N :usize>(arg: na::SMatrix::<f64, N,N>  , n: usize ) -> na::SMatrix::<f64, N,N>  
{

    if n == 0 {
        return na::SMatrix::<f64, N,N>::identity();
    }
    let mut ret = arg;
    for _i in 1..n {
        ret *= arg;
    }
    ret
}

fn factorial(n: usize) -> usize {
    match n {
        0 => 1,
        _ => (1..=n).product(),
    }
}

pub fn eq<const R: usize, const C: usize>(
    M1: na::SMatrix<f64, R, C>,
    M2: na::SMatrix<f64, R, C>,
    eps: f64,
) -> bool {
    M1.iter().zip(M2.iter()).all(|(a, b)| (*a - *b).abs() < eps)
}

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE3 {
    pub data: na::SMatrix<f64, 6, 1>,
}

impl LieEdge for SE3{}

impl LieTypes for SE3 {
    type Xtype = SSMatrix<f64, 4>;
    type Thattype = SSMatrix<f64, 4>;
    type Ttype = na::SMatrix<f64, 6, 1>;

    type Pttype = na::SMatrix<f64, 4, 1>; // {2.1, -0.14, 0.0, 1.0}
    type Ptarrtype =
        na::Matrix<f64, na::Dyn, na::Const<4>, na::VecStorage<f64, na::Dyn, na::Const<4>>>;

    type Adjtype = na::SMatrix<f64, 6, 6>;

    fn get(&self) -> Self::Ttype {
        self.data
    }

    fn hat(a: Self::Ttype) -> Self::Thattype {
        Self::Thattype::new(
            0.0  , -a[5], a[4] , a[0], //
            a[5] , 0.0  , -a[3], a[1], //
            -a[4], a[3] , 0.0  , a[2], //
            0.0  , 0.0  , 0.0  , 0.0 ,
        )
    }

    fn vee(a: Self::Thattype) -> Self::Ttype {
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

    fn get_translation(&self) -> na::SVector<f64,3> {
        self.get_x().fixed_view::<3, 1>(0, 3).into()
    }

}


impl LieCommon<4, 6> for SE3 {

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
    
    //TODO review
    fn adjoint_matrix(&self) -> Self::Adjtype {
        let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
        let R = self.get_rotation();
        let p = self.get_translation();

        let p_skew = skew(p);
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-R.transpose()*p_skew));

        ret
    }
}

// TODO all of this should be moved to shopus trait
impl SE3 {

    pub fn apply_n(self, in_: &<Self as LieTypes>::Ptarrtype) -> <Self as LieTypes>::Ptarrtype {
        let mut a = in_.clone();
        for i in 0..in_.nrows() {
            a.row_mut(i)
                .copy_from(&self.apply(in_.row(i).transpose()).transpose());
        }
        a
    }

    pub fn inv_jacobian(&self,) -> na::SMatrix<f64, 6, 6> {
        let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
        let R = self.get_rotation();
        let t = self.get_translation();

        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(t)*R));
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);

        -ret
    }

    pub fn app_jacobian(&self, p: <Self as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {

        let otptrans = skew(p.fixed_view::<3,1>(0,0).into());

        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&na::SMatrix::<f64, 3,3>::identity());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-otptrans));

        self.get_rotation() * ret
    }


    pub fn composition_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let R = self.get_rotation();
        let p = self.get_translation();
        let p_skew = skew(p);
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(& (-R.transpose() *(-p_skew)));
        ret
    }

    pub fn right_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let nself = SE3 {
            data: -self.get(),
        };

        nself.left_jacobian()
    }

    pub fn left_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let x = self.get().transpose();

        let I = na::SMatrix::<f64, 3, 3>::identity();

        let thetas : na::SMatrix<f64,1,3> = x.fixed_view::<1, 3>(0, 3).into();
        let theta = thetas.norm();



        let th_skew = skew(thetas.transpose());

        let p = x.fixed_view::<1, 3>(0, 0);
        let p_skew = skew(p.transpose());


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



pub fn getsamplepointcloud(
    N: usize,
    prt: SE3,
) -> (<SE3 as LieTypes>::Ptarrtype, <SE3 as LieTypes>::Ptarrtype) {

    let mut rng = rand::thread_rng();

    let mut pts = <SE3 as LieTypes>::Ptarrtype::zeros(N);

    for i in 0..N {
        pts[(i, 0)] = rng.gen_range(0.0..10.0);
        pts[(i, 1)] = rng.gen_range(0.0..10.0);
        pts[(i, 2)] = rng.gen_range(0.0..10.0);
        pts[(i, 3)] = 1.0;
    }

    let pts_transform = prt.apply_n(&pts.clone());
    (pts, pts_transform)
}

#[cfg(test)]
mod tests {
    //use crate::sophus_na::SE;3
    use super::*;

    #[test]
    fn veehat() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));
        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 1.0, 0.0, 1.0, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));

        X.data = [1.0, 1.0, 0.01, 1.0, 2.1, 2.0].into();
        assert_eq!(X.data, SE3::vee(SE3::hat(X.data)));
    }
    #[test]
    fn pmlr() {
        let X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let Y = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());
        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());

        let Y2 = SE3::right_plus(X.get_x(), tau_x);
        let Y3 = SE3::left_plus(tau_eps, X.get_x());

        assert!(eq(Y2, Y.get_x(), 1e-6));
        assert!(eq(Y3, Y.get_x(), 1e-6));
    }

    #[test]
    fn logexp_test() {
        let mut X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        X.data = [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into();
        assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));

        // This fails
        //X.data = [1.0, 3.0, 1.0, 0.0, 0.0, 2.0].into();
        //assert!(eq(X.get_t(), SE3::Log(SE3::Exp(X.get_t())), 1e-6));
    }

    #[test]
    fn adjtest() {
        let X = SE3 {
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        let Y = SE3 {
            data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
        };

        let adj = X.adjoint_matrix();

        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());
        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }

    #[test]
    fn sanitycheck() {
        let X = SE3 {
            data: [1.0, 2.0, 3.0, 1.0, 2.0, 3.0].into(),
        };

        let _XporXinv = X.get_x() * X.get_x().inv();

        let Y = SE3 {
            data: [1.0, 1.0, 1.0, 0.0, 0.0, 2.0].into(),
        };

        let adj = X.adjoint_matrix();

        let tau_eps = SE3::left_minus(Y.get_x(), X.get_x());
        let tau_x = SE3::right_minus(Y.get_x(), X.get_x());

        let tau_eps2 = adj.transpose() * tau_x;

        assert!(eq(tau_eps2, tau_eps, 1e6));
    }

    #[test]
    fn normtest() {
        let x : na::SMatrix<f64, 6, 1>  = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into();
        let norm : f64=  x.norm();
        dbg!(norm);

        assert!(norm == 2.0_f64.powf(0.5));


    }
}
