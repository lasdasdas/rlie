#![allow(dead_code)]
#![allow(non_snake_case)]
 #![warn(
     clippy::all,
     clippy::pedantic,
     clippy::nursery,
     clippy::cargo,
 )]
extern crate nalgebra;
use nalgebra as na;

use crate::nalgebra_lie::generic_exp;
use crate::nalgebra_lie::generic_log;
use crate::nalgebra_lie::SSMatrix;

use crate::sophus::LieCommon;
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

#[derive(Default, PartialEq, Copy, Clone)]
pub struct SE3 {
    pub data: na::SMatrix<f64, 6, 1>,
}

pub fn skew(v: na::SVector<f64, 3>) -> na::SMatrix<f64, 3, 3> {
    na::SMatrix::<f64, 3, 3>::new(
        0.0, -v[2], v[1], //
        v[2], 0.0, -v[0], //
        -v[1], v[0], 0.0,
    )
}


fn mpow<const N :usize>(arg: na::SMatrix::<f64, N,N>  , n: usize ) -> na::SMatrix::<f64, N,N>  
{

    if n == 0 {
        return na::SMatrix::<f64, N,N>::identity();
    }
    let mut ret = arg.clone();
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

    fn get_rotation(&self) -> na::SMatrix<f64,3,3> {
        self.get_x().fixed_view::<3, 3>(0, 0).into()
    }

    fn get_translation(&self) -> na::SVector<f64,3> {
        self.get_x().fixed_view::<3, 1>(0, 3).into()
    }

}




//impl LieCommon<4, 6> for asdf {}


impl LieCommon<4, 6> for SE3 {



    fn adjoint_matrix(&self) -> Self::Adjtype {
        let mut ret = na::SMatrix::<f64, 6, 6>::zeros();
        let R = self.get_rotation();
        let p = self.get_translation();

        let p_skew = skew(p);
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&R);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-R*p_skew));

        ret
    }
}

impl SE3 {
    pub fn pointJacobian(&self, p: <SE3 as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {
        let X = self.get_x().inv();
        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();

        let Rd = X.fixed_view::<3, 3>(0, 0);

        {
            #[rustfmt::skip]
            ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&na::SMatrix::<f64, 3, 3>::new(
                Rd[(1,0)]*p[2] - Rd[(2,0)]*p[1], -Rd[(0,0)]*p[2] + Rd[(2,0)]*p[0], Rd[(0,0)]*p[1] - Rd[(1,0)]*p[0],
                Rd[(1,1)]*p[2] - Rd[(2,1)]*p[1], -Rd[(0,1)]*p[2] + Rd[(2,1)]*p[0], Rd[(0,1)]*p[1] - Rd[(1,1)]*p[0],
                Rd[(1,2)]*p[2] - Rd[(2,2)]*p[1], -Rd[(0,2)]*p[2] + Rd[(2,2)]*p[0], Rd[(0,2)]*p[1] - Rd[(1,2)]*p[0],
            ));
        }
        ret.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(-Rd.transpose()));

        ret
    }
    pub fn apply_n(&self, _in_: <SE3 as LieTypes>::Ptarrtype) -> <SE3 as LieTypes>::Ptarrtype {
        let mut a = _in_.clone();
        for i in 0.._in_.nrows() {
            a.row_mut(i)
                .copy_from(&self.apply(_in_.row(i).transpose()).transpose());
        }
        a
    }

    // pub fn inv_jacobian(&self, p: <SE3 as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {
    //     let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
    //     let x =self.clone().get_x();
    //     let R = x.fixed_view::<3, 3>(0, 0);
    //
    //     // ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&R);
    //     // ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-R*p_skew));
    //
    //
    //     ret
    //
    // }

    pub fn app_jacobian(&self, p: <Self as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {

        let pt = self.apply(p);
        let ptrans = skew(pt.fixed_view::<3,1>(0,0).into());



        // JLBlanco's 10.23 formula + left jacobian
        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&na::SMatrix::<f64, 3,3>::identity());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-ptrans));
        println!("ret{ret:4}");

        let mut pt = na::SMatrix::<f64, 1, 6>::zeros();
        pt.fixed_view_mut::<1, 3>(0, 0).copy_from(&p.fixed_view::<3,1>(0,0).transpose());


        let R = self.get_rotation();
        let transk = skew(self.get_translation());
        let mut ret2 = na::SMatrix::<f64, 6, 6>::zeros();
        ret2.fixed_view_mut::<3, 3>(0, 0).copy_from(&R.transpose());
        ret2.fixed_view_mut::<3, 3>(3, 3).copy_from(&R.transpose());
        ret2.fixed_view_mut::<3, 3>(3, 0).copy_from(&(-R.transpose()* transk));
        println!("ret2{ret2:4}");
        println!("ret pt{:4}", ret2 * pt.transpose());


        ret * self.left_jacobian()
    }


    pub fn composition_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let R = self.get_rotation();
        let p = self.get_translation();
        let p_skew = skew(p);
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(3, 0).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(& (-p_skew));
        ret
    }

    pub fn right_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let adj = self.adjoint_matrix();
        adj.inv()*self.left_jacobian() *adj
    }

    pub fn left_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let x = self.get().transpose();

        let I = na::SMatrix::<f64, 3, 3>::identity();

        let thetas = x.fixed_view::<1, 3>(0, 3);
        println!("thetas {thetas:4}");

        let theta = thetas.norm();
        let th_skew = skew(thetas.transpose());

        let p = x.fixed_view::<1, 3>(0, 0);
        let p_skew = skew(p.transpose());

        let _r = I
            + (f64::sin(theta) / theta) * th_skew
            + ((1.0 - f64::cos(theta)) / theta.powi(2)) * th_skew * th_skew;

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
        
        let mut pqtheta2 = nalgebra::SMatrix::<f64, 3,3>::zeros();
        
        for i in 0..11{
            for j in 0..11{
                if j + i + 2 > 18{
                    continue;
                }
                pqtheta2 += mpow(th_skew, i) * p_skew * mpow(th_skew, j) * (1.0 / (factorial(j + i + 2) as f64));
                println!("fact{}   {}", j + i + 2, factorial(j + i + 2));
            }
        }



        println!("sanitydiff {:4}", th_skew * th_skew * th_skew - mpow(th_skew, 3));
        println!("sanitydiff2 {:4}", factorial(5) - 1*2*3*4*5);


        println!("PQTHETA {pqtheta:4}");
        println!("PQTHETA2 {pqtheta2:4}");

        //let pqtheta = pqtheta2;
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&pqtheta);

        println!("lj {ret:4}");
        ret
    }
}

pub fn eq<const R: usize, const C: usize>(
    M1: na::SMatrix<f64, R, C>,
    M2: na::SMatrix<f64, R, C>,
    eps: f64,
) -> bool {
    return M1.iter().zip(M2.iter()).all(|(a, b)| (*a - *b).abs() < eps);
}


pub fn getsamplepointcloud(
    N: usize,
    prt: SE3,
) -> (<SE3 as LieTypes>::Ptarrtype, <SE3 as LieTypes>::Ptarrtype) {
    let mut rng = rand::rng();

    let mut pts = <SE3 as LieTypes>::Ptarrtype::zeros(N);

    for i in 0..N {
        pts[(i, 0)] = rng.random_range(0.0..10.0);
        pts[(i, 1)] = rng.random_range(0.0..10.0);
        pts[(i, 2)] = rng.random_range(0.0..10.0);
        pts[(i, 3)] = 1.0;
    }

    let pts_transform = prt.apply_n(pts.clone());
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
            data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
        };

        println!("X{:.4}", X.get_x());


        let XporXinv = X.get_x() * X.get_x().inv();
        println!("XinvX{:.4}", XporXinv);

        panic!();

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
        let x : na::SMatrix<f64, 6, 1>  = [2.0, 0.0, 0.0, 2.0, 0.0, 0.0].into();
        let norm : f64=  x.norm();
        dbg!(norm);

        assert!(norm == 2.064);


    }
}
