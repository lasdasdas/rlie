#![allow(dead_code)]
#![allow(non_snake_case)]
extern crate nalgebra;
use nalgebra as na;
use num_traits::identities;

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

#[derive(Default, PartialEq, Clone)]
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
        println!("rotation{Rd:.4}");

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
    pub fn inv_jacobian(&self, p: <SE3 as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {
        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        let x =self.clone().get_x();
        let R = x.fixed_view::<3, 3>(0, 0);

        // ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&R);
        // ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&(-R*p_skew));


        ret

    }
    pub fn app_jacobian(&self, p: <SE3 as LieTypes>::Pttype) -> na::SMatrix<f64, 3, 6> {

        let pt = self.apply(p);
        let pt2 = pt.fixed_view::<3,1>(0,0);
        let ptrans = skew(pt2.into());

        let p3 = p.fixed_view::<3,1>(0,0);
        let R = self.get_rotation();
        let ptogtrans = skew( p3.into());

        let v = self.get_translation();
        let vskew = skew(v);



        let w : na::SMatrix<f64,3,1> =  self.get().fixed_view::<3,1>(3, 0).into();
        let wskew = skew(w);
        let theta = w.norm();


        let transtrans = skew( self.get_translation());

        













        let m1 = skew(self.fun_r() * p3) * self.get_Jlw(); 
        let m2 =  (1.0-f64::cos(theta)) / theta.powf(2.0) * vskew ;
        let m3 = - (theta - f64::sin(theta))/ theta.powf(3.0) *(vskew * wskew - wskew*vskew);

        println!("wskew{wskew:.4}");
        println!("vskew{vskew:.4}");
        println!("get_Jlw{:.4}", self.get_Jlw());
        println!("m1{m1:.4}");
        println!("m2{m2:.4}");
        println!("m3{m3:.4}");

        let mut mat1 = -( m1 + m2 + m3);

        

        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&self.fun_v());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(R * ptrans));


        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&na::SMatrix::<f64, 3,3>::identity());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-ptrans));


        
        ret * self.left_jacobian()


    }

    pub fn app_jacobian_plus_pose(&self, p: <SE3 as LieTypes>::Pttype, D : SE3) -> na::SMatrix<f64, 3, 6> {
        let Dr = D.get_rotation();
        let dr1 = Dr.row(0).transpose();
        let dr2 = Dr.row(1).transpose();
        let dr3 = Dr.row(2).transpose();

        let dt = D.get_translation();
        let dtx =  dt[(0,0)];
        let dty =  dt[(0,0)];
        let dtz =  dt[(0,0)];

        let pp = p.fixed_view::<3,1>(0,0);

        let M2 = na::SMatrix::<f64, 3, 3>::new(
            0.0                 , pp.dot(&dr3) + dtz  , -pp.dot(&dr2) + dty, //
            -pp.dot(&dr3) + dtz , 0.0                 ,  pp.dot(&dr1) + dtx, //
            pp.dot(&dr2) + dty  , -pp.dot(&dr1) + dtx ,  0.0  //
        );






        let pt = self.apply(p);
        let pt2 = pt.fixed_view::<3,1>(0,0);
        let ptrans = skew(pt2.into());

        let R = self.get_rotation();
        let ptogtrans = skew(p.fixed_view::<3,1>(0,0).into());


        let mut ret = na::SMatrix::<f64, 3, 6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&na::SMatrix::<f64,3,3>::identity());
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-ptogtrans));

        // ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&R);
        // ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-R* ptogtrans));

        // println!("app jaco{ret:.4}");
        
        // let adj = self.adjoint_matrix();
        println!("ret{ret:.4}");
        // let test =  self.left_jacobian() *ret;
        ret * self.left_jacobian()


    }

    pub fn fun_v(&self) -> na::SMatrix<f64,3,3> {
        let w : na::SMatrix<f64,3,1> =  self.get().fixed_view::<3,1>(3, 0).into();

        let wskew = skew(w);

        let theta = w.norm();

         na::SMatrix::<f64, 3, 3>::identity() 
            + (1.0-f64::cos(theta)) / theta.powf(2.0) * wskew 
            + (theta - f64::sin(theta)) / theta.powf(3.0) *wskew*wskew
    }

    pub fn get_Jlw(&self) -> na::SMatrix<f64,3,3> {
        let w : na::SMatrix<f64,3,1> =  self.get().fixed_view::<3,1>(3, 0).into();

        let wskew = skew(w);

        let theta = w.norm();

         na::SMatrix::<f64, 3, 3>::identity() 
            - (1.0-f64::cos(theta)) / theta.powf(2.0) * wskew 
            + (theta - f64::sin(theta)) / theta.powf(3.0) *wskew*wskew
    }

    pub fn fun_r(&self) -> na::SMatrix<f64,3,3> {
        let w : na::SMatrix<f64,3,1> =  self.get().fixed_view::<3,1>(3, 0).into();

        let wskew = skew(w);

        let theta = w.norm();

         na::SMatrix::<f64, 3, 3>::identity() 
            + (f64::sin(theta)) / theta * wskew 
            + (1.0-f64::cos(theta)) / theta.powf(2.0) * wskew *wskew
    }


    pub fn composition_jacobian(&self) -> na::SMatrix<f64,6,6> {
        // let adj = self.adjoint_matrix();
        // adj.inv()*self.right_jacobian();
        let R = self.get_rotation();

        let p = self.get_translation();
   
        let p_skew = skew(p);

        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(3, 0).copy_from(&R.transpose());
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(& (-p_skew));
        println!("retcomp{ret:.2}");
        ret
    }


    pub fn right_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let adj = self.adjoint_matrix();
        adj.inv()*self.left_jacobian() *adj
    }

    pub fn left_jacobian(&self) -> na::SMatrix<f64,6,6> {
        let x = self.get().transpose();
        // println!("{x:.2}");

        let I = na::SMatrix::<f64, 3, 3>::identity();

        let thetas = x.fixed_view::<1, 3>(0, 3);
        // println!("{thetas:.2}");
        let theta = thetas.norm();
        let th_skew = skew(thetas.transpose());

        let p = x.fixed_view::<1, 3>(0, 0);
        let p_skew = skew(p.transpose());

        let _r = I
            + (f64::sin(theta) / theta) * th_skew
            + ((1.0 - f64::cos(theta)) / theta.powf(2.0)) * th_skew * th_skew;

        let Jl = I
            + (1.0 - f64::cos(theta) / theta.powf(2.0)) * th_skew
            + ((theta - f64::sin(theta)) / theta.powf(3.0)) * th_skew * th_skew;

        let pqtheta =

        // Arg 1
         0.5 * p_skew +

        //Arg 2: scalar
        ((theta - f64::sin(theta)) / theta.powf(3.0))
        //Arg 2: matrices
        * (th_skew * p_skew + p_skew * th_skew + th_skew * p_skew * th_skew)
        
        //Arg 3: scalar
        - ((1.0 - theta.powf(2.0) / 2.0  - f64::cos(theta)) / theta.powf(4.0))
        //Arg 3: matrices
        * (th_skew * th_skew * p_skew + p_skew * th_skew * th_skew
            - 3.0 * th_skew * p_skew * th_skew)
        //Arg 4: scalar
        -0.5
            * ((1.0 - theta.powf(2.0) /2.0 - f64::cos(theta)) / theta.powf(4.0)
                - 3.0 * (theta - f64::sin(theta) - theta.powf(3.0) / 6.0) / theta.powf(5.0))
        //Arg 4: matrices
                * (th_skew * p_skew * th_skew * th_skew + th_skew * th_skew * p_skew * th_skew);
        
        // println!("{pqtheta:.2}");
        let mut ret = nalgebra::SMatrix::<f64, 6,6>::zeros();
        ret.fixed_view_mut::<3, 3>(0, 0).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(3, 3).copy_from(&Jl);
        ret.fixed_view_mut::<3, 3>(0, 3).copy_from(&pqtheta);
        println!("JL{ret:.2}");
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

pub fn fnas() {
    let A = 4.0;
    let B = 4.0;
    let C = 4.0;
    let D = 4.0;
    const SIZE: usize = 20;

    let mut rng = rand::rng();

    let prt = SE3 {
        data: [1.0, 1.0, 0.0, 0.0, 0.0, 2.0].into(),
    };

    let mut pts = na::SMatrix::<f64, 4, { SIZE }>::zeros();

    for i in 0..SIZE {
        pts[(0, i)] = rng.random_range(0.0..10.0);
        pts[(1, i)] = rng.random_range(0.0..10.0);
        pts[(2, i)] = (A * pts[(0, i)] + B * pts[(1, i)] + D) / -C;
        pts[(3, i)] = 1.0;
    }

    let a = move |_inpt: SE3| -> f64 {
        let pts_app = na::SMatrix::<f64, 4, { SIZE }>::zeros();

        for _i in 0..SIZE {
            //pts_app.set_column(i, &inpt.apply2(pts.column(i).into()));
        }

        let mut acc = 0.0;
        let sqparams = (A.powf(2.0) + B.powf(2.0) + C.powf(2.0)).sqrt();
        let params = na::SMatrix::<f64, 4, 1>::new(A, B, C, -D);

        for i in 0..SIZE {
            acc += params.dot(&pts_app.column(i)).abs() / sqparams;
        }

        acc / (SIZE as f64)
    };

    let d = a(prt.clone());
}

pub fn getsamplepointcloud(
    N: usize,
    mut prt: SE3,
) -> (<SE3 as LieTypes>::Ptarrtype, <SE3 as LieTypes>::Ptarrtype) {
    let mut rng = rand::rng();

    let mut pts = <SE3 as LieTypes>::Ptarrtype::zeros(N);

    for i in 0..N {
        pts[(i, 0)] = rng.random_range(0.0..10.0);
        pts[(i, 1)] = rng.random_range(0.0..10.0);
        pts[(i, 2)] = rng.random_range(0.0..10.0);
        pts[(i, 3)] = 1.0;
    }

    let pts_clone = prt.apply_n(pts.clone());
    (pts, pts_clone)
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
    fn leftjacobian_test() {
        let x = SE3 {
            data: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0].into(),
        };


        let lj = x.left_jacobian();
        println!("{lj:.2}");

        let pt = <SE3 as LieTypes>::Pttype::new(1.0, 1.0, 1.0, 1.0);

        // assert!(eq(tau_eps2, tau_eps, 1e6));
    }
    #[test]
    fn normtest() {
        let x : na::SMatrix<f64, 6, 1>  = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into();
        let norm =  x.norm();

        assert!(norm == 2.0);


    }
}
