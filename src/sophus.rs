extern crate nalgebra;
extern crate num_traits;
extern crate typenum;

use std::collections::HashSet;
use std::cmp;

use nalgebra as na;
use std::ops::Neg;
use std::ops::Mul;
use std::ops::MulAssign;
use std::ops::Add;
use std::ops::AddAssign;
use std::ops::Sub;
use nalgebra::DimMinimum;


// Minimum matrix requirement trait
pub trait MatrixTraits<T> {
    fn identity()-> T; 
    fn zeros()-> T; 
}

// Minimum matrix requirement trait - square matrices
pub trait SqMatrixTraits<T> {
    fn exp( _in : T)-> T; 
    fn inv( _in : T)-> T; 
}


pub type SOMatrix<T,  D > = na::Matrix<T, D, D, na::Owned<T, D, D>>;


impl <M> SqMatrixTraits<SOMatrix::<f32,M>> for SOMatrix::<f32,M>
where
    M: na::DimMin<M, Output = M>,
    na::DefaultAllocator: na::allocator::Allocator<M, M>
        + na::allocator::Allocator<DimMinimum<M, M>>
        + na::allocator::Allocator<M>
        + na::allocator::Allocator<M>
        + na::allocator::Allocator<M, M>,
    {
    fn exp(in_ : SOMatrix<f32,M>)-> SOMatrix<f32,M>{
        return in_.exp();
    }

    fn inv(in_ : SOMatrix<f32,M>)-> SOMatrix<f32,M>{
        return in_.try_inverse().unwrap();
    }
}

impl <const M: usize, const N: usize> MatrixTraits<na::OMatrix::<f32,na::Const<M>,na::Const<N>>> for na::OMatrix::<f32,na::Const<M>,na::Const<N>>
    {
    fn identity()-> na::OMatrix::<f32, na::Const<M>,na::Const<N>>{
        return na::OMatrix::<f32, na::Const<M>,na::Const<N>>::identity();
    }

    fn zeros()-> na::OMatrix::<f32, na::Const<M>,na::Const<N>>

    {
        return na::OMatrix::<f32, na::Const<M>,na::Const<N>>::zeros();
    }
}



pub trait LieTypes : 
where  
      Self::Xtype    : Mul<Self::Xtype, Output=Self::Xtype>,
      Self::Thattype    : Mul<Self::Xtype, Output=Self::Xtype>,

      Self::Xtype    : Mul<Self::Thattype, Output=Self::Xtype>,

      Self::Thattype : Mul<Self::Pttype, Output=Self::Pttype>,
      Self::Thattype : Mul<Self::Thattype, Output=Self::Thattype>,



      Self::Xtype : Mul<Self::Pttype, Output=Self::Pttype>,

      //f32 : Mul<Self::Xtype, Output=Self::Xtype>,
       <Self as LieTypes>::Xtype: MulAssign,
       //<Self as LieTypes>::Xtype: Neg<Output=Self::Xtype>
       Self::Xtype: Neg<Output=Self::Xtype>,

      Self::Thattype : From<Self::Xtype>,
      Self::Xtype : From<Self::Thattype>,

      Self::Xtype    : Add<Self::Xtype, Output=Self::Xtype>,
      Self::Xtype    : AddAssign<Self::Xtype>,
      Self::Xtype    : Sub<Self::Xtype, Output=Self::Xtype>,
      Self::Thattype : Add<Self::Thattype, Output=Self::Thattype>,
      Self::Thattype : Copy,
      Self::Xtype : Copy,

      Self::Thattype  : Copy,
      Self::Thattype : MatrixTraits<Self::Thattype> + SqMatrixTraits<Self::Thattype> ,

      Self::Xtype : MatrixTraits<Self::Xtype> + SqMatrixTraits<Self::Xtype> ,

      Self::Xtype : From<Self::Thattype>,
      Self::Thattype : From<Self::Xtype>,

      //Self::Xtype : From<Self::Ttype>,
      //Self::Ttype : From<Self::Xtype>,


{
    // X belongs in the manifold space SE(3) 4x4
    type Xtype;

    // X belongs in the tangent space space SE(3) 4x4
    type Thattype;

    // X belongs in the tangent space SE(3) R6
    type Ttype;
    type Pttype;
}

// User implemented
pub trait LieCommonS : LieTypes{
    fn get(& self) -> Self::Ttype;
    fn set(&mut self, a : Self::Ttype) ->();
    fn hat(a: Self::Ttype) -> Self::Thattype;
    fn vee( a: Self::Thattype) -> Self::Ttype;
}

pub trait LieCommon : LieCommonS + LieTypes
where
      f32: Mul<Self::Xtype, Output=Self::Xtype>,
    {
    fn exp( _in_: Self::Thattype) -> Self::Xtype{
        return Self::Thattype::exp(_in_).into();
    }

    fn Exp( in_ : Self::Ttype) -> Self::Xtype{
        return Self::Thattype::exp(Self::hat(in_)).into();
    }

    fn log( _in_:  Self::Xtype) -> Self::Thattype{
        let mut m =  Self::Xtype::zeros();
        let i_m =  Self::Xtype::identity();
        let mut imb_iter =  i_m - _in_;
        let imb_og = i_m - _in_;


        let mut q :f32 = 1.0;
        for _i in 1..400000  {
            m +=  (1.0 / q) * imb_iter;
            imb_iter *= imb_og;
            q += 1.0;
        }
        return (-m).into();
    }

    fn Log( _in_:  Self::Xtype) -> Self::Ttype{
        return Self::vee(Self::log(_in_).into());
    }

    fn get_that(&self) -> Self::Thattype{
        return Self::hat(self.get());
    }

    fn get_x(&self) -> Self::Xtype{
        return Self::exp(Self::hat(self.get()));
    }

    fn get_t(&self) -> Self::Ttype{
        return self.get();
    }

    // Eqn 25
    fn right_plus(x: Self::Xtype, x_tau: Self::Ttype) -> Self::Xtype{
        return x * Self::Exp(x_tau);
    }

    // Eqn 26
    fn right_minus( y: Self::Xtype, x: Self::Xtype) -> Self::Ttype{
        return Self::Log(Self::Xtype::inv(x) * y);
    }

    // Eqn 27
    fn left_plus( eps_tau: Self::Ttype, x: Self::Xtype) -> Self::Xtype{
        return  Self::Exp(eps_tau) * x;
    }

    // Eqn 28
    fn left_minus(y: Self::Xtype, x: Self::Xtype) -> Self::Ttype{
        return Self::Log(y * Self::Xtype::inv(x));
    }

    // Eqn 29
    fn adjoint_at_x(x: Self::Xtype) -> Self::Thattype{ // TODO: the log of x might be wrong
        return (x * Self::log(x) * Self::Xtype::inv(x)).into();
    }



    //fn Log(&self) -> Self::Xtype{
        //return Self::exp(Self::hat(self.get())).into();
    //}

    //fn Exp(&mut self, _in_: Self::Ttype) -> Self::Xtype{
        //return Self::Thattype::exp(_in_).into();
    //}

    //fn Log(&mut self, _in_: Self::Xtype) -> Self::Ttype{
        //return Self::Thattype::inv(Self::Thattype::exp(Self::hat(_in_)).into()).into();
    //}

    fn apply(&mut self, _in_: Self::Pttype) -> Self::Pttype{
        return Self::exp(Self::hat(self.get())) * _in_;
    }
}




#[derive(Default)]
pub struct SE3   { pub data:  na::SMatrix<f32, 6, 1>  }

impl LieTypes for SE3{
    type Xtype    = SOMatrix<f32, na::Const<4>>;
    type Thattype = SOMatrix<f32, na::Const<4>>;
    type Ttype    = na::OMatrix<f32, na::Const<6>,na::Const<1>>;
    type Pttype   = na::OMatrix<f32, na::Const<4>,na::Const<1>>;

}

pub struct SO<const N: usize>  { pub data:  na::SMatrix<f32, N, 1>  }


impl LieCommonS for SE3 {
    fn get(& self) -> Self::Ttype{
        self.data
    }


    fn hat( a: Self::Ttype) -> Self::Thattype{
        return Self::Thattype::new(  0.0, -a[2],  a[1],  a[3],
                                    a[2],   0.0, -a[0],  a[4],
                                   -a[1],  a[0],   0.0,  a[5],
                                     0.0,   0.0,   0.0,  0.0); // Maybe 0
    }

    fn vee( a: Self::Thattype) -> Self::Ttype{
        return Self::Ttype::new( a[(1,2)], a[(2,0)], a[(1,0)],  
                                 a[(3,0)], a[(3,1)], a[(3,2)],);
    }
    fn set(&mut self, a :  Self::Ttype) ->(){
        self.data =  a;
    }
}
impl LieCommon for SE3{}

pub type SOMatrix4x4 = SOMatrix::<f64, na::Const<4>>;
pub type SOCMatrix4x4 = SOMatrix::<na::Complex<f64>, na::Const<4>>;

fn eq9dot5(T: SOMatrix4x4 ,U: SOMatrix4x4 , Ustar: SOMatrix4x4){
    let n = 4;


    let q: Vec<i32> = Vec::new();
    let mut sq = HashSet::<u32>::new();

    let eig = T.complex_eigenvalues();

    for _i in 1..n  {
    }



}

fn eq9dot3(T: SOMatrix4x4 ,U: SOMatrix4x4 , Ustar: SOMatrix4x4){
    let n = 4;


    let q: Vec<i32> = Vec::new();
    let mut sq = HashSet::<u32>::new();

    let eig = T.complex_eigenvalues();

    for _i in 1..n  {
    }



}
fn norm1(A: SOCMatrix4x4 ) -> f64{
    let mut max = 0.0_f64;

    for i in 0..A.nrows() {
        let val = A.row(i).map(|x| x.norm()).sum();
        max =  max.max(val)
        
    }
    return max;
}

pub fn matrixsqroot(Ac: SOCMatrix4x4 )->SOCMatrix4x4{

    let (Q, T) = Ac.schur().unpack();

    let n = 4;
    let mut U = SOCMatrix4x4::identity();

    println!("qmatrix{}", Q);
    println!("{}", T);
    for i in 0..n  {
        U[(i,i)] = T[(i,i)].sqrt();
    }

  //for i in 0..n  {
        //for j in 0..n  {
            //U[(i,j)] = T[(i,j)].sqrt();
        //}
    //}

    for j in 1..n  {
        for i in 0..j  {
            let mut acc = na::Complex::new(0.0, 0.0);
                for k in (i+1..j-1) {
                    acc += U[(i,k)]*U[(k,j)];
                }
            U[(i,j)] =  (T[(i,j)] - acc) / (U[(i,i)] + U[(j,j)]);
        }
    }
    return Q * U * Q.adjoint();
    //return SOMatrix4x4::from_iterator(
        //(Q * U * Q.adjoint()).iter().map(|&x| x.re),
    //);
}

pub fn rmfun(A: SOCMatrix4x4 )->SOCMatrix4x4{

    static X: [f64; 6] = [
    0.0,
    0.1488743389,
    0.4333953941,
    0.6794095682,
    0.8650633666,
    0.9739065285,
    ];

    static W: [f64; 6] = [
        0.0,
        0.2955242247,
        0.2692667193,
        0.2190863625,
        0.1494513491,
        0.0666713443,
    ];

    let mut acc = SOCMatrix4x4::zeros();
    for i in 1..6 {
        acc = acc +   A.scale(X[i])  * (A.scale(W[i])).try_inverse().unwrap();
    }

    return acc;

}
pub fn inverseScalingSquaring(A: SOMatrix4x4 ){
    let mut k = 0;
    let mut it0 = 0;
    let mut p = 0;

    let thetas: [f64; 9] = [
    1.10e-5, 1.82e-3, 1.62e-2, 5.39e-2, 1.14e-1, 1.87e-1, 2.64e-1, 3.40e-1, 4.11e-1,];

    let Ac  = SOCMatrix4x4::from_iterator(
        A.iter().map(|&x| na::Complex::new(x, 0.0)),
    );

    let mut T = SOCMatrix4x4::zeros();
    let mut Q = SOCMatrix4x4::zeros();
    (Q,T) = Ac.schur().unpack();


    loop {


        let tau = norm1(T - SOCMatrix4x4::identity()); // minus I;
        println!("{}", k);
        if tau < thetas[7]{
            p += 1;
            let j1 = (3..=7).find(|&i| tau <= thetas[i]).unwrap_or(7);
            let j2 = (3..=7).rfind(|&i| tau <= thetas[i]).unwrap_or(3);
            if j2 - j1 <= 1 || p == 2 {
                //m = j1;
                break;
            }
        }
        T = matrixsqroot(T);
        k += 1;
    }
    let U = rmfun(T - SOCMatrix4x4::identity());
    let ret =  Q.scale(f64::from(2_u16.pow(k))) * U * Q.adjoint();
    println!("{}", ret);

}
