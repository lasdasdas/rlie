extern crate nalgebra;
extern crate num_traits;
extern crate typenum;

use std::collections::HashSet;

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
    fn log( _in : T)-> T; 
}


//pub type SOMatrix<T,  D > = na::Matrix<T, D, D, na::Owned<T, D, D>>;
//pub type SOCMatrix<T,  D > = na::Matrix<na::Complex<T>, D, D, na::Owned<na::Complex<T>, D, D>>;

pub type SOMatrix<T, const D: usize> = na::Matrix<T, D, D, na::Owned<T, na::Const<D>, na::Const<D>>>;
pub type SOCMatrix<T, const D: usize> = na::Matrix<na::Complex<T>, D, D, na::Owned<na::Complex<T>, D, D>>;



impl <M> SqMatrixTraits<SOMatrix::<f64,M>> for SOMatrix::<f64,M>
where
    M: na::DimMin<M, Output = M>,
    na::DefaultAllocator: na::allocator::Allocator<M, M>
        + na::allocator::Allocator<DimMinimum<M, M>>
        + na::allocator::Allocator<M>
        + na::allocator::Allocator<M>
        + na::allocator::Allocator<M, M>,
    {
    fn exp(in_ : SOMatrix<f64,M>)-> SOMatrix<f64,M>{
        return in_.exp();
    }

    fn inv(in_ : SOMatrix<f64,M>)-> SOMatrix<f64,M>{
        return in_.try_inverse().unwrap();
    }

    fn log(in_ : SOMatrix<f64,M>)-> SOMatrix<f64,M>{
        return inverseScalingSquaring(in_);
    }
}



impl <const M: usize, const N: usize> MatrixTraits<na::OMatrix::<f64,na::Const<M>,na::Const<N>>> for na::OMatrix::<f64,na::Const<M>,na::Const<N>>
    {
    fn identity()-> na::OMatrix::<f64, na::Const<M>,na::Const<N>>{
        return na::OMatrix::<f64, na::Const<M>,na::Const<N>>::identity();
    }

    fn zeros()-> na::OMatrix::<f64, na::Const<M>,na::Const<N>>

    {
        return na::OMatrix::<f64, na::Const<M>,na::Const<N>>::zeros();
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

      //f64 : Mul<Self::Xtype, Output=Self::Xtype>,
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
      f64: Mul<Self::Xtype, Output=Self::Xtype>,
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


        let mut q :f64 = 1.0;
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
pub struct SE3   { pub data:  na::SMatrix<f64, 6, 1>  }

impl LieTypes for SE3{
    type Xtype    = SOMatrix<f64, na::Const<4>>;
    type Thattype = SOMatrix<f64, na::Const<4>>;
    type Ttype    = na::OMatrix<f64, na::Const<6>,na::Const<1>>;
    type Pttype   = na::OMatrix<f64, na::Const<4>,na::Const<1>>;

}

pub struct SO<const N: usize>  { pub data:  na::SMatrix<f64, N, 1>  }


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



fn norm1<const N: usize>(A: SOCMatrix<f64, na::Const<N>> ) -> f64{
    let mut max = 0.0_f64;
    //TODO review cols vs rows
    for i in 0..A.ncols() {
        let val = A.column(i).map(|x| x.norm()).sum();
        max =  max.max(val)
    }
    return max;
}




pub fn generic_schur<T: na::ComplexField + Copy, const D: usize> (A: na::SMatrix<T,D,D> )
-> (na::SMatrix<T,D,D> , na::SMatrix<T,D,D>)
{
    let Ac = na::DMatrix::<T>::from_iterator(D, D, 
        A.iter().map(|&x| x)
    );
    
    //TODO: do check
    let (q1,t1) = Ac.schur().unpack();

    let T = na::SMatrix::<T,D,D>::from_iterator_generic(na::Const::<D>, na::Const::<D>, 
        t1.iter().map(|&x| x)
    );

    let Q = na::SMatrix::<T,D,D>::from_iterator_generic(na::Const::<D>, na::Const::<D>, 
        q1.iter().map(|&x| x)
    );
    return (Q,T)
}

pub fn matrixsqroot<const D: usize, T: na::ComplexField + Copy >(Ac: na::SMatrix<T,D,D> ) -> na::SMatrix<T,D,D>{

    let (Q, T) = generic_schur(Ac);

    // TODO, use map diagonal?
    //let mut U =  na::SMatrix::<T,D,D>::from_diagonal(T.diagonal().map(|x| x.sqrt()));
    let mut U = na::SMatrix::<T,D,D>::identity();
    for i in 0..D  {
        U[(i,i)] = T[(i,i)].sqrt();
    }

    for j in 1..D  {
        for i in 0..j  {
            let mut acc = T::zero();
                for k in i+1..j-1 {
                    acc += U[(i,k)]*U[(k,j)];
                }
            U[(i,j)] =  (T[(i,j)] - acc) / (U[(i,i)] + U[(j,j)]);
        }
    }
    return Q * U * Q.adjoint();
}

pub fn rmfun<const D: usize> (A: na::SMatrix<na::Complex<f64>,D,D>, m: usize )
-> na::SMatrix<na::Complex<f64>,D,D> {

    // https://pomax.github.io/bezierinfo/legendre-gauss.html
    // or
    // TABLE OF THE ZEROS OF THE LEGENDRE POLYNOMIALS
    // OF ORDER 1-16 AND THE WEIGHT COEFFICIENTS
    // FOR GAUSS' MECHANICAL QUADRATURE
    // FORMULA
    // ARNOLD N. LOWAN, NORMAN DAVIDS AND ARTHUR LEVENSON
    
    // alpha are weights
    let alpha_lut: Vec<Vec<f64>> = vec![
        vec![1.0, 1.0],
        vec![0.8888888888888888, 0.5555555555555556, 0.5555555555555556,],
        vec![0.6521451548625461, 0.6521451548625461, 0.3478548451374538, 0.3478548451374538,],
        vec![0.5688888888888889, 0.4786286704993665, 0.4786286704993665, 0.2369268850561891,
             0.2369268850561891,],
        vec![0.3607615730481386, 0.3607615730481386, 0.4679139345726910, 0.4679139345726910, 
             0.1713244923791704, 0.1713244923791704,],
        vec![0.4179591836734694, 0.3818300505051189, 0.3818300505051189, 0.2797053914892766, 
             0.2797053914892766, 0.1294849661688697, 0.1294849661688697,],
        vec![0.3626837833783620, 0.3626837833783620, 0.3137066458778873, 0.3137066458778873,
             0.2223810344533745, 0.2223810344533745, 0.1012285362903763, 0.1012285362903763],
    ];
    // Beta are nodes
    let beta_lut: Vec<Vec<f64>> = vec![
        vec![-0.5773502691896257, 0.5773502691896257,],
        vec![0.0000000000000000, -0.7745966692414834, 0.7745966692414834,],
        vec![-0.3399810435848563, 0.3399810435848563, -0.8611363115940526, 0.8611363115940526,],
        vec![0.0000000000000000, -0.5384693101056831, 0.5384693101056831, -0.9061798459386640,
             0.9061798459386640,],
        vec![0.6612093864662645, -0.6612093864662645, -0.2386191860831969, 0.2386191860831969,
            -0.9324695142031521, 0.9324695142031521,],
        vec![0.0000000000000000, 0.4058451513773972, -0.4058451513773972, -0.7415311855993945,
             0.7415311855993945, -0.9491079123427585, 0.9491079123427585,],
        vec![-0.1834346424956498, 0.1834346424956498, -0.5255324099163290, 0.5255324099163290,
             -0.7966664774136267, 0.7966664774136267, -0.9602898564975363, 0.9602898564975363],
    ];



    // Lut starts at m = 2
    let alpha = &alpha_lut[m-2];
    let beta = &beta_lut[m-2];

  
    //https://math.stackexchange.com/questions/1544918/gaussian-quadrature-with-a-to-0-1-reference-domain-instead-of-a-1-1-ref
    // from domain [-1, 1] -> +1 [0, 2] - > *0.5 [0,1]
    let mut acc = na::SMatrix::<na::Complex<f64>,D,D>::zeros();
    for i in 0..m {
        acc = acc + A.scale( 0.5 * alpha[i])  
             * ( na::SMatrix::<na::Complex<f64>,D,D>::identity() + A.scale(0.5*beta[i] + 0.5)).try_inverse().unwrap();
    }

    return acc;

}
pub fn inverseScalingSquaring<const D: usize>(A: na::SMatrix<f64,D,D> ) -> na::SMatrix<f64,D,D>{
    let mut k = 0;
    let mut m = 0;
    let mut p = 0;

    let thetas: Vec<f64> = vec![
        1.10e-5, 1.82e-3, 1.62e-2, 5.39e-2, 1.14e-1, 1.87e-1, 2.64e-1, 3.40e-1, 4.11e-1, 4.75e-1];


    let Ac  = na::SMatrix::<na::Complex<f64>,D,D>::from_iterator(
        A.iter().map(|&x| na::Complex::new(x, 0.0)), 
    );

    let mut T = na::SMatrix::<na::Complex<f64>,D,D>::zeros();
    let mut Q = na::SMatrix::<na::Complex<f64>,D,D>::zeros();
    (Q,T) = generic_schur(Ac);

    loop {
        let tau = norm1(T - na::SMatrix::<na::Complex<f64>,D,D>::identity());
        let tauH = tau / 2.0;
        if tau < thetas[6]{
            p += 1;
            let j1 = (2..=6).find(|&i| tau  <= thetas[i]).unwrap_or(6);
            let j2 = (2..=6).find(|&i| tauH <= thetas[i]).unwrap_or(2);

            if j1 - j2 <= 1 || p == 2 {
                m = j1;
                break;
            }
        } 
        T = matrixsqroot(T);
        k += 1;
    }

    let U = rmfun(T - na::SMatrix::<na::Complex<f64>,D,D>::identity(), m);
    let ret =  Q.scale(f64::from(2_u16.pow(k))) * U * Q.adjoint();

    return na::SMatrix::<f64,D,D>::from_iterator(ret.iter().map(|&x| x.re));
}
