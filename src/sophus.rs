extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;
use std::ops::Mul;
use std::ops::Add;



trait IsNaNumeric: na::Scalar +
                   Clone +
                   PartialEq +
                   num_traits::Zero +
                   num_traits::Signed
 {}

trait MatrixTraits<T> {
    fn identity()-> T; 
    fn zeros()-> T; 
    fn exp(&mut self,)-> T; 
}


impl<const M: usize ,const N: usize> MatrixTraits<na::SMatrix::<f32, M,N>> for na::SMatrix::<f32, M,N> {
    fn identity()-> na::SMatrix::<f32, M,N>{
        na::SMatrix::<f32, M,N>::identity()
    }

    fn zeros()-> na::SMatrix::<f32, M,N>{
        na::SMatrix::<f32, M,N>::zeros()
    }

    fn exp(&mut self,)-> na::SMatrix::<f32, M,N>{
        self.exp()
    }
}


pub trait LieTypes
where  
      Self::Xtype    : Mul<Self::Xtype, Output=Self::Xtype>,
      Self::Thattype : Mul<Self::Thattype, Output=Self::Thattype>,

      Self::Xtype    : Add<Self::Xtype, Output=Self::Xtype>,
      Self::Thattype : Add<Self::Thattype, Output=Self::Thattype>,

      Self::Thattype  : Copy,
      Self::Thattype : MatrixTraits<Self::Thattype>
{
    // X belongs in the manifold space SE(3) 4x4
    type Xtype;

    // X belongs in the tangent space space SE(3) 4x4
    type Thattype;

    // X belongs in the tangent space SE(3) R6
    type Ttype;
    type Pttype;
}

pub trait LieCommonS : LieTypes{
    fn get(&mut self) -> Self::Ttype;
}

pub trait LieCommon : LieCommonS + LieTypes{
    fn exp(_in_: Self::Thattype) -> Self::Xtype{
        return _in_.clone().exp()
    }
}

pub trait LieSpecific : LieCommonS + LieCommon + LieTypes
{
    fn hat(&mut self, a: Self::Ttype) -> Self::Thattype;
    fn vee(&mut self, a: Self::Thattype) -> Self::Ttype;
}

struct LieNalg<const M: usize, const N: usize, const J: usize>{
    data: na::SMatrix<f32, N,1>,
}

impl<const M: usize, const N: usize, const J: usize> LieNalg::<M,N,J>{
    //const M: usize = M;
    //const N: usize = N;
    //const J: usize = J;
}

impl<const N: usize, const M: usize, const J: usize> Default for LieNalg::<M,N,J>{
    fn default() -> Self { LieNalg::<M,N,J>{ data: na::SMatrix::<f32,N,1>::identity()} }
}

//impl<const N: usize, const M: usize, const J: usize> LieTypes for LieNalg::<M,N,J>{
    //type Xtype    = na::SMatrix<f32, M,M>;
    //type Thattype = na::SMatrix<f32, M,M>;
    //type Ttype    = na::SMatrix<f32, N,1>;
    //type Pttype   = na::SMatrix<f32, M,1>;
//}

//impl<const M: usize, const N: usize, const J: usize> LieCommonS for LieNalg::<M,N,J>{
    //fn get(&mut self) -> Self::Ttype{
        //self.data}
//}

//impl<const M: usize, const N: usize, const J: usize> LieCommon for LieNalg::<M,N,J>{
    //fn exp(&mut self, _in_: Self::Thattype) -> Self::Thattype{
        //unimplemented!();
    //}
//}

    //fn hat(&mut self, a: Self::Ttype) -> Self::Thattype{
        //return Self::Thattype::new(  0.0, -a[2],  a[1],  a[3],
                                    //a[2],   0.0, -a[0],  a[4],
                                   //-a[1],  a[0],   0.0,  a[5],
                                     //0.0,   0.0,   0.0,   1.0); // Maybe 0
    //}

    //fn vee(&mut self, a: Self::Thattype) -> Self::Ttype{
        //return Self::Ttype::new( a[(1,2)], a[(2,0)], a[(1,0)],  
                                 //a[(3,0)], a[(3,1)], a[(3,2)],);
    //}



impl <T> LieCommon for T
where T : LieTypes,
      T: LieCommonS,
      //<T as LieTypes>::Ttype: Mul

{
    fn exp(_in_: Self::Thattype) -> Self::Xtype{
    }
}


#[derive(Default)]
pub struct PP   { data:  na::SMatrix<f32, 6, 1>  }

impl LieTypes for PP{
    type Xtype    = na::SMatrix<f32, 4,4>;
    type Thattype = na::SMatrix<f32, 4,4>;
    type Ttype    = na::SMatrix<f32, 6,1>;
    type Pttype   = na::SMatrix<f32, 2,1>;

}


impl LieCommonS for PP {
    fn get(&mut self) -> Self::Ttype{
        self.data
    }
}

//impl<const M: usize, const N: usize, const J: usize> LieCommonS for LieNalg::<M,N,J>{
//}
//impl LieCommonS for PP{
    //fn get(&mut self) -> Self::Ttype{

    //}
//}

//impl<const N: usize, const M: usize, const J: usize> Default for LieNalg::<M,N,J>{
    //fn default() -> Self { LieNalg::<M,N,J>{ data: na::SMatrix::<f32,N,1>::identity()} }
//}


//impl<const M: usize, const N: usize, const J: usize> LieNalg::<M,N,J>{
    //const M: usize = M;
    //const N: usize = N;
    //const J: usize = J;
//}


//impl<const N: usize, const M: usize, const J: usize> LieTypes for LieNalg::<M,N,J>{
    //type Xtype    = na::SMatrix<f32, M,M>;
    //type Thattype = na::SMatrix<f32, M,M>;
    //type Ttype    = na::SMatrix<f32, N,1>;
    //type Pttype   = na::SMatrix<f32, M,1>;
//}

//impl<const M: usize, const N: usize, const J: usize> LieCommon for LieNalg::<M,N,J>{
    //fn get(&mut self) -> Self::Ttype{
        //self.data
    //}
    //fn exp(&mut self, _in_: Self::Thattype) -> Self::Thattype{
        //unimplemented!();
    //}
//}


