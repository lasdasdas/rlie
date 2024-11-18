
extern crate nalgebra;
extern crate num_traits;
use std::ops::Mul;
use nalgebra as na;

// The first trait would be just to define a setter and getter
// for the data of a struct. Ideally it remains "unimplemented"
trait FirstO{
    type Xtype;
    type Ptype;
    fn get(&mut self) -> Self::Xtype;
    fn set(&mut self,  in_: Self::Xtype) -> ();
}

// This trait has a bunch of boilerplate implementation,
// composition, multiplication, debug and so on
// also, this is the most generic part, everything here is dealt in
// terms of X and P types. 
// Also X and P would ideally need some traits to constaint what
// happens in Second.
trait SecondO : FirstO{
    fn apply(&mut self,  in_: Self::Ptype) -> Self::Xtype;
}

impl<T : FirstO> SecondO for T{
    fn apply(&mut self,  _in: Self::Ptype) -> Self::Xtype{
        return self.get();

    }
}

trait ThirdO : SecondO{
    //fn apply(&mut self,  in_: Self::Ptype) -> Self::Ptype;
}

trait IsNaNumeric: na::Scalar +
                   Clone +
                   PartialEq +
                   num_traits::Zero +
                   num_traits::Signed
 {}

trait Pttype{
    type Xtype;
    type Ytype;
}
trait Etype : Pttype where
    Self::Xtype : Mul<Self::Xtype>,
    Self::Ytype : Mul<Self::Xtype>

{
}

//impl <T: IsNaNumeric> Pttype for T
//{
    //type Xtype = T;
    //type Ytype = T;
//}

//impl <T> Etype for T
//where T : IsNaNumeric{
//}

trait Rtype<const n:usize,const i:usize,const m:usize> 
where

    Self::Atype : Mul<Self::Atype>,
    Self::Btype : Mul<Self::Btype>
{
    type Atype;
    type Btype;
    //type Ctype;
    type Dtype;
    fn getn(&mut self) ->usize {return n;}
}





trait Base
where  
      Self::A : Mul<Self::A, Output=Self::A>,
{
    type A;
}

trait BaseOps : Base
{
    fn get(&mut self) -> Self::A;
}

trait BaseCommon : BaseOps
{
    fn apply(&mut self, a: Self::A) -> Self::A{
        return self.get() * a;
    }
}

impl<T>  BaseCommon for T
where T:Base + BaseOps{
}

trait BaseSpecific: BaseCommon
{
    fn custom_transform(&mut self, a: Self::A) -> Self::A;
}



struct S {
    data: na::SMatrix<f32,2,2>,
}


impl Base for S {
    type A = na::SMatrix<f32,2,2>;
}


impl BaseOps for S {
    fn get(&mut self) -> Self::A{
        return self.data;
    }
}
impl BaseSpecific for S {
    fn custom_transform(&mut self, a: Self::A) -> Self::A{
        return self.data * a;
    }
}




