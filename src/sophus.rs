extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;
use std::ops::Mul;

trait LieNaGeneric<T, const n: usize, const m: usize, const i: usize > {
    //const MY_CONST: u8;
}


trait IsNaNumeric: na::Scalar +
                   Clone +
                   PartialEq +
                   num_traits::Zero +
                   num_traits::Signed
 {}

trait LieTypes{
    type Xtype;
    type Thattype;
    type Ttype;
    type Pttype;
    //fn mul(&self, other: &Self::Xtype) -> Self::Pttype;
}

//trait LieTypesRelation : LieTypes 
//where
//Self::Xtype : Mul<Self::Xtype, Output=Self::Xtype>,
////Self::Pttype : Mul<Self::Xtype, Output=Self::Pttype>,
////Self::Pttype : Mul<Self::Xtype, Output=Self::Pttype>

//{}

//impl<T> Mul for dyn LieTypesRelation
//{

//}

//impl<T> Mul for dyn LieTypesRelation where
//T: LieTypesRelation
//{

    //type Output = LieTypesRelation::Xtype;

    //fn mul(self, rhs: LieTypesRelation::Xtype) -> LieTypesRelation::Xtype {
    //}

//}




//impl <T: LieTypes> Mul for T{
        //// The multiplication of rational numbers is a closed operation.
    //type Output = Self;

    //fn mul(self, rhs: Self) -> Self {
        //let numerator = self.numerator * rhs.numerator;
        //let denominator = self.denominator * rhs.denominator;
        //Self::ne{w(numerator, denominator)
    //}

//}


//impl< T , const n: usize, const m: usize, const i: usize >
     //LieTypes for dyn LieNaGeneric<T,n,m,i>
    //where T :  IsNaNumeric,
//{

    //type Xtype    = na::SMatrix<T ,m,m>;
    //type Thattype = na::SMatrix<T ,n,1>;
    //type Ttype    = na::SMatrix<T ,i,1>;
    //type Pttype   = na::SMatrix<T ,i,1>;
//}




//trait LieInterfacesBase : LieTypes{
    //fn get(&mut self) -> Self::Xtype;
    //fn set(&mut self, a: Self::Xtype) -> ();
//}

//impl< T , const n: usize, const m: usize, const i: usize >
     //Mul<LieNaGeneric<T,n,m,i>::Xtype> for dyn LieNaGeneric<T,n,m,i>
//{
    //type Output = Self::Xtype;

    //fn mul(self, f:Self::Xtype) -> Self::Xtype {
        //return f;

    //}
//}


//trait LieInterfaces : LieInterfacesBase 
//{
    //fn mul1(a: Self::Xtype, b: Self::Xtype) -> Self::Xtype;
    //fn mul2(a: Self::Xtype, b: Self::Pttype) -> Self::Pttype;

    //fn apply(&mut self, inpt: Self::Pttype) ->Self::Pttype {
        //return Self::mul2(self.get(), inpt);
    //}
//}




//impl< T , const n: usize, const m: usize, const i: usize >
     //LieInterfaces  for dyn LieNaGeneric<T,n,m,i>
    //where T :  IsNaNumeric,
          //dyn LieNaGeneric<T,n,m,i>: LieInterfacesBase,
//{
    //fn mul1(a: Self::Xtype, b: Self::Xtype) -> Self::Xtype{
        //return a*b;
    //}
    //fn mul2(a: Self::Xtype, b: Self::Pttype) -> Self::Pttype{
        //return b;
    //}


//}


//impl LieInterfaces for SE3{}


//impl LieNaGeneric<f32,2,2,2> for SE3{}





