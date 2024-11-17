extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;
use std::ops::Mul;

trait LieNaGeneric<T, const n: usize, const m: usize, const i: usize > {}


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
}

trait LieTypesRelation : LieTypes 

//where
//Self::Xtype : Mul<Self::Xtype, Output=Self::Xtype>,
//Self::Pttype : Mul<Self::Xtype, Output=Self::Pttype>,
//Self::Pttype : Mul<Self::Xtype, Output=Self::Pttype>

{}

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


impl<T , const n: usize, const m: usize, const i: usize >
     LieTypes for dyn LieNaGeneric<T,n,m,i>
    where T :  IsNaNumeric
{

    type Xtype    = na::SMatrix<T ,m,m>;
    type Thattype = na::SMatrix<T ,n,1>;
    type Ttype    = na::SMatrix<T ,i,1>;
    type Pttype   = na::SMatrix<T ,i,1>;

 }

//impl<T , const n: usize, const m: usize, const i: usize >
     //LieTypes for dyn LieNaGeneric<T,n,m,i>
    //where T :  IsNaNumeric
//{


trait LieInterfaces : LieTypes{
    fn get(&mut self) -> Self::Xtype;
}






trait LieInterfaces2 : LieInterfaces{
    fn apply(&mut self,  in_: Self::Pttype) -> Self::Pttype;
}

//impl <T> LieInterfaces2 for T where 
    //T: LieInterfaces + LieTypesRelation
    //{
    //fn apply(&mut self,  in_: Self::Pttype) -> Self::Pttype{
        //return in_;
    //}

//}








struct SE3  {
 data: na::SMatrix<f32 ,2,2>, 
}


impl LieNaGeneric<f32,2,2,2> for SE3{}





pub fn fizzbuzz(n: u32) -> () {
    for i in 1..n {
        if i % 15 == 0{
            println!("{} {}", i, "FizzBuzz");
            continue;
        }
        if i % 3 == 0{
            println!("{} {}", i,"Fizz");
            continue;
        }
        if i % 5 == 0{
            println!("{} {}", i,"Buzz");
            continue;
        }
        println!("{}", i);
    }
}
