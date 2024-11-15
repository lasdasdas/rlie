extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;






pub struct LieStruct<T, const n: usize, const m: usize, const i: usize > {
    a:T,
}


//impl<T, const N: usize, const dim: usize, const size: usize > tau_hat_type<T,N,dim,size>


trait LieNaGeneric<T, const n: usize, const m: usize, const i: usize > {}

trait IsNaNumeric: Clone +
                   PartialEq +
                   na::Scalar +
                   num_traits::Zero +
                   num_traits::Signed
 {}

trait LieTypes{
    type Xtype;
    type Thattype;
    type Ttype;
    type Pttype;
}


//fn foo() -> impl LieTypes {
//}

impl<T , const n: usize, const m: usize, const i: usize > LieTypes for dyn LieNaGeneric<T,n,m,i>
    where T :  IsNaNumeric
{

    type Xtype    = na::SMatrix<T ,m,m>;
    type Thattype = na::SMatrix<T ,n,1>;
    type Ttype    = na::SMatrix<T ,i,1>;
    type Pttype   = na::SMatrix<T ,i,1>;

 }

trait LieInterfaces : LieTypes{
    fn get(&mut self) -> Self::Xtype;
    //fn action(pt: Self::Pttype) -> Self::Pttype;
    //fn exp(&mut self, input_: Self::Thattype) -> Self::Xtype;
}

trait LieInterfaces2 : LieInterfaces{
    fn get2(&mut self) -> Self::Xtype;
    //fn action(pt: Self::Pttype) -> Self::Pttype;
    //fn exp(&mut self, input_: Self::Thattype) -> Self::Xtype;
}

//impl LieTypes for dyn LieInterfaces
//{
    //type Xtype    = u32;
    //type Thattype = u32;
    //type Ttype    = u32;
    //type Pttype   = u32;
//}

//impl <T :Default > LieTypes for T {
    //type Xtype    = T;
    //type Thattype = T;
    //type Ttype    = T;
    //type Pttype   = T;
//}

//impl <T : Default> LieInterfaces for T {
    //fn get(&mut self) -> T{
        //return T::default();

    //}
//}


//impl<T , const n: usize, const m: usize, const i: usize > LieInterfaces2 for dyn LieNaGeneric<T,n,m,i> 
    //where T : IsNaNumeric
//{
    //fn get2(&mut self) -> Self::Xtype{
        //return LieInterfaces::get(&mut self);

    //}
//}


//impl<T , const n: usize, const m: usize, const i: usize > LieInterfaces for dyn LieNaGeneric<T,n,m,i> 
//where T : IsNaNumeric
//{
    //fn get(&mut self) -> Self::Xtype{
        //return Self::Xtype::zeros();
    //}
//}


struct SE3  {
 data: na::SMatrix<f32 ,2,2>, 
}


impl LieNaGeneric<f32,2,2,2> for SE3{}



//impl<T , const n: usize, const m: usize, const i: usize > LieInterfaces for LieStruct<T,n,m,i>{
    //fn action(pt: Self::Pttype) -> Self::Pttype;
//}


//impl<T , const n: usize, const m: usize, const i: usize > LieInterfaces for LieStruct<T,n,m,i>{
    //fn action(pt: Self::Pttype) -> Self::Pttype;
//}

//impl<T , const n: usize, const m: usize, const i: usize > LieTypes for dyn FooConst<T,n,m,i>
    //where T :  IsNaNumeric
//{
//}

//impl<T , const n: usize, const m: usize, const i: usize > FooConst<T,n,m,i> for LieStruct<T,n,m,i>{
//}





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
