extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;






pub struct LieStruct<T, const n: usize, const m: usize, const i: usize > {
    a:T,
}


//impl<T, const N: usize, const dim: usize, const size: usize > tau_hat_type<T,N,dim,size>
//for na::SMatrix<T, dim, dim> where 
//{}

trait hasZeros {
    fn zeros(&mut self) -> Self;
}
pub trait IsFloat {}
impl IsFloat for f32 {}
impl IsFloat for f64 {}


trait FooConst<T, const n: usize, const m: usize, const i: usize > {}

trait Foo{
    type Xtype;
    type Thattype;
    type Ttype;
    fn exp(&mut self, input_: Self::Thattype) -> Self::Xtype;
}

trait IsNaNumeric: IsFloat +
                   Clone +
                   PartialEq +
                   na::Scalar +
                   num_traits::Zero +
                   num_traits::One +
                   num_traits::Signed
 {}

impl<T , const n: usize, const m: usize, const i: usize > Foo for dyn FooConst<T,n,m,i>
    where T :  IsNaNumeric
{

    type Xtype    = na::SMatrix<T ,m,n>;
    type Thattype = na::SMatrix<T ,n,1>;
    type Ttype    = na::SMatrix<T ,i,1>;

    fn exp(&mut self, input_: Self::Thattype) -> Self::Xtype{
      return Self::Xtype::identity();
    }
 }

impl<T , const n: usize, const m: usize, const i: usize > FooConst<T,n,m,i> for LieStruct<T,n,m,i>{
}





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
