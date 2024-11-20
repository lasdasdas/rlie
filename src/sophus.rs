extern crate nalgebra;
extern crate num_traits;
use nalgebra as na;
use std::ops::Mul;
use std::ops::Add;

pub fn mat_from_indices<const n: usize, const m: usize>
(_vargs: &[(usize, usize, f32)]) -> na::SMatrix::<f32, n,m>{
    let mut T = na::SMatrix::<f32, n,m>::zeros();

    for e in _vargs {
        T[(e.0 ,e.1)] = e.2;
    }


    return T;
}

fn main() {
    //let T = variable_func::<2,2>(&[(1, 2)]);
    //println!("{}", T)
}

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

trait LieSG : LieTypes{
    fn get(&mut self) -> Self::Ttype;
}

pub trait SBase : LieTypes + LieSG
where  
      Self::Xtype : Mul<Self::Xtype, Output=Self::Xtype>,
      Self::Xtype : Add<Self::Xtype, Output=Self::Xtype>,

      Self::Thattype : Mul<Self::Thattype, Output=Self::Thattype>,
      Self::Thattype : Add<Self::Thattype, Output=Self::Thattype>,

      Self::Xtype : Mul<Self::Pttype, Output=Self::Pttype>,
{
    // X belongs in the manifold space SE(3) 4x4
    //type Xtype;

    //// X belongs in the tangent space space SE(3) 4x4
    //type Thattype;

    //// X belongs in the tangent space SE(3) R6
    //type Ttype;
    //type Pttype;


    //fn identityX() -> Self::Xtype;
    //fn identityT() -> Self::Thattype;

    fn apply(&mut self, a: Self::Pttype) -> Self::Pttype{
        let b = self.get();
        return  a;
    }

    //fn exp(&mut self) -> Self::Xtype{
        //return self.get() * a;
    //}


    //fn composition(&mut self, a: Self::Xtype) -> Self::Xtype{
        //return self.get() * a;
    //}

    fn custom_transform(&mut self, a: Self::Xtype) -> Self::Xtype;

    //fn hat(a: Self::Ttype) -> Self::Thattype;
    fn hat(&mut self, a: Self::Ttype) -> Self::Thattype;
    fn vee(&mut self, a: Self::Thattype) -> Self::Ttype;

    fn exp(&mut self, a: Self::Thattype) -> Self::Thattype{
        return a;
        //let mut t =  Self::identityX();

        //for n in 1..11 {
            //sum += n;
        //}
    }
}


//trait PP{}

//impl SBase for dyn PP{
    //type Xtype    = na::SMatrix<f32,4,4>; 
    //type Thattype = na::SMatrix<f32,4,4>;
    //type Ttype    = na::SMatrix<f32,6,1>;
    //type Pttype   = na::SMatrix<f32,4,1>;

    ////fn get(&mut self) -> Self::Ttype{
        ////return self.data;
    ////}

    //fn custom_transform(&mut self, a: Self::Xtype) -> Self::Xtype{
        //return a;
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
//}



//#[derive(Default)]
//pub struct SE3 {
    //pub data: na::SMatrix<f32,6,1>,
//}



//impl SBase for SE3 {
    //type Xtype    = na::SMatrix<f32,4,4>; 
    //type Thattype = na::SMatrix<f32,4,4>;
    //type Ttype    = na::SMatrix<f32,6,1>;
    //type Pttype   = na::SMatrix<f32,4,1>;

    //fn get(&mut self) -> Self::Ttype{
        //return self.data;
    //}

    //fn custom_transform(&mut self, a: Self::Xtype) -> Self::Xtype{
        //return a;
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


//}



