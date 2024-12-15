
//extern crate nalgebra;
//extern crate num_traits;
//use std::ops::Mul;
////use nalgebra as na;
//use std::ops::Add;

//// The first trait would be just to define a setter and getter
//// for the data of a struct. Ideally it remains "unimplemented"
//trait FirstO
//where
  //Self::Xtype : Mul<Self::Xtype, Output=Self::Xtype>,
  //Self::Xtype : Add<Self::Xtype, Output=Self::Xtype>,

  //Self::Ptype : Mul<Self::Ptype, Output=Self::Ptype>,
  //Self::Ptype : Add<Self::Ptype, Output=Self::Ptype>,
    //{
    //type Xtype;
    //type Ptype;
    //fn get(&mut self) -> Self::Xtype;
    //fn set(&mut self,  in_: Self::Xtype) -> ();
//}

//// This trait has a bunch of boilerplate implementation,
//// composition, multiplication, debug and so on
//// also, this is the most generic part, everything here is dealt in
//// terms of X and P types. 
//// Also X and P would ideally need some traits to constaint what
//// happens in Second.
//trait SecondO : FirstO{
    //fn apply(&mut self,  in_: Self::Ptype) -> Self::Xtype;
//}

//impl<T : FirstO> SecondO for T{
    //fn apply(&mut self,  _in: Self::Ptype) -> Self::Xtype{
        //return self.get();

    //}
//}

//// The third order trait has some specific implementations for 
//// the types

//trait ThirdO : SecondO{
    //fn custom_function(&mut self,  in_: Self::Ptype) -> Self::Xtype;
//}
