
extern crate nalgebra;
extern crate num_traits;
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
    fn apply(&mut self,  in_: Self::Ptype) -> Self::Xtype{
        return self.get();

    }

}

trait ThirdO : SecondO{
    //fn apply(&mut self,  in_: Self::Ptype) -> Self::Ptype;
}





