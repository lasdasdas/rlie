extern crate ferris_says;

extern crate nalgebra;
use crate::sophus::SBase;



mod sophus;
mod testing;

use ferris_says::say;
use std::io::{ stdout, BufWriter };
struct P{}
fn main() {
    let out = b"Hello fellow Rustaceans!";
    let width = 24;

    let mut writer = BufWriter::new(stdout());
    say(out, width, &mut writer).unwrap();
    //sophus::fizzbuzz(50);
    //let sph : sophus::LieStruct::<f32, 2,2,2> ;

    //let T = sophus::variable_func::<2,2>(&[(1, 1, 1.0)]);
    //println!("{}", T)
    //let mut s =  sophus::SE3::default() ;
    //println!("{}", s.data);
    //println!("{}", s.hat(s.data));
    

}

