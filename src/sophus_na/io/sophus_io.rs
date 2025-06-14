#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![feature(file_buffered)]
use std::fs::File;
extern crate nalgebra;
use nalgebra as na;
use rand::rand_core::UnwrapErr;

use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE3Vertex};

use crate::sophus_na::lie_types::se3::SE3;
use crate::sophus_na::solvers::solver_base::*;

use crate::sophus_na::vertices::sophus_vertex::PointXYZVertex;
use regex::Regex;

//use crate::sophus_na::edges::sophus_edge::EdgeTrait;
//
//use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

#[derive(Debug, PartialEq)]
pub enum ParseError {
    InvalidFormat,
    InvalidId(std::num::ParseIntError),
    InvalidFloat(std::num::ParseFloatError),
    IncorrectNumberOfFields,
    IncorrectFileParse,
}
fn read_lines<P>(filename: P) -> io::Result<io::Lines<io::BufReader<File>>>
where
    P: AsRef<Path>,
{
    let file = File::open(filename)?;
    Ok(io::BufReader::new(file).lines())
}

pub trait IOtag {
    fn get_tag() -> String;
}

pub trait IO<T>
where
    T: IOtag,
{
    fn write(&self, index: &usize) -> String;
    fn read(s: &str) -> Result<(usize, Box<T>), ParseError>;
}

fn parse_to_solver(path: String) -> Result<SolverBase, ParseError> {
    println!("1");
    let mut s = SolverBase::default();
    // let mut f = match File::open_buffered("foo.txt"){
    //     Ok(f)  => f,
    //     Err(e) => return Err(ParseError::IncorrectFileParse),
    // };
    println!("2");
    let lines = match read_lines(path) {
        Ok(lines) => lines,
        Err(_e) => return Err(ParseError::IncorrectFileParse),
    };
    println!("3");

    let se3_re = Regex::new(r"^VERTEX_SE3:QUAT").unwrap();
    let se3se3edge_re = Regex::new(r"^EDGE_SE3:QUAT").unwrap();

    for line in lines.into_iter() {
        let line_v = match line {
            Ok(line_v) => line_v,
            Err(_e) => return Err(ParseError::IncorrectFileParse),
        };

        if se3_re.is_match(&line_v) {
            println!("SEfoound: {}", line_v);
            let (i, v) = SE3Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        } else if se3se3edge_re.is_match(&line_v) {
            println!("SEfoound: {}", line_v);
            //Parsing goes here
        }

        //println!("adf");
    }

    Ok(s)
}

impl<T, const OSIZE: usize, MarkerT> IOtag for BaseVertex<T, OSIZE, MarkerT>
where
    MarkerT: IOtag + Clone,
{
    fn get_tag() -> String {
        MarkerT::get_tag()
    }
}

impl IO<SE3Vertex> for SE3Vertex {
    fn write(&self, index: &usize) -> String {
        unimplemented!()
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let re = match Regex::new(
            r"VERTEX_SE3:QUAT\s+(\d+)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)",
        ) {
            Ok(re) => re,
            Err(_e) => return Err(ParseError::IncorrectFileParse),
        };

        let caps = match re.captures(_s) {
            Some(caps) => caps,
            None => return Err(ParseError::IncorrectFileParse),
        };

        let id = caps.get(1).unwrap().as_str().parse::<usize>().unwrap();
        let x = caps.get(2).unwrap().as_str().parse::<f64>().unwrap();
        let y = caps.get(3).unwrap().as_str().parse::<f64>().unwrap();
        let z = caps.get(4).unwrap().as_str().parse::<f64>().unwrap();
        let qw = caps.get(5).unwrap().as_str().parse::<f64>().unwrap();
        let qx = caps.get(6).unwrap().as_str().parse::<f64>().unwrap();
        let qy = caps.get(7).unwrap().as_str().parse::<f64>().unwrap();
        let qz = caps.get(8).unwrap().as_str().parse::<f64>().unwrap();

        let t = na::Translation3::new(x, y, z);

        let r = na::geometry::UnitQuaternion::new_normalize(na::geometry::Quaternion::new(
            qw, qx, qy, qz,
        ));
        let iso = na::geometry::Isometry3::from_parts(t, r);

        // Construct the Isometry3d
        Ok((id, Box::new(SE3Vertex::new(SE3 { data: iso }, true))))
    }
}
// impl<T, const OSIZE: usize, MarkerT> IO<BaseVertex<T, OSIZE, MarkerT>>
//     for BaseVertex<T, OSIZE, MarkerT>
// where
//     T: LieCommon<Ttype = na::SMatrix<f64, OSIZE, 1>>
//         + //
//         IOtag
//         + LieJacobianTrait
//         + Clone
//         + 'static,
//     T::Xtype: std::fmt::Display,
//     MarkerT: 'static + Clone + IOtag,
// {
//     fn write(&self, index: &usize) -> String {
//         let i1 = std::iter::once(T::get_tag() + " " + index.to_string().as_str() + " ");
//         // let mut data = self.data.get_t();
//         // let i2 = data.iter().map(|f| format!(" {:.2e}", f));
//         //
//         // i1.chain(i2).collect()
//         "".to_string()
//     }
//     fn read(_s: &str) -> Result<(usize, Box<BaseVertex<T, OSIZE, MarkerT>>), ParseError> {
//         unimplemented!()
//     }
// }
//
impl IOtag for SE3 {
    fn get_tag() -> String {
        "VERTEX_SE3:QUAT".into()
    }
}

// impl IOtag for SE3quat {
//     fn get_tag() -> String {
//         "VERTEX_SE3:QTN".into()
//     }
// }

#[cfg(test)]
mod test_io {

    use super::*;
    use crate::sophus_na::lie_types::se3::SE3;
    use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE3Vertex};
    // #[test]

    // fn se3test() {
    //     let se3_data = SE3 {
    //         data: na::Vector6::new(0.0000000000112312312312, 1.1, 0.1, 1.0, 1.0, 0.2),
    //     };
    //     let v = SE3Vertex::new(se3_data, false);
    //     println!("{}", v.write(&(0)));
    // }
    #[test]

    fn parse_test() {
        let v =
            parse_to_solver("/home/da/cc/rsophus/src/sophus_na/io/sphere.g2o".to_string()).unwrap();
    }
}
