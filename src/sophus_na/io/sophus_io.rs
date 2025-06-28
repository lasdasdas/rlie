#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]
#![feature(file_buffered)]

use std::env::current_dir;
use std::fs::File;
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;

use crate::sophus::sophus_base::{LieCommon, LieTypes};
use crate::sophus_na::edges::se2_se2::EdgeSE2SE2;
use crate::sophus_na::edges::se3_se3::EdgeSE3SE3;
use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE2Vertex, SE3Vertex};

use crate::sophus_na::edges::sophus_edge::BaseEdge;
use crate::sophus_na::lie_types::se2::SE2;
use crate::sophus_na::lie_types::se3::SE3;
use crate::sophus_na::utils::SillyTimer;

use crate::sophus_na::solvers::dense_traits::*;
use crate::sophus_na::solvers::solver_base::*;
use crate::sophus_na::solvers::sparse_traits::*;
// use crate::sophus_na::solvers::solver_base::*;
// use crate::sophus_na::vertices::sophus_vertex::PointXYZVertex;
//use crate::sophus_na::edges::sophus_edge::EdgeTrait;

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

pub trait IO {
    fn write(&self, index: &usize) -> String;
    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError>;
}

fn parse_to_solver(path: String) -> Result<SolverBase, ParseError> {
    let mut s = SolverBase::default();
    let lines = match read_lines(path) {
        Ok(lines) => lines,
        Err(_e) => return Err(ParseError::IncorrectFileParse),
    };

    let se3_re = Regex::new(r"^VERTEX_SE3:QUAT").unwrap();
    let se3se3edge_re = Regex::new(r"^EDGE_SE3:QUAT").unwrap();
    let se2_re = Regex::new(r"^VERTEX_SE2").unwrap();
    let se2se2edge_re = Regex::new(r"^EDGE_SE2").unwrap();

    for line in lines.into_iter() {
        let line_v = match line {
            Ok(line_v) => line_v,
            Err(_e) => return Err(ParseError::IncorrectFileParse),
        };

        let _t = SillyTimer::new("matching and inserting");

        if se3_re.is_match(&line_v) {
            let (i, v) = SE3Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        }
        //
        else if se2_re.is_match(&line_v) {
            let (i, v) = SE2Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        }
        //
        else if se3se3edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE3SE3::read(line_v.as_str())?;
            s.add_edge(*e);
        }
        //
        else if se2se2edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE2SE2::read(line_v.as_str())?;
            s.add_edge(*e);
        }
    }

    Ok(s)
}

// impl<T, const RSIZE: usize, const USIZE: usize, MarkerT> IOtag
//     for BaseVertex<T, RSIZE, USIZE, MarkerT>
// where
//     MarkerT: IOtag + Clone,
// {
//     fn get_tag() -> String {
//         MarkerT::get_tag()
//     }
// }

impl<T, const RSIZE: usize, const USIZE: usize, MarkerT> IO for BaseVertex<T, RSIZE, USIZE, MarkerT>
where
    T: LieCommon + Clone + 'static,
    T::Xtype: std::fmt::Display,
    MarkerT: 'static + Clone,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }
    fn read(_s: &str) -> Result<(usize, Box<BaseVertex<T, RSIZE, USIZE, MarkerT>>), ParseError> {
        const TAG_LITERAL: &str = r"(\S+)";
        const INTEGER_PATTERN: &str = r"\s+(\d+)";
        const FLOAT_PATTERN: &str = r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)";

        // 1st a single tag of string with the name of the vertex
        // 2nd an Id for the vertex index
        // 3rd a string of floats with underlying representation

        let repeated_f64: String = format!(r"\s+{}", FLOAT_PATTERN).repeat(USIZE);

        let regex_string = format!(r"{}{}{}", TAG_LITERAL, INTEGER_PATTERN, repeated_f64);
        let re = Regex::new(&regex_string)
            .map_err(|e| format!("Failed to compile regex: {}", e))
            .unwrap();
        let c = re.captures(_s).unwrap();

        let _tag = c.get(1).unwrap().as_str().to_string();

        let id_str = c.get(2).unwrap().as_str();
        let id: usize = id_str.parse().unwrap();

        let floats: Vec<f64> = (3..USIZE + 3)
            .map(|i| c.get(i).unwrap().as_str().parse::<f64>().unwrap())
            .collect();

        Ok((
            id,
            Box::<Self>::new(Self::new(T::from_iterator(&floats), true)),
        ))
    }
}

impl<T, const RSIZE: usize, const N: usize, const V: usize, MarkerT> IO
    for BaseEdge<T, RSIZE, N, V, MarkerT>
where
    T: LieCommon + Clone + 'static,
    T::Xtype: std::fmt::Display,
    MarkerT: 'static + Clone,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!()
    }
    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        const TAG_LITERAL: &str = r"(\S+)";
        const INTEGER_PATTERN: &str = r"(\d+)";
        const FLOAT_PATTERN: &str = r"([-+]?\d+\.?\d*(?:[eE][-+]?\d+)?)";

        // 1st a single tag of string with the name of the vertex
        // 2nd an Id for the vertex index
        // 3rd a list of connected vertices by id.
        // 4th floats belonging to lietype
        // 5th information matrix of RSIZE^2
        // 2nd and 3rd get grouped into one, and so do 4th and 5th

        let repeated_usize: String = format!(r"\s+{}", INTEGER_PATTERN).repeat(V);

        let info_size = (RSIZE * (RSIZE + 1)) / 2;
        let float_size = T::USIZE + info_size;

        let repeated_float: String = format!(r"\s+{}", FLOAT_PATTERN).repeat(float_size);

        let regex_string = format!(r"{}{}{}", TAG_LITERAL, repeated_usize, repeated_float);
        let re = Regex::new(&regex_string)
            .map_err(|e| format!("Failed to compile regex: {}", e))
            .unwrap();

        let c = re.captures(_s).expect("regex does not match"); // <- TODO: error should be caught here

        let _tag = c.get(1).unwrap().as_str().to_string();

        let vertices: Vec<usize> = (2..V + 2)
            .map(|i| c.get(i).unwrap().as_str().parse::<usize>().unwrap())
            .collect();

        let floats: Vec<f64> = (2 + V..2 + V + float_size)
            .map(|i| c.get(i).unwrap().as_str().parse::<f64>().unwrap())
            .collect();

        let liemeas = T::from_iterator(&floats);

        let mut info_f = floats[T::USIZE..float_size].iter();

        let mut info = na::SMatrix::<f64, RSIZE, RSIZE>::identity();
        for i in 0..RSIZE {
            for j in i..RSIZE {
                let local = *info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        Ok((1, Box::<Self>::new(Self::new(liemeas, vertices, info))))
    }
}

#[cfg(test)]
mod test_io {

    use super::*;

    #[test]
    fn parse_test_grid() {
        let path = current_dir().unwrap();
        println!("The current directory is {}", path.display());

        let mut s = parse_to_solver("./src/sophus_na/io/data/tinyGrid3D.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let noise = SolverTraitsNa::solvestep(&mut s);
            println!("noise {noise:.10}");
            if noise < 1e-3 {
                break;
            }
        }
    }

    #[test]
    fn parse_test_sphere() {
        let path = current_dir().unwrap();
        println!("The current directory is {}", path.display());

        let mut s = parse_to_solver("./src/sophus_na/io/data/sphere.g2o".to_string()).unwrap();
        let v = s.vertices.get_mut(&0).unwrap();
        v.optimizable(false);

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let noise = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("noise {noise:.10}");
            if noise < 1e-3 {
                break;
            }
        }
    }
    #[test]
    fn parse_test_ais2() {
        let path = current_dir().unwrap();
        println!("The current directory is {}", path.display());

        let mut s = parse_to_solver("./src/sophus_na/io/data/ais2klinik.g2o".to_string()).unwrap();

        for i in 0..12 {
            println!("--------------------------na{i}--------------------------");
            let noise = SolverHessianTraitsFaer::solvestep(&mut s);
            println!("noise {noise:.10}");
            if noise < 1e-3 {
                break;
            }
        }
    }
}
