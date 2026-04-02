#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]
#![allow(unused_imports)]

use std::env::current_dir;
use std::fs::{write, File};
use std::io::{self, BufRead};
use std::path::Path;

use regex::Regex;

extern crate nalgebra;
use nalgebra as na;

use crate::assert_no_nan;
use crate::lie_types::se3::CamLie;
use crate::rsophus::edges::binary_lie_between::{EdgeSE2SE2, EdgeSE3SE3};
use crate::rsophus::edges::cam_edge::*;
use crate::rsophus::edges::edge::{BaseEdge, NewTupleJacobians};
use crate::rsophus::lie_types::lie::*;
use crate::rsophus::lie_types::se2::SE2;
use crate::rsophus::lie_types::se3::SE3;
use crate::rsophus::na::types::*;
use crate::rsophus::solvers::graph_solver::*;
use crate::rsophus::solvers::solver_traits::*;
use crate::rsophus::utils::SillyTimer;
use crate::rsophus::vertices::vertex::*;
// use crate::rsophus::vertices::vertex::{BaseVertex, SE2Vertex, SE3Vertex};

#[derive(Debug, PartialEq)]
pub enum ParseError {
    InvalidFormat,
    InvalidId(std::num::ParseIntError),
    InvalidFloat(std::num::ParseFloatError),
    IncorrectNumberOfFields,
    IncorrectFileParse,
}

pub trait Iter {
    // fn into_iterator(self) -> impl Iterator<Item = f64>;
    fn from_iterator(i: &[f64]) -> Self;
}

fn wrap_to_pi(angle: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * std::f64::consts::PI;
    const PI: f64 = std::f64::consts::PI;
    let mut result = angle.rem_euclid(TWO_PI);
    if result > PI {
        result -= TWO_PI;
    }
    result
}
impl Iter for ManifoldW<SE2> {
    #[rustfmt::skip]
    fn from_iterator(i: &[f64]) -> Self {

        let theta = i[2];
        let t = na::geometry::Translation2::new(i[0], i[1]);
        let r = na::geometry::UnitComplex::from_angle(theta);

        let g = na::geometry::Isometry2::from_parts(t, r);
        ManifoldW::<SE2>::new(g.into())

    }
}

impl<T: LieTrait> Iter for PointW<T>
where
    PointW<T>: FromDMatrix,
{
    #[rustfmt::skip]
    fn from_iterator(i: &[f64]) -> Self {
        // dbg!(i.len());

        let d = na::DVector::<f64>::from_iterator(i.len() ,i.iter().cloned());

        // dbg!(&d);
        PointW::<T>::from_dv(d)
    }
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

pub fn parse_to_solver(path: String) -> Result<SolverBase, ParseError> {
    let mut s = SolverBase::default();
    let lines = match read_lines(path) {
        Ok(lines) => lines,
        Err(_e) => return Err(ParseError::IncorrectFileParse),
    };

    let se3se3edge_re = Regex::new(r"^EDGE_SE3:QUAT").unwrap();
    let se2se2edge_re = Regex::new(r"^EDGE_SE2").unwrap();
    let cam_edge = Regex::new(r"^EDGE_PROJECT_P2MC").unwrap();

    let se3_re = Regex::new(r"^VERTEX_SE3:QUAT").unwrap();
    let se2_re = Regex::new(r"^VERTEX_SE2").unwrap();
    let pt3_re = Regex::new(r"^VERTEX_XYZ").unwrap();
    let cam_re = Regex::new(r"^VERTEX_CAM").unwrap();

    let mut count = 0;

    for line in lines.into_iter() {
        count += 1;

        if count % 1000 == 0 {
            println!("{count}");
        }
        let line_v = match line {
            Ok(line_v) => line_v,
            Err(_e) => {
                println!("Failed at line: {count}");
                return Err(ParseError::IncorrectFileParse);
            }
        };
        // println!("{line_v}");

        if se3_re.is_match(&line_v) {
            let (i, v) = SE3Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        } else if se2_re.is_match(&line_v) {
            let (i, v) = SE2Vertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        }
        //CAM
        else if pt3_re.is_match(&line_v) {
            let (i, v) = SE3PtVertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        } else if cam_re.is_match(&line_v) {
            let (i, v) = CamVertex::read(line_v.as_str())?;
            s.add_vertex_i(i, v);
        }
        //Edges
        else if se3se3edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE3SE3::read(line_v.as_str())?;
            s.add_edge(*e);
        } else if se2se2edge_re.is_match(&line_v) {
            let (_i, e) = EdgeSE2SE2::read(line_v.as_str())?;
            s.add_edge(*e);
        } else if cam_edge.is_match(&line_v) {
            let (_i, e) = PointCam3dEdge::read(line_v.as_str())?;
            s.add_edge(*e);
        } else {
            println!("In line:{} {}", count, line_v.as_str());
            // TODO
            // panic!(
            //     "if you see this, probably there are types that are uncovered and your program will fail"
            // );
        }
    }

    Ok(s)
}

impl<T, MarkerT> IO for BaseVertex<ManifoldW<T>, MarkerT>
where
    T: LieTrait,
    ManifoldW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, index: &usize) -> String {
        unimplemented!();
        // Format: TAG ID PARAM1 PARAM2 ...
        // format!(
        //     "{} {} {}",
        //     Self::tag(),
        //     index,
        //     self.data
        //         .to_vector()
        //         .iter()
        //         .map(|p| p.to_string())
        //         .collect::<Vec<_>>()
        //         .join(" ")
        // )
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let id = c.next().unwrap().parse::<usize>().unwrap();

        let floats: Vec<f64> = (0..<T as LieTrait>::USIZE)
            .map(|_i| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        Ok((
            id,
            Box::<Self>::new(Self::new(ManifoldW::<T>::from_iterator(&floats), true)),
        ))
    }
}

impl<T, MarkerT> IO for BaseVertex<PointW<T>, MarkerT>
where
    T: LieTrait,
    PointW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, index: &usize) -> String {
        unimplemented!();
        // Format: TAG ID PARAM1 PARAM2 ...
        // format!(
        //     "{} {} {}",
        //     Self::tag(),
        //     index,
        //     self.data
        //         .to_vector()
        //         .iter()
        //         .map(|p| p.to_string())
        //         .collect::<Vec<_>>()
        //         .join(" ")
        // )
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let id = c.next().unwrap().parse::<usize>().unwrap();

        let floats: Vec<f64> = (0..<T as LieTrait>::PTOSIZE)
            .map(|_i| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        Ok((
            id,
            Box::<Self>::new(Self::new(PointW::<T>::from_iterator(&floats), true)),
        ))
    }
}

impl<T, J, const V: usize, const R: usize, const S: usize, MarkerT> IO
    for BaseEdge<ManifoldW<T>, JacobianW<T>, V, J, MarkerT>
where
    T: LieTrait<ManifoldT = OMatrixf<f64, S, S>, JacobianT = OMatrixf<f64, R, R>> + Copy,
    ManifoldW<T>: Iter,
    T::TangentT: std::fmt::Display,
    MarkerT: Copy,
    J: Copy + NewTupleJacobians,
{
    fn write(&self, index: &usize) -> String {
        unimplemented!();
        // // Format: TAG VERTEX_IDS... MEAS_PARAMS... INFO_PARAMS...
        // // Vertices
        // let vertex_part = self
        //     .vertices()
        //     .iter()
        //     .map(|v| v.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Measurement parameters
        // let meas_part = self
        //     .measurement()
        //     .to_vector()
        //     .iter()
        //     .map(|p| p.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Information matrix (upper triangular part)
        // let info = self.information();
        // let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        // let mut info_part = Vec::with_capacity(info_size);
        // for i in 0..T::OSIZE {
        //     for j in i..T::OSIZE {
        //         info_part.push(info[(i, j)].to_string());
        //     }
        // }
        //
        // format!(
        //     "{} {} {} {}",
        //     Self::tag(),
        //     vertex_part,
        //     meas_part,
        //     info_part.join(" ")
        // )
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let vertices: [usize; V] = (0..V)
            .map(|_| c.next().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap();

        let meas_f: Vec<f64> = (0..T::USIZE)
            .map(|_| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        let liemeas = ManifoldW::<T>::from_iterator(&meas_f);

        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let mut info_f = (0..info_size).map(|_| c.next().unwrap().parse::<f64>().expect(_s));

        let mut info = T::JacobianT::zeros();
        for i in 0..T::OSIZE {
            for j in i..T::OSIZE {
                let local = info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        // dbg!(info);
        assert_no_nan!(info);
        Ok((
            1,
            Box::<Self>::new(Self::new(liemeas, vertices, info.into())),
        ))
    }
}

impl IO for PointCam3dEdge {
    fn write(&self, index: &usize) -> String {
        unimplemented!();
        // Format: TAG VERTEX_IDS... MEAS_PARAMS... INFO_PARAMS...
        // Vertices
        // let vertex_part = self
        //     .vertices()
        //     .iter()
        //     .map(|v| v.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Measurement parameters
        // let meas_part = self
        //     .measurement()
        //     .to_vector()
        //     .iter()
        //     .map(|p| p.to_string())
        //     .collect::<Vec<_>>()
        //     .join(" ");
        //
        // // Information matrix (upper triangular part)
        // let info = self.information();
        // let info_size = 3; // For SE2, it's 2x2 matrix, upper triangular has 3 elements
        // let mut info_part = Vec::with_capacity(info_size);
        // for i in 0..2 {
        //     for j in i..2 {
        //         info_part.push(info[(i, j)].to_string());
        //     }
        // }
        //
        // format!(
        //     "{} {} {} {}",
        //     Self::tag(),
        //     vertex_part,
        //     meas_part,
        //     info_part.join(" ")
        // )
    }

    fn read(_s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().unwrap().to_string();

        let vertices: [usize; 2] = (0..2)
            .map(|_| c.next().unwrap().parse::<usize>().unwrap())
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap();

        let meas_f: Vec<f64> = (0..2)
            .map(|_| c.next().unwrap().parse::<f64>().unwrap())
            .collect();

        let liemeas = PointW::<SE2>::from_iterator(&meas_f);

        let info_size = 3;
        let mut info_f = (0..info_size).map(|_| c.next().unwrap().parse::<f64>().expect(_s));

        let mut info = <SE3 as CamLie>::JacobianInfoT::zeros();
        for i in 0..2 {
            for j in i..2 {
                let local = info_f.next().unwrap();
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        dbg!(info);
        assert_no_nan!(info);
        Ok((
            1,
            Box::<Self>::new(Self::new(liemeas, vertices, info.into())),
        ))
    }
}

impl IO for CamVertex {
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(s: &str) -> Result<(usize, Box<Self>), ParseError> {
        let mut c = s.split_whitespace();

        c.next().ok_or(ParseError::InvalidFormat)?;

        let id = c
            .next()
            .ok_or(ParseError::InvalidFormat)?
            .parse::<usize>()
            .map_err(ParseError::InvalidId)?;

        let mut data_floats = Vec::with_capacity(7);
        for _ in 0..7 {
            let val = c
                .next()
                .ok_or(ParseError::IncorrectNumberOfFields)?
                .parse::<f64>()
                .map_err(ParseError::InvalidFloat)?;
            data_floats.push(val);
        }

        // 4. Parse Camera Intrinsics
        let fx = c
            .next()
            .ok_or(ParseError::IncorrectNumberOfFields)?
            .parse::<f64>()
            .map_err(ParseError::InvalidFloat)?;
        let fy = c
            .next()
            .ok_or(ParseError::IncorrectNumberOfFields)?
            .parse::<f64>()
            .map_err(ParseError::InvalidFloat)?;
        let cx = c
            .next()
            .ok_or(ParseError::IncorrectNumberOfFields)?
            .parse::<f64>()
            .map_err(ParseError::InvalidFloat)?;
        let cy = c
            .next()
            .ok_or(ParseError::IncorrectNumberOfFields)?
            .parse::<f64>()
            .map_err(ParseError::InvalidFloat)?;
        let baseline = c
            .next()
            .ok_or(ParseError::IncorrectNumberOfFields)?
            .parse::<f64>()
            .map_err(ParseError::InvalidFloat)?;

        let intrinsics = CameraIntrinsics {
            fx,
            fy,
            cx,
            cy,
            baseline,
        };

        let manifold_data = ManifoldW::<SE3>::from_iterator(&data_floats);

        let vertex = VertexCam {
            id,
            data: manifold_data,
            intrinsics,
            optimizable: true,
            _pd: std::marker::PhantomData,
        };

        Ok((id, Box::new(vertex)))
    }
}
