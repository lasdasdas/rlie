#![allow(unexpected_cfgs)]

use std::fs::File;
use std::io::{self, BufRead};
use std::marker::PhantomData;
use std::path::Path;

use nalgebra as na;

use crate::assert_no_nan;
use crate::edges::binary_lie_between::{BetweenSE2EdgeAnalytic, BetweenSE3EdgeAnalytic};
use crate::edges::cam_edge::*;
use crate::edges::edge::{BaseEdge, JacobianArity, JacobianTuple, VertexArity, VertexTuple};
use crate::lie_types::lie::*;
use crate::lie_types::matrix::*;
use crate::lie_types::se2::SE2;
use crate::utils::OrFatal;

use crate::lie_types::se3::SE3;
use crate::na::types::*;
use crate::solvers::graph::Graph;
use crate::vertices::vertex::*;

pub trait Iter {
    // fn into_iterator(self) -> impl Iterator<Item = f64>;
    fn from_iterator(i: &[f64]) -> Self;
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

        let d = na::DVector::<f64>::from_iterator(i.len() ,i.iter().cloned());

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
    fn read(s: &str) -> (usize, Box<Self>);
}

pub fn parse_to_solver(path: String) -> Graph {
    let mut s = Graph::default();
    let lines = read_lines(path).or_fatal("io: failed to read file");

    let mut count = 0;

    for line in lines {
        count += 1;

        if count % 1000 == 0 {
            println!("{count}");
        }
        let line_str = line.or_fatal(format!("io: failed reading line {count}"));

        if line_str.starts_with("VERTEX_SE3:QUAT") {
            let (i, v) = SE3Vertex::read(&line_str);
            s.add_vertex_i(i, v);
        } else if line_str.starts_with("VERTEX_SE2") {
            let (i, v) = SE2Vertex::read(&line_str);
            s.add_vertex_i(i, v);
        } else if line_str.starts_with("VERTEX_XYZ") {
            let (i, v) = SE3PtVertex::read(&line_str);
            s.add_vertex_i(i, v);
        } else if line_str.starts_with("VERTEX_CAM") {
            let (i, v) = CamVertex::read(&line_str);
            s.add_vertex_i(i, v);
        } else if line_str.starts_with("EDGE_SE3:QUAT") {
            let (_i, e) = BetweenSE3EdgeAnalytic::read(&line_str);
            s.add_edge(*e);
        } else if line_str.starts_with("EDGE_SE2") {
            let (_i, e) = BetweenSE2EdgeAnalytic::read(&line_str);
            s.add_edge(*e);
        } else if line_str.starts_with("EDGE_PROJECT_P2MC")
            || line_str.starts_with("EDGE_PROJECT_XYZ2UVU:RECTIFIED")
        {
            let (_i, e) = PointCam3dEdgeAnalytic::read(&line_str);
            s.add_edge(*e);
        } else {
            println!("In line:{} {}", count, line_str);
        }
    }
    s
}

impl<T, M, MarkerT> IO for BaseVertex<ManifoldW<T>, M, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    ManifoldW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> (usize, Box<Self>) {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().or_fatal("io: missing tag").to_string();

        let id = c
            .next()
            .or_fatal("io: missing id")
            .parse::<usize>()
            .or_fatal("io: bad id");

        let floats: Vec<f64> = (0..<T as LieTrait>::USIZE)
            .map(|_i| {
                c.next()
                    .or_fatal("io: missing value")
                    .parse::<f64>()
                    .or_fatal("io: bad float")
            })
            .collect();

        (
            id,
            Box::<Self>::new(Self::new(ManifoldW::<T>::from_iterator(&floats), true)),
        )
    }
}

impl<T, Q, MarkerT> IO for BaseVertex<PointW<T>, Q, PhantomData<NoneT>, MarkerT>
where
    T: LieTrait,
    PointW<T>: Iter,
    MarkerT: Copy,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> (usize, Box<Self>) {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().or_fatal("io: missing tag").to_string();

        let id = c
            .next()
            .or_fatal("io: missing id")
            .parse::<usize>()
            .or_fatal("io: bad id");

        let floats: Vec<f64> = (0..<T as LieTrait>::PTOSIZE)
            .map(|_i| {
                c.next()
                    .or_fatal("io: missing value")
                    .parse::<f64>()
                    .or_fatal("io: bad float")
            })
            .collect();

        (
            id,
            Box::<Self>::new(Self::new(PointW::<T>::from_iterator(&floats), true)),
        )
    }
}

impl<T, J, VertexTypes, const V: usize, const R: usize, const S: usize, Mode, Kind> IO
    for BaseEdge<ManifoldW<T>, <T as LieTrait>::JacobianT, V, J, VertexTypes, Mode, Kind>
where
    VertexTypes: VertexTuple + VertexArity<V>,
    T: LieTrait<ManifoldT = OMatrixf<f64, S, S>, JacobianT = OMatrixf<f64, R, R>> + Copy,
    ManifoldW<T>: Iter,
    T::TangentT: std::fmt::Display,
    Mode: crate::edges::edge::JacobianMode,
    Kind: Copy + Send + Sync + 'static,
    J: Copy + JacobianTuple + JacobianArity<V>,
{
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(_s: &str) -> (usize, Box<Self>) {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().or_fatal("io: missing tag").to_string();

        let vertices: [usize; V] = (0..V)
            .map(|_| {
                c.next()
                    .or_fatal("io: missing vertex id")
                    .parse::<usize>()
                    .or_fatal("io: bad vertex id")
            })
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap_or_else(|_| crate::utils::fatal("io: wrong vertex count"));

        let meas_f: Vec<f64> = (0..T::USIZE)
            .map(|_| {
                c.next()
                    .or_fatal("io: missing value")
                    .parse::<f64>()
                    .or_fatal("io: bad float")
            })
            .collect();

        let liemeas = ManifoldW::<T>::from_iterator(&meas_f);

        let info_size = (T::OSIZE * (T::OSIZE + 1)) / 2;
        let mut info_f = (0..info_size).map(|_| {
            c.next()
                .or_fatal("io: missing info value")
                .parse::<f64>()
                .or_fatal("io: bad info value")
        });

        let mut info = T::JacobianT::zeros();
        for i in 0..T::OSIZE {
            for j in i..T::OSIZE {
                let local = info_f.next().or_fatal("io: missing info value");
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        (1, Box::<Self>::new(Self::new(liemeas, vertices, info)))
    }
}

impl IO for PointCam3dEdgeAnalytic {
    fn write(&self, _index: &usize) -> String {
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

    fn read(_s: &str) -> (usize, Box<Self>) {
        let mut c = _s.split(" ").filter(|s| !s.is_empty());
        let _tag = c.next().or_fatal("io: missing tag").to_string();

        let vertices: [usize; 2] = (0..2)
            .map(|_| {
                c.next()
                    .or_fatal("io: missing vertex id")
                    .parse::<usize>()
                    .or_fatal("io: bad vertex id")
            })
            .collect::<Vec<usize>>()
            .try_into()
            .unwrap_or_else(|_| crate::utils::fatal("io: wrong vertex count"));

        let meas_f: Vec<f64> = (0..2)
            .map(|_| {
                c.next()
                    .or_fatal("io: missing value")
                    .parse::<f64>()
                    .or_fatal("io: bad float")
            })
            .collect();

        let liemeas = PointW::<SE2>::from_iterator(&meas_f);

        let info_size = 3;
        let mut info_f = (0..info_size).map(|_| {
            c.next()
                .or_fatal("io: missing info value")
                .parse::<f64>()
                .or_fatal("io: bad info value")
        });

        let mut info = CamInfo::zeros();
        for i in 0..2 {
            for j in i..2 {
                let local = info_f.next().or_fatal("io: missing info value");
                info[(i, j)] = local;
                if i != j {
                    info[(j, i)] = local;
                }
            }
        }
        assert_no_nan!(info);
        (1, Box::<Self>::new(Self::new(liemeas, vertices, info)))
    }
}

impl IO for CamVertex {
    fn write(&self, _index: &usize) -> String {
        unimplemented!();
    }

    fn read(s: &str) -> (usize, Box<Self>) {
        let mut c = s.split_whitespace();

        c.next().or_fatal("io: missing tag");

        let id = c
            .next()
            .or_fatal("io: missing id")
            .parse::<usize>()
            .or_fatal("io: bad id");

        let mut data_floats = Vec::with_capacity(7);
        for _ in 0..7 {
            let val = c
                .next()
                .or_fatal("io: missing field")
                .parse::<f64>()
                .or_fatal("io: bad value");
            data_floats.push(val);
        }

        // 4. Parse Camera Intrinsics
        let fx = c
            .next()
            .or_fatal("io: missing field")
            .parse::<f64>()
            .or_fatal("io: bad value");
        let fy = c
            .next()
            .or_fatal("io: missing field")
            .parse::<f64>()
            .or_fatal("io: bad value");
        let cx = c
            .next()
            .or_fatal("io: missing field")
            .parse::<f64>()
            .or_fatal("io: bad value");
        let cy = c
            .next()
            .or_fatal("io: missing field")
            .parse::<f64>()
            .or_fatal("io: bad value");
        let baseline = c
            .next()
            .or_fatal("io: missing field")
            .parse::<f64>()
            .or_fatal("io: bad value");

        let intrinsics = CameraIntrinsics {
            fx,
            fy,
            cx,
            cy,
            baseline,
        };

        let manifold_data = ManifoldW::<SE3>::from_iterator(&data_floats);

        let vertex = CamVertex::new_with_storage(manifold_data, false, intrinsics);

        (id, Box::new(vertex))
    }
}
