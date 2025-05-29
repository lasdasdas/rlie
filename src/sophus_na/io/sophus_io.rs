// #![allow(dead_code)]
// #![allow(non_snake_case)]
// #![allow(unexpected_cfgs)]
//
// extern crate nalgebra;
// use nalgebra as na;
//
// use crate::sophus::sophus_base::{LieCommon, LieJacobianTrait, LieTypes};
// use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE3Vertex};
//
// use crate::sophus_na::lie_types::se3::SE3;
// //use crate::sophus_na::edges::sophus_edge::EdgeTrait;
//
// #[derive(Debug, PartialEq)]
// pub enum ParseError {
//     InvalidFormat,
//     InvalidId(std::num::ParseIntError),
//     InvalidFloat(std::num::ParseFloatError),
//     IncorrectNumberOfFields,
// }
//
// pub trait IOtag {
//     fn get_tag() -> String;
// }
//
// pub trait IO<T>
// where
//     T: IOtag,
// {
//     fn write(&self, index: &usize) -> String;
//     fn read(s: &str) -> Result<Box<T>, ParseError>;
// }
//
// impl<T, const OSIZE: usize, MarkerT> IOtag for BaseVertex<T, OSIZE, MarkerT>
// where
//     MarkerT: IOtag + Clone,
// {
//     fn get_tag() -> String {
//         MarkerT::get_tag()
//     }
// }
//
// impl<T, const OSIZE: usize, MarkerT, const M: usize> IO<BaseVertex<T, OSIZE, MarkerT>>
//     for BaseVertex<T, OSIZE, MarkerT>
// where
//     T: LieTypes<Ttype = na::SMatrix<f64, OSIZE, 1>, Xtype = na::SMatrix<f64, M, M>>
//         + IOtag
//         + LieCommon
//         + LieJacobianTrait
//         + Clone
//         + 'static,
//     MarkerT: 'static + Clone + IOtag,
// {
//     fn write(&self, index: &usize) -> String {
//         let i1 = std::iter::once(T::get_tag() + " " + index.to_string().as_str() + " ");
//         let data = self.data.get_t();
//         let i2 = data.iter().map(|f| format!(" {:.2e}", f));
//
//         i1.chain(i2).collect()
//     }
//     fn read(s: &str) -> Result<Box<BaseVertex<T, OSIZE, MarkerT>>, ParseError> {
//         unimplemented!()
//     }
// }
//
// impl IOtag for SE3 {
//     fn get_tag() -> String {
//         "VERTEX_SE3:EULER".into()
//     }
// }
//
// #[cfg(test)]
// mod test_io {
//
//     use super::*;
//     use crate::sophus_na::lie_types::se3::SE3;
//     use crate::sophus_na::vertices::sophus_vertex::{BaseVertex, SE3Vertex};
//     #[test]
//
//     fn se3test() {
//         let se3_data = SE3 {
//             data: na::Vector6::new(0.0000000000112312312312, 1.1, 0.1, 1.0, 1.0, 0.2),
//         };
//         let v = SE3Vertex::new(se3_data, false);
//         println!("{}", v.write(&(0 as usize)));
//     }
// }
