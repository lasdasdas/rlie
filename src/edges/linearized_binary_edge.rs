// use nalgebra as na;
//
// use crate::rsophus::edges::edge::{EdgeTrait, EdgeTraitBase};
// use crate::rsophus::vertices::vertex::VertexTrait;
//
// #[derive(Clone)]
// pub struct LinearizedBinaryEdge {
//     pub vertices: Vec<usize>,
//     pub jacobians: Vec<na::DMatrix<f64>>,
//     pub residual: na::DVector<f64>,
//     pub info: na::DMatrix<f64>,
// }
//
// impl LinearizedBinaryEdge {
//     pub fn new(v_ids: [usize; 2], jacs: Vec<na::DMatrix<f64>>, res: na::DVector<f64>) -> Self {
//         Self {
//             vertices: v_ids.to_vec(),
//             jacobians: jacs,
//             residual: res.clone(),
//             info: na::DMatrix::<f64>::identity(res.len(), res.len()),
//         }
//     }
// }
//
// impl EdgeTraitBase for LinearizedBinaryEdge {
//     fn get_vertices(&self) -> Vec<usize> {
//         self.vertices.clone()
//     }
//
//     fn get_vertices_size(&self) -> usize {
//         self.vertices.len()
//     }
//
//     fn get_residual_size(&self) -> usize {
//         self.residual.len()
//     }
//
//     fn get_info(&self) -> na::DMatrixView<'_, f64> {
//         self.info.as_view()
//     }
//
//     fn get_info_sqrt(&self) -> na::DMatrix<f64> {
//         self.info.clone()
//     }
//
//     fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
//         self.jacobians[idx].as_view()
//     }
// }
//
// // 2. Implement EdgeTrait
// impl EdgeTrait for LinearizedBinaryEdge {
//     fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) {
//         // println!("compute_jacobians");
//         // panic!();
//     }
//
//     fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
//         self.residual.clone()
//     }
// }
