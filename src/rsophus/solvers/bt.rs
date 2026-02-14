// use std::collections::HashMap;
//
// use crate::nalgebra_lie::lie::*;
//
// use crate::rsophus::solvers::solver::*;
// use crate::rsophus::solvers::solver_traits::*;
//
// use crate::rsophus::edges::edge::{EdgeTrait, EdgeTraitBase};
// use crate::rsophus::io::*;
// use crate::rsophus::vertices::vertex::{SE2Vertex, SE3Vertex, SO3Vertex, VertexTrait};
// use nalgebra as na;
//
// #[derive(Clone)]
// pub struct MarginalizedFactor {
//     pub eliminated_id: usize,
//     pub parent_ids: Vec<usize>,
//     pub r_matrix: na::DMatrix<f64>,
//     pub t_matrices: Vec<na::DMatrix<f64>>,
//     pub d_vector: na::DVector<f64>,
// }
//
// #[derive(Clone)]
// pub struct LinearizedNeighborEdge {
//     pub vertices: Vec<usize>,
//     pub jacobians: Vec<na::DMatrix<f64>>,
//     pub residual: na::DVector<f64>,
// }
//
// impl LinearizedNeighborEdge {
//     pub fn new(v_ids: Vec<usize>, jacs: Vec<na::DMatrix<f64>>, res: na::DVector<f64>) -> Self {
//         Self {
//             vertices: v_ids,
//             jacobians: jacs,
//             residual: res,
//         }
//     }
// }
//
// // Implement your EdgeTrait for the N-ary case
// impl EdgeTraitBase for LinearizedNeighborEdge {
//     fn get_vertices(&self) -> Vec<usize> {
//         self.vertices.clone()
//     }
//     fn get_vertices_size(&self) -> usize {
//         self.vertices.len()
//     }
//     fn get_residual_size(&self) -> usize {
//         self.residual.len()
//     }
//
//     fn get_info_sqrt(&self) -> na::DMatrix<f64> {
//         // Since we QR-factored a whitened system, the new edge is already normalized.
//         na::DMatrix::identity(self.get_residual_size(), self.get_residual_size())
//     }
//
//     fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
//         self.jacobians[idx].as_view()
//     }
//
//     fn get_info(&self) -> na::DMatrixView<'_, f64> {
//         unimplemented!("Return Identity view")
//     }
// }
//
// impl EdgeTrait for LinearizedNeighborEdge {
//     fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) { /* Constant */
//     }
//     fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
//         self.residual.clone()
//     }
// }
// pub struct BayesClique {
//     pub frontal_ids: Vec<usize>,
//     pub separator_ids: Vec<usize>,
//
//     // R * delta_frontal + sum(T_i * delta_sep_i) = d
//     pub r_matrix: na::DMatrix<f64>,
//     pub t_matrices: Vec<na::DMatrix<f64>>,
//     pub d_vector: na::DVector<f64>,
//
//     pub children: Vec<usize>,
//     pub parent: Option<usize>,
// }
//
// fn generic_test_exec(path: String, _chi_lt: f64, _stop_reason: StopReason) {
//     // 1. Load the Solver/Graph
//     let mut s = parse_to_solver(path).expect("Failed to parse g2o file");
//     println!(
//         "Loaded Graph: {} vertices, {} edges",
//         s.vertices.len(),
//         s.edges.len()
//     );
//
//     // 2. Prepare for Elimination (Linearize)
//     // Variable elimination works on the Approximated Linear System (H and b).
//     // We must ensure the workspace is built and Jacobians are computed
//     // at the current linearization point.
//     s.build_ws();
//     s.compute_all_jacobians();
//
//     // 3. Perform Reduction (Eliminate All Variables)
//     // We collect all keys first to avoid borrowing 's' immutably (iteration)
//     // and mutably (elimination) at the same time.
//     let mut vertex_ids: Vec<usize> = s.vertices.keys().cloned().collect();
//
//     // Optional: Sort for deterministic testing (e.g., simply by ID)
//     // In a real solver, you would use Minimum Degree Ordering here.
//     vertex_ids.sort();
//
//     let initial_count = vertex_ids.len();
//     println!("Starting reduction on {} vertices...", initial_count);
//
//     for (i, v_id) in vertex_ids.into_iter().enumerate() {
//         // We must check if the key still exists because a previous elimination
//         // might have theoretically removed it (though in standard VE this doesn't happen
//         // if we iterate over unique vertices).
//         if s.vertices.contains_key(&v_id) {
//             s.eliminate_one(v_id);
//         }
//
//         // Periodic logging for large graphs
//         if i % 100 == 0 && i > 0 {
//             println!("Eliminated {}/{} vertices", i, initial_count);
//         }
//     }
//
//     // 4. Verify Reduction
//     println!(
//         "Reduction Complete. Remaining: {} vertices, {} edges",
//         s.vertices.len(),
//         s.edges.len()
//     );
//
//     // If we eliminated everything, the vertex count must be zero.
//     assert_eq!(
//         s.vertices.len(),
//         0,
//         "Graph should be fully reduced (0 vertices)."
//     );
//
//     // The remaining edges are the 'Marginal Factors' connecting the empty set.
//     // In a full reduction, this effectively stores the total Chi2 error of the system.
//     assert!(
//         s.edges.len() > 0,
//         "Should have remaining marginal factors (constant error terms)."
//     );
// }
//
// #[cfg(test)]
// mod test_io {
//
//     #![allow(unused_variables)]
//     use crate::{
//         assert_matrices_approx_eq,
//         rsophus::utils::{is_symetric, is_symetric_d},
//     };
//
//     use super::*;
//     #[test]
//     fn clique() {
//         generic_test_exec(
//             "./src/rsophus/io/data/MIT.g2o".to_string(),
//             790.0,
//             StopReason::IterReached,
//         );
//     }
// }
