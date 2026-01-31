use std::collections::HashMap;

use crate::nalgebra_lie::lie::*;

use crate::rsophus::solvers::solver::*;
use crate::rsophus::solvers::solver_traits::*;

use crate::rsophus::edges::edge::{EdgeTrait, EdgeTraitBase};
use crate::rsophus::io::*;
use crate::rsophus::vertices::vertex::{SE2Vertex, SE3Vertex, SO3Vertex, VertexTrait};
use nalgebra as na;

#[derive(Clone)]
pub struct MarginalizedFactor {
    pub eliminated_id: usize,
    pub parent_ids: Vec<usize>,
    pub r_matrix: na::DMatrix<f64>,
    pub t_matrices: Vec<na::DMatrix<f64>>,
    pub d_vector: na::DVector<f64>,
}

#[derive(Clone)]
pub struct LinearizedNeighborEdge {
    pub vertices: Vec<usize>,
    pub jacobians: Vec<na::DMatrix<f64>>,
    pub residual: na::DVector<f64>,
}

impl LinearizedNeighborEdge {
    pub fn new(v_ids: Vec<usize>, jacs: Vec<na::DMatrix<f64>>, res: na::DVector<f64>) -> Self {
        Self {
            vertices: v_ids,
            jacobians: jacs,
            residual: res,
        }
    }
}

// Implement your EdgeTrait for the N-ary case
impl EdgeTraitBase for LinearizedNeighborEdge {
    fn get_vertices(&self) -> Vec<usize> {
        self.vertices.clone()
    }
    fn get_vertices_size(&self) -> usize {
        self.vertices.len()
    }
    fn get_residual_size(&self) -> usize {
        self.residual.len()
    }

    fn get_info_sqrt(&self) -> na::DMatrix<f64> {
        // Since we QR-factored a whitened system, the new edge is already normalized.
        na::DMatrix::identity(self.get_residual_size(), self.get_residual_size())
    }

    fn get_jacobian(&self, idx: usize) -> na::DMatrixView<'_, f64> {
        self.jacobians[idx].as_view()
    }

    fn get_info(&self) -> na::DMatrixView<'_, f64> {
        unimplemented!("Return Identity view")
    }
}

impl EdgeTrait for LinearizedNeighborEdge {
    fn compute_jacobians(&mut self, _v: &[&dyn VertexTrait]) { /* Constant */
    }
    fn get_residual(&self, _v: &[&dyn VertexTrait]) -> na::DVector<f64> {
        self.residual.clone()
    }
}
pub struct BayesClique {
    pub frontal_ids: Vec<usize>,
    pub separator_ids: Vec<usize>,

    // R * delta_frontal + sum(T_i * delta_sep_i) = d
    pub r_matrix: na::DMatrix<f64>,
    pub t_matrices: Vec<na::DMatrix<f64>>,
    pub d_vector: na::DVector<f64>,

    pub children: Vec<usize>,
    pub parent: Option<usize>,
}

// pub struct BayesClique {
//     pub frontal_ids: Vec<usize>,
//     pub separator_ids: Vec<usize>,
//
//     pub r_matrix: na::DMatrix<f64>, // Upper triangular (Frontal)
//     pub t_matrices: Vec<na::DMatrix<f64>>, // One per separator variable
//     pub d_vector: na::DVector<f64>, // Residual
//
//     pub children: Vec<usize>,  // IDs of child cliques
//     pub parent: Option<usize>, // ID of parent clique
// }

pub struct BayesTree {
    pub cliques: HashMap<usize, BayesClique>,
    pub root: Option<usize>,
}

/// Free function to transform a Factor Graph into a Bayes Tree
pub fn build_bayes_tree(solver: &mut SolverBase, order: Vec<usize>) -> BayesTree {
    let mut tree = BayesTree {
        cliques: HashMap::new(),
        root: Option::None,
    };
    solver.compute_all_jacobians();

    let mut active_factors: Vec<Box<dyn EdgeTrait>> = Vec::new();
    for &e_id in solver.edges.keys() {
        if let Some(edge_copy) = solver.get_edge_copy(e_id) {
            let j = edge_copy.get_jacobian(0);
            // println!("{j}");
            active_factors.push(edge_copy);
        }
    }

    // ... inside the loop ...

    // [FIXED] Register as a child for the future parent:
    // Sort separator by elimination rank, not by ID value.

    // [FIX] Mechanism to link children to parents
    // Map: Parent_Variable_ID -> List of Child_Clique_IDs
    let mut pending_children: HashMap<usize, Vec<usize>> = HashMap::new();

    for (step, &v_id) in order.iter().enumerate() {
        // ... (Factor identification logic remains the same) ...
        let mut involved_factors = Vec::new();
        let mut remaining_factors = Vec::new();

        for factor in active_factors {
            if factor.get_vertices().contains(&v_id) {
                involved_factors.push(factor);
            } else {
                remaining_factors.push(factor);
            }
        }
        active_factors = remaining_factors;

        // ... (Separator logic remains the same) ...
        let mut separator_set: std::collections::HashSet<usize> = involved_factors
            .iter()
            .flat_map(|f| f.get_vertices())
            .filter(|&id| id != v_id)
            .collect();

        let mut elimination_rank = HashMap::new();
        for (rank, &v_id) in order.iter().enumerate() {
            elimination_rank.insert(v_id, rank);
        }
        // Sorting is important to deterministically pick the "next" parent
        let mut separator_ids: Vec<usize> = separator_set.into_iter().collect();
        separator_ids.sort_by_key(|id| elimination_rank.get(id).unwrap());
        // separator_ids.sort();

        let result = elimination_general(solver, v_id, &separator_ids, &mut involved_factors);

        active_factors.push(result.new_edge);

        let clique_id = step;
        let mut clique = BayesClique::new(v_id, separator_ids.clone(), result.marginalized_factor);

        // [FIX] Adopt children:
        // If previous cliques listed 'v_id' as their parent-connector, add them now.
        if let Some(children) = pending_children.remove(&v_id) {
            clique.children = children;
            // Optionally set the parent pointer in the child cliques here if you have a RefCell/unsafe,
            // but for solve_recursive (top-down), only the 'children' list is strictly necessary.
        }

        // [FIX] Register as a child for the future parent:
        // The parent of this clique is the clique that will eventually eliminate
        // the FIRST variable in our separator.
        if let Some(&parent_var_id) = separator_ids.first() {
            pending_children
                .entry(parent_var_id)
                .or_default()
                .push(clique_id);
        } else {
            // No separator = No parent. This is the root.
            tree.root = Some(clique_id);
        }

        tree.cliques.insert(clique_id, clique);
        // variable_to_clique.insert(v_id, clique_id); // Not strictly needed for the solve
    }

    // Verify root (Edge case: disjoint graphs might produce multiple roots,
    // but assuming one connected component for now).
    // If the graph is valid, the last clique created is usually the root.
    if tree.root.is_none() && !tree.cliques.is_empty() {
        let last_step = tree.cliques.len() - 1;
        tree.root = Some(last_step);
    }

    tree
}

impl BayesTree {
    pub fn solve(&self, solver: &mut SolverBase) {
        // Start at the root and go down
        if let Some(root_id) = self.root {
            self.solve_recursive(root_id, solver);
        }
    }

    fn solve_recursive(&self, clique_id: usize, solver: &mut SolverBase) {
        let clique = &self.cliques[&clique_id];

        // 1. Solve for frontal variables using the parent's solved values
        back_substitute(solver, clique);

        // 2. Recurse to children
        for &child_id in &clique.children {
            self.solve_recursive(child_id, solver);
        }
    }
}

pub struct EliminationResult {
    pub marginalized_factor: MarginalizedFactor,
    pub new_edge: Box<dyn EdgeTrait>,
}

pub fn elimination_general(
    solver: &SolverBase,
    v_id: usize,
    separator_ids: &[usize],
    edges: &mut Vec<Box<dyn EdgeTrait>>,
) -> EliminationResult {
    // 1. Query vertex data
    let v_a = solver.query_vertices(&[v_id])[0];
    let neighbors = solver.query_vertices(separator_ids);

    let dim_a = v_a.get_optim_size();
    let neighbor_dims: Vec<usize> = neighbors.iter().map(|v| v.get_optim_size()).collect();
    let total_neighbor_dim: usize = neighbor_dims.iter().sum();

    let total_rows: usize = edges.iter().map(|e| e.get_residual_size()).sum();
    let total_cols = dim_a + total_neighbor_dim;

    let mut a_mat = na::DMatrix::<f64>::zeros(total_rows, total_cols);
    let mut b_vec = na::DVector::<f64>::zeros(total_rows);

    // 2. Build the System (Whitening + Block Placement)
    let mut current_row = 0;
    for edge in edges.iter_mut() {
        let e_rows = edge.get_residual_size();
        let info_sqrt = edge.get_info_sqrt();
        let e_vertices = edge.get_vertices();
        let vv = solver.query_vertices(e_vertices.as_slice());
        edge.compute_jacobians(vv.as_slice());

        for (local_idx, &id) in e_vertices.iter().enumerate() {
            let jac = edge.get_jacobian(local_idx);
            // DEBUG: Check if the Jacobian is surprisingly zero
            if jac.iter().all(|&x| x == 0.0) {
                println!(
                    "Warning: Edge connecting to vertex {} has a zero Jacobian!",
                    id
                );
                // println!("{jac}");
                // panic!();
            }
            let whitened_jac = &info_sqrt * jac;

            let col_offset = if id == v_id {
                0
            } else {
                // Find neighbor offset
                let mut offset = dim_a;
                let mut found = false;
                for (n_idx, &s_id) in separator_ids.iter().enumerate() {
                    if s_id == id {
                        found = true;
                        break;
                    }
                    offset += neighbor_dims[n_idx];
                }
                if !found {
                    continue;
                } // Vertex not in this clique
                offset
            };

            a_mat
                .view_mut((current_row, col_offset), (e_rows, jac.ncols()))
                .copy_from(&whitened_jac);
        }

        // Pass the actual vertices to get current residual
        let vertex_refs = solver.query_vertices(&e_vertices);
        let res = edge.get_residual(&vertex_refs);
        b_vec
            .rows_mut(current_row, e_rows)
            .copy_from(&(-info_sqrt * res));
        current_row += e_rows;
    }

    // 3. QR Factorization
    let qr = a_mat.qr();
    let r_full = qr.r(); // This is size (N x N) if M > N
    let d_vec = qr.q().transpose() * b_vec;

    // 4. Extract MarginalizedFactor (R, T, d)
    let r_matrix = r_full.view((0, 0), (dim_a, dim_a)).into_owned();
    let mut t_matrices = Vec::new();
    let mut offset = dim_a;
    for &dim_n in &neighbor_dims {
        t_matrices.push(r_full.view((0, offset), (dim_a, dim_n)).into_owned());
        offset += dim_n;
    }

    let marginalized_factor = MarginalizedFactor {
        eliminated_id: v_id,
        parent_ids: separator_ids.to_vec(),
        r_matrix,
        t_matrices,
        d_vector: d_vec.rows(0, dim_a).into_owned(),
    };
    // 4. Extract MarginalizedFactor (The part for v_id)
    // ... (your existing code for r_matrix and t_matrices is fine) ...

    // 5. Extract LinearizedNeighborEdge (The "Marginal" for the next step)
    // Calculate remaining rows based on the R matrix itself, not the original system
    let r_rows = r_full.nrows();
    let meaningful_remaining_rows = r_rows - dim_a;

    let mut a_tilde_blocks = Vec::new();
    let mut offset = dim_a;
    for &dim_n in &neighbor_dims {
        a_tilde_blocks.push(
            r_full
                .view((dim_a, offset), (meaningful_remaining_rows, dim_n))
                .into_owned(),
        );
        offset += dim_n;
    }

    let new_edge = Box::new(LinearizedNeighborEdge::new(
        separator_ids.to_vec(),
        a_tilde_blocks,
        // Ensure d_vec is also sliced correctly
        d_vec.rows(dim_a, meaningful_remaining_rows).into_owned(),
    ));

    EliminationResult {
        marginalized_factor,
        new_edge,
    }
}

pub fn back_substitute(solver: &mut SolverBase, clique: &BayesClique) {
    // solver.compute_all_jacobians();
    // 1. Accumulate the contribution from the already-solved separator (parents)
    // Formula: sum = T_1 * delta_s1 + T_2 * delta_s2 + ...
    let mut separator_contribution = na::DVector::zeros(clique.r_matrix.nrows());

    // We query the solver for the parent vertices to get their current deltas
    let separator_vertices = solver.query_vertices(&clique.separator_ids);

    for (i, v_parent) in separator_vertices.iter().enumerate() {
        // We need the delta computed in previous back-substitution steps
        let delta_s = v_parent.get_local_delta();
        println!("{delta_s}");
        separator_contribution += &clique.t_matrices[i] * delta_s;
    }

    // 2. Compute Right Hand Side: b' = d - (T * delta_s)
    let rhs = &clique.d_vector - separator_contribution;
    // println!("{}", clique.r_matrix);

    // 3. Solve the Upper Triangular system: R * delta_f = rhs
    // R is guaranteed to be upper triangular because it comes from QR/Cholesky
    let delta_f_full = clique
        .r_matrix
        .solve_upper_triangular(&rhs)
        .expect("Rank deficiency in Bayes Tree: R matrix is singular");

    // 4. Update the Frontal Variables in the Solver
    let mut current_row = 0;

    // Step 1: Collect IDs and Dimensions (Immutable borrow of solver)

    let frontal_info: Vec<(usize, usize)> = clique
        .frontal_ids
        .iter()
        .copied()
        .zip(solver.query_vertices(&clique.frontal_ids))
        .map(|(id, v)| (id, v.get_optim_size()))
        .collect();

    // Step 2: Apply updates (Mutable borrow of solver)
    for (v_id, dim) in frontal_info {
        let delta_v = delta_f_full.rows(current_row, dim).into_owned();

        // Directly access the solver's internal map or use a trait method
        // This works because the previous immutable borrow is now dropped
        if let Some(v) = solver.get_vertex_mut(v_id) {
            v.set_local_delta(delta_v);
        }

        current_row += dim;
    }
}

impl BayesClique {
    pub fn new(v_id: usize, separator_ids: Vec<usize>, m_factor: MarginalizedFactor) -> Self {
        Self {
            // The variable being eliminated in this step
            frontal_ids: vec![v_id],

            // The variables this clique remains conditional upon
            separator_ids,

            // Mathematical data from the QR factorization
            r_matrix: m_factor.r_matrix,
            t_matrices: m_factor.t_matrices,
            d_vector: m_factor.d_vector,

            // Tree pointers (to be linked during symbolic elimination or tree building)
            children: Vec::new(),
            parent: None,
        }
    }
}

pub fn compute_elimination_order(solver: &SolverBase) -> Vec<usize> {
    let mut order = Vec::new();
    let mut landmarks = Vec::new();
    let mut poses = Vec::new();

    for (&id, vertex) in &solver.vertices {
        // [FIX] Skip vertices that are fixed / not optimizable.
        // They act as boundary conditions (anchors) and should not be eliminated.
        if !vertex.is_optimizable() {
            continue;
        }

        // Separate by type (assuming size 3 is landmark, 6 is pose)
        if vertex.get_optim_size() == 3 {
            landmarks.push(id);
        } else {
            poses.push(id);
        }
    }

    // Sort by degree (Minimum Degree Heuristic)
    landmarks.sort_by_key(|&id| solver.find_edges_connected_to(id).len());
    poses.sort_by_key(|&id| solver.find_edges_connected_to(id).len());

    order.extend(landmarks);
    order.extend(poses);

    order
}

fn generic_test_exec(path: String, chi_lt: f64, stop_reason: StopReason) {
    let mut s = parse_to_solver(path).unwrap();

    // 1. Fix the Gauge (Anchor the map)
    let gauge = *s.vertices.keys().max().unwrap();
    if let Some(v) = s.vertices.get_mut(&gauge) {
        v.optimizable(false);
    }

    for _iteration in 0..10 {
        for v in s.vertices.values_mut() {
            v.set_local_delta(na::DVector::zeros(v.get_optim_size()));
        }

        s.compute_all_jacobians();
        let order = compute_elimination_order(&s);
        // You must clone the solver state or rebuild the tree because
        // build_bayes_tree currently "consumes" the graph.
        let mut bayes_tree = build_bayes_tree(&mut s, order);
        bayes_tree.solve(&mut s);
        // ... update vertices ...
        println!("{}", s.get_chi2());
        if s.get_chi2() < chi_lt {
            break;
        }

        for vertex in s.vertices.values_mut() {
            let delta = vertex.get_local_delta();
            vertex.delta_update(&delta);
        }
    }

    // 6. Validation
    let final_chi2 = s.get_chi2();
    println!("Final Chi2: {}", final_chi2);

    assert!(
        final_chi2 < chi_lt,
        "Optimization failed to reach target Chi2: {} >= {}",
        final_chi2,
        chi_lt
    );
}

#[cfg(test)]
mod test_io {

    #![allow(unused_variables)]
    use crate::{
        assert_matrices_approx_eq,
        rsophus::utils::{is_symetric, is_symetric_d},
    };

    use super::*;
    #[test]
    fn clique() {
        generic_test_exec(
            "./src/rsophus/io/data/MIT.g2o".to_string(),
            790.0,
            StopReason::IterReached,
        );
    }
}
