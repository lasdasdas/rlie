///// Free function to transform a Factor Graph into a Bayes Tree
//pub fn build_bayes_tree(solver: &mut SolverBase, order: Vec<usize>) -> BayesTree {
//    // 1. Initialize an empty Bayes Tree structure
//    let mut tree = BayesTree {
//        cliques: HashMap::new(),
//        root: Option::None,
//    };
//
//    // 2. Linearization step: Ensure all Jacobians are calculated for the factors
//    solver.compute_all_jacobians();
//
//    // 3. Extract all factors (edges) from the solver to begin the elimination process
//    let mut active_factors: Vec<Box<dyn EdgeTrait>> = Vec::new();
//    for &e_id in solver.edges.keys() {
//        if let Some(edge_copy) = solver.get_edge_copy(e_id) {
//            // Jacobians represent the linearized constraints between variables
//            let j = edge_copy.get_jacobian(0);
//            active_factors.push(edge_copy);
//        }
//    }
//
//    // 4. Track which cliques are waiting to be attached to their parent
//    // Key: Variable ID that will "adopt" children. Value: List of Clique IDs.
//    let mut pending_children: HashMap<usize, Vec<usize>> = HashMap::new();
//
//    // 5. Main Elimination Loop: Process variables in the specified elimination order
//    for (step, &v_id) in order.iter().enumerate() {
//
//        // 6. Partition factors: Find factors connected to the current variable (v_id)
//        let mut involved_factors = Vec::new();
//        let mut remaining_factors = Vec::new();
//
//        for factor in active_factors {
//            if factor.get_vertices().contains(&v_id) {
//                involved_factors.push(factor); // These will be "eliminated"
//            } else {
//                remaining_factors.push(factor); // These stay in the pool
//            }
//        }
//        // Update the pool of factors for the next iteration
//        active_factors = remaining_factors;
//
//        // 7. Determine the "Separator": All variables connected to v_id through involved_factors
//        let separator_set: std::collections::HashSet<usize> = involved_factors
//            .iter()
//            .flat_map(|f| f.get_vertices())
//            .filter(|&id| id != v_id) // Exclude the variable being eliminated
//            .collect();
//
//        // 8. Create a mapping of Variable ID -> Position in elimination order
//        // This is critical for determining the tree's hierarchical structure.
//        let mut elimination_rank = HashMap::new();
//        for (rank, &v_id) in order.iter().enumerate() {
//            elimination_rank.insert(v_id, rank);
//        }
//
//        // 9. Sort the separator by elimination rank
//        // The variable in the separator with the LOWEST rank (first to be eliminated)
//        // will become the parent connector.
//        let mut separator_ids: Vec<usize> = separator_set.into_iter().collect();
//        separator_ids.sort_by_key(|id| elimination_rank.get(id).unwrap());
//
//        // 10. Perform the marginalization math (QR decomposition usually happens here)
//        // result.marginalized_factor = the conditional $P(v_id | separator)$
//        // result.new_edge = the new "filler" factor linking all variables in the separator
//        let result = elimination_general(solver, v_id, &separator_ids, &mut involved_factors);
//
//        // 11. Add the new "filler" factor back into the pool of active factors
//        active_factors.push(result.new_edge);
//
//        // 12. Create the Clique (The node in the Bayes Tree)
//        let clique_id = step;
//        let mut clique = BayesClique::new(v_id, separator_ids.clone(), result.marginalized_factor);
//
//        // 13. [Adoption] If this variable was a "parent connector" for earlier cliques,
//        // attach those cliques as children of this one.
//        if let Some(children) = pending_children.remove(&v_id) {
//            clique.children = children;
//        }
//
//        // 14. [Parent Finding] Determine where this clique connects in the future
//        if let Some(&parent_var_id) = separator_ids.first() {
//            // If there's a separator, the first variable in the sorted list is the parent
//            pending_children
//                .entry(parent_var_id)
//                .or_default()
//                .push(clique_id);
//        } else {
//            // 15. If the separator is empty, this clique has no parent; it is the root
//            tree.root = Some(clique_id);
//        }
//
//        // 16. Store the completed clique in the tree
//        tree.cliques.insert(clique_id, clique);
//    }
//
//    // 17. Final Safety Check: If no root was explicitly set (e.g. empty graph),
//    // the last eliminated clique is the root.
//    if tree.root.is_none() && !tree.cliques.is_empty() {
//        let last_step = tree.cliques.len() - 1;
//        tree.root = Some(last_step);
//    }
//
//    tree
//}
