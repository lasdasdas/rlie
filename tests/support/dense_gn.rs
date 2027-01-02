#![allow(dead_code)]

use nalgebra as na;

use super::solver_contract_scope::rlie::solvers::graph::Graph;

pub fn dense_solve_step(graph: &mut Graph) -> na::DVector<f64> {
    graph.compute_all_jacobians().unwrap();
    let layout = graph.vertex_layout().unwrap();
    let n = layout.total_dof;
    let mut h = na::DMatrix::<f64>::zeros(n, n);
    let mut b = na::DVector::<f64>::zeros(n);

    for fid in graph.factor_ids() {
        let factor = graph.factor_raw(fid).unwrap();
        let vids = factor.get_vertices();
        let vvec = graph.query_vertices(&vids).unwrap();
        let local_h = factor.try_get_hessian().unwrap();
        let local_b = factor.try_get_linear_term(vvec.as_slice()).unwrap();
        let mut blocks = Vec::with_capacity(vids.len());
        let mut cursor = 0usize;
        for &vid in &vids {
            let dim = layout.dim(vid).unwrap();
            let go = layout.offset(vid).unwrap();
            blocks.push((go, dim, cursor));
            cursor += dim;
        }
        assert_eq!(cursor, local_h.nrows(), "local hessian size mismatch");
        assert_eq!(cursor, local_b.len(), "local gradient size mismatch");

        for &(go_i, di, lo_i) in &blocks {
            for r in 0..di {
                b[go_i + r] += local_b[lo_i + r];
            }
            for &(go_j, dj, lo_j) in &blocks {
                for r in 0..di {
                    for c in 0..dj {
                        h[(go_i + r, go_j + c)] += local_h[(lo_i + r, lo_j + c)];
                    }
                }
            }
        }
    }

    for (&id, &offset) in &layout.offsets {
        let v = graph.vertex_raw(id).unwrap();
        if v.is_optimizable() {
            continue;
        }
        let dim = layout.dim(id).unwrap();
        for k in 0..dim {
            let idx = offset + k;
            for c in 0..n {
                h[(idx, c)] = 0.0;
                h[(c, idx)] = 0.0;
            }
            h[(idx, idx)] = 1.0;
            b[idx] = 0.0;
        }
    }

    h.clone()
        .lu()
        .solve(&b)
        .unwrap_or_else(|| panic!("dense solve failed (singular system)"))
}

pub fn run_dense_gn(graph: &mut Graph, max_iter: usize) {
    for _ in 0..max_iter {
        let delta = dense_solve_step(graph);
        graph.update_delta(&delta).unwrap();
    }
}
