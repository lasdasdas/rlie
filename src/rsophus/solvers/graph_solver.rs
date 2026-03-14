use std::collections::BTreeMap;

extern crate nalgebra;
use nalgebra as na;

use crate::rsophus::edges::edge::EdgeTrait;
use crate::rsophus::solvers::shared_solver_base::SharedSolverBase;
use crate::rsophus::solvers::solver::JacobianWorkspace;
use crate::rsophus::solvers::solver_traits::SolverTraitsInterface;
use crate::rsophus::solvers::solver_traits::{
    SolveResult, SolverAlgTrait, SolverTraits, StopReason,
};
use crate::rsophus::solvers::sparse_workspace::SparseWorkspace;
use crate::rsophus::utils::SillyTimer;
use crate::rsophus::vertices::vertex::VertexTrait;

pub struct GraphSolver {
    pub base: SharedSolverBase,
    pub sparse_ws: Option<SparseWorkspace>,
    pub jacobian_ws: JacobianWorkspace,
}

impl Default for GraphSolver {
    fn default() -> Self {
        Self {
            base: SharedSolverBase::default(),
            sparse_ws: None,
            jacobian_ws: JacobianWorkspace::default(),
        }
    }
}

impl GraphSolver {
    pub fn vertices(&self) -> &BTreeMap<usize, Box<dyn VertexTrait>> {
        &self.base.vertices
    }

    pub fn vertices_mut(&mut self) -> &mut BTreeMap<usize, Box<dyn VertexTrait>> {
        &mut self.base.vertices
    }

    pub fn edges(&self) -> &BTreeMap<usize, Box<dyn EdgeTrait>> {
        &self.base.edges
    }

    pub fn edges_mut(&mut self) -> &mut BTreeMap<usize, Box<dyn EdgeTrait>> {
        &mut self.base.edges
    }

    pub fn new() -> Self {
        Self {
            base: SharedSolverBase::default(),
            sparse_ws: None,
            jacobian_ws: JacobianWorkspace::default(),
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub struct LM;
#[derive(Debug, Copy, Clone)]
pub struct LMparams {
    max_iter: usize,
    grad_tol: f64,
    step_tol: f64,
    chi2_tol: f64,
    max_lambda: f64,
    init_lambda: f64,
}

impl Default for LMparams {
    fn default() -> Self {
        Self {
            max_iter: 20,
            grad_tol: 1e-8,
            step_tol: 1e-5,
            chi2_tol: 1e-3,
            max_lambda: 1e9,
            init_lambda: 1e-4,
        }
    }
}
#[derive(Default, Debug, Copy, Clone)]
pub struct GN;

#[derive(Debug, Copy, Clone)]
pub struct GNparams {
    max_iter: usize,
    grad_tol: f64,
    step_tol: f64,
    chi2_tol: f64,
    max_lambda: f64,
    init_lambda: f64,
}

impl Default for GNparams {
    fn default() -> Self {
        Self {
            max_iter: 20,
            grad_tol: 1e-8,
            step_tol: 1e-8,
            chi2_tol: 1e-8,
            max_lambda: 1e9,
            init_lambda: 1e-6,
        }
    }
}
impl SolverAlgTrait for LM {
    type Opts = LMparams;
}

impl SolverAlgTrait for GN {
    type Opts = GNparams;
}

impl SolverTraits<GN> for GraphSolver {
    fn solve(&mut self, opts: GNparams) -> SolveResult {
        let mut s = SillyTimer::new("build time");
        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();

        let gn = opts;
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.get_chi2();
        s.now_and_reset("build_finished");

        for iter in 0..gn.max_iter {
            self.sparse_ws.as_mut().unwrap().reset_val();
            self.linearize();

            // Stop condition 1: Gradient norm small enough
            let max_abs_gradient = self
                .sparse_ws
                .as_ref()
                .unwrap()
                .neg_grad
                .iter()
                .map(|t| t.abs())
                .fold(0.0, f64::max);

            if max_abs_gradient < gn.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            {
                let sparse_ws = self.sparse_ws.as_mut().unwrap();
                sparse_ws.solve();
            }

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            let mut nm = self.base.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);

            if new_chi2 < curr_chi2 {
                if curr_chi2 - new_chi2 < gn.chi2_tol {
                    curr_chi2 = new_chi2;
                    println!("GN exit, condition 2");
                    break;
                }

                self.base.vertices = nm;
                self.print_info_extra();
                curr_chi2 = new_chi2;

                println!("{iter}, {curr_chi2}");
            } else {
                println!("GN exit, condition 3 (no improvement)");
                break;
            }
        }

        SolveResult {
            chi: curr_chi2,
            err: self.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraits<LM> for GraphSolver {
    fn solve(&mut self, opts: LMparams) -> SolveResult {
        //         // LM params
        let mut s = SillyTimer::new("build time");
        let lm = opts;
        let mut lambda = lm.init_lambda;

        self.base.compute_vertex_map();
        self.base.compute_edge_map();
        self.build_ws();
        self.fill_jacobian_ws();
        let mut curr_chi2 = self.get_chi2();
        s.now_and_reset(">>>build stage");

        let mut sf = SillyTimer::new("full loop----------------");
        for n in 0..lm.max_iter {
            let mut s = SillyTimer::new("iter");

            // reset older values in cache
            self.sparse_ws.as_mut().unwrap().reset_val();
            s.now_and_reset("reset");

            // Linearize for current state
            self.linearize();
            s.now_and_reset("linearize");

            // Stop condition 1: Gradient is not fine enough
            let max_abs_gradient = self
                .sparse_ws
                .as_mut()
                .unwrap()
                .neg_grad
                .iter()
                .map(|t| t.abs())
                .fold(0.0, f64::max);

            if max_abs_gradient < lm.grad_tol {
                return SolveResult {
                    chi: curr_chi2,
                    err: self.get_residual().norm(),
                    stop_reason: StopReason::GradientThresh,
                };
            }

            // LM dampening factor
            {
                let hessian = &mut self.sparse_ws.as_mut().unwrap().mat;
                for i in 0..hessian.nrows() {
                    if let Some(element) = hessian.get_mut(i, i) {
                        *element += lambda;
                    }
                }
            }

            let sparse_ws = self.sparse_ws.as_mut().unwrap();
            sparse_ws.solve();

            let sparse_ws = self.sparse_ws.as_ref().unwrap();
            // Stop condition 2: Solution found
            s.now_and_reset("solve");
            let mut nm = self.base.vertices.clone();
            self.faux_update_delta(&mut nm, &sparse_ws.neg_grad);
            let new_chi2 = self.faux_get_chi2(&nm);
            s.now_and_reset("system clone");

            if new_chi2 < curr_chi2 {
                self.base.vertices = nm;
                lambda /= 10.0;
                sf.now_and_reset("update done------------");
                // Stop condition 3: No progress made on optimization

                if curr_chi2 - new_chi2 < lm.chi2_tol {
                    curr_chi2 = new_chi2;
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.get_residual().norm(),
                        stop_reason: StopReason::ChiThresh,
                    };
                }

                curr_chi2 = new_chi2;

                println!("{n} , {curr_chi2} , {lambda}");
            } else {
                lambda *= 10.0;
                // Stop condition 4: Lambda is to high for results
                if lambda > lm.max_lambda {
                    return SolveResult {
                        chi: curr_chi2,
                        err: self.get_residual().norm(),
                        stop_reason: StopReason::MaxLambda,
                    };
                }
            }
        }
        SolveResult {
            chi: curr_chi2,
            err: self.get_residual().norm(),
            stop_reason: StopReason::IterReached,
        }
    }
}

impl SolverTraitsInterface for GraphSolver {
    fn get_edges_by_vertex(&self, vertex_id: usize) -> Vec<usize> {
        self.base.get_edges_by_vertex(vertex_id)
    }
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        self.base.add_vertex(in_)
    }
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        self.base.add_edge(in_)
    }
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.base.add_vertex_i(i, in_)
    }
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.base.add_edge_i(i, in_)
    }
    fn get_vertex_id(&self) -> usize {
        self.base.get_vertex_id()
    }
    fn get_edge_id(&self) -> usize {
        self.base.get_edge_id()
    }
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        self.base.query_vertices(indices)
    }
    fn query_vertices_static<'a>(
        vertices: &'a BTreeMap<usize, Box<dyn VertexTrait>>,
        indices: &[usize],
    ) -> Vec<&'a dyn VertexTrait> {
        SharedSolverBase::query_vertices_static(vertices, indices)
    }
    fn update_delta(&mut self, delta: &na::DVector<f64>) {
        self.base.update_delta(delta)
    }
    fn get_residual(&self) -> na::DVector<f64> {
        self.base.get_residual()
    }
    fn get_residual_i(&self) -> na::DVector<f64> {
        self.base.get_residual_i()
    }
    fn get_chi2(&self) -> f64 {
        self.base.get_chi2()
    }
    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        self.base.prune_graph_less_than(max_vertex)
    }
    fn get_ws(&mut self) -> &mut SparseWorkspace {
        self.base.get_ws()
    }
    fn build_ws(&mut self) {
        self.base.build_ws()
    }
    fn linearize(&mut self) {
        self.base.linearize()
    }
    fn compute_all_jacobians(&mut self) {
        self.base.compute_all_jacobians()
    }
}

impl GraphSolver {
    fn fill_jacobian_ws(&mut self) {
        self.jacobian_ws = JacobianWorkspace::default();
    }

    fn faux_update_delta(
        &self,
        vertices: &mut BTreeMap<usize, Box<dyn VertexTrait>>,
        delta: &na::DVector<f64>,
    ) {
        let (vertex_map, _vertex_acc) = &self.base.vertex_map;

        for (key, vertex) in vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            if let Some(offset) = vertex_map.get(key) {
                let vtx_size = vertex.get_optim_size();
                let mut curr = na::DVector::<f64>::zeros(vtx_size);
                curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
                vertex.delta_update(&curr);
            }
        }
    }

    fn faux_get_chi2(&self, vertices: &BTreeMap<usize, Box<dyn VertexTrait>>) -> f64 {
        let mut chi2 = 0.0;
        for edge in self.base.edges.values() {
            let ii = edge.get_vertices();
            let vvec: Vec<&dyn VertexTrait> = ii
                .iter()
                .filter_map(|x| vertices.get(x).map(|v| v.as_ref()))
                .collect();
            let res = edge.get_residual(&vvec);
            let info = edge.get_info();
            chi2 += res.clone().dot(&(info * res));
        }
        chi2
    }

    fn print_info_extra(&self) {
        println!(
            "GraphSolver: vertices: {}, edges: {}",
            self.base.vertices.len(),
            self.base.edges.len()
        );
    }
}
