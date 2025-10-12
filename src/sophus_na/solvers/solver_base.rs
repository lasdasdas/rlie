#![allow(dead_code)]
#![allow(non_snake_case)]
#![allow(unexpected_cfgs)]

extern crate nalgebra;

use nalgebra as na;
use std::collections::BTreeMap;

use crate::assert_no_nan;
use crate::sophus_na::edges::sophus_edge::EdgeTrait;
use crate::sophus_na::vertices::sophus_vertex::VertexTrait;

#[derive(Default, Clone)]
pub struct SolverBase {
    pub edges: BTreeMap<usize, Box<dyn EdgeTrait>>,
    pub vertices: BTreeMap<usize, Box<dyn VertexTrait>>,
}

pub trait SolverTraitsInterface {
    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize;
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize;
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize;
    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize;
    // fn add_edge_i<T: EdgeTrait>(&mut self, i: usize, in_: T) -> usize;
    fn get_vertex_id(&self) -> usize;
    fn get_edge_id(&self) -> usize;
    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait>;
    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize);
    fn update_delta(&mut self, delta: na::DVector<f64>);
    // fn get_x(&self) -> na::DVector<f64>;
    fn get_residual(&self) -> na::DVector<f64>;
    fn get_residual_i(&self) -> na::DVector<f64>;
    fn get_mahalobis(&self) -> f64;
    fn get_chi2(&self) -> f64;
    fn prune_graph_less_than(&mut self, max_vertex: usize);
}

impl SolverTraitsInterface for SolverBase {
    fn get_chi2(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)];
        }
        acc / 2.0
    }
    fn get_mahalobis(&self) -> f64 {
        let mut acc = 0.0;
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();
            let vvec = self.query_vertices(&ii);
            let r = edge.get_residual(vvec.as_slice());
            let i = edge.get_info();

            acc += (r.transpose() * i * r)[(0, 0)].sqrt();
        }
        acc
    }
    fn add_vertex_i(&mut self, i: usize, in_: Box<dyn VertexTrait>) -> usize {
        self.vertices.insert(i, in_);
        i
    }

    fn add_edge_i(&mut self, i: usize, in_: Box<dyn EdgeTrait>) -> usize {
        self.edges.insert(i, in_);
        i
    }

    fn add_vertex<T: VertexTrait + 'static>(&mut self, in_: T) -> usize {
        let newid = self.get_vertex_id();
        self.vertices.insert(newid, Box::new(in_));
        newid
    }
    fn add_edge<T: EdgeTrait>(&mut self, in_: T) -> usize {
        let newid = self.get_edge_id();
        self.edges.insert(newid, Box::new(in_));
        newid
    }

    fn query_vertices(&self, indices: &[usize]) -> Vec<&dyn VertexTrait> {
        let q: Vec<&dyn VertexTrait> = indices
            .iter()
            .map(|x| self.vertices.get(x).unwrap().as_ref())
            .collect();

        q
    }

    fn get_vertex_id(&self) -> usize {
        let findopt = self.vertices.iter().next_back();

        match findopt {
            None => 0,
            _ => *findopt.unwrap().0 + 1,
        }
    }

    fn get_edge_id(&self) -> usize {
        let findopt = self.edges.iter().next_back();

        match findopt {
            None => 0,
            _ => *findopt.unwrap().0 + 1,
        }
    }

    fn get_edge_map(&self) -> (BTreeMap<usize, usize>, usize) {
        let mut edge_map = BTreeMap::<usize, usize>::new();
        let mut edge_acc = 0;
        // TODO, skip non optimizable?
        for (_key, edge) in self.edges.iter() {
            edge_map.insert(*_key, edge_acc);
            edge_acc += edge.get_residual_size();
        }
        (edge_map, edge_acc)
    }

    fn get_vertex_map(&self) -> (BTreeMap<usize, usize>, usize) {
        let mut vertex_map = BTreeMap::<usize, usize>::new();
        let mut vertex_acc = 0;
        for (_key, vertex) in self.vertices.iter() {
            // if !vertex.is_optimizable() {
            //     continue;
            // }
            vertex_map.insert(*_key, vertex_acc);
            vertex_acc += vertex.get_optim_size();
        }
        (vertex_map, vertex_acc)
    }
    fn update_delta(&mut self, delta: na::DVector<f64>) {
        let (vertex_map, _vertex_acc) = self.get_vertex_map();

        for (_key, vertex) in self.vertices.iter_mut() {
            if !vertex.is_optimizable() {
                continue;
            }
            let offset = vertex_map.get(_key).unwrap();
            let vtx_size = vertex.get_optim_size();
            let mut curr = na::DVector::<f64>::zeros(vtx_size);
            curr.copy_from(&delta.view((*offset, 0), (vtx_size, 1)));
            assert_no_nan!(curr);
            vertex.delta_update(&curr);
        }
    }

    fn get_residual_i(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = self.get_edge_map();
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual_i(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();
            // ret.view_mut((*offset_edge, 0), residual.shape())
            //     .copy_from(&residual);

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            v += residual;
        }
        ret
    }

    fn get_residual(&self) -> na::DVector<f64> {
        let (edge_map, edge_acc) = self.get_edge_map();
        let mut ret = na::DVector::<f64>::zeros(edge_acc);

        for (_key, edge) in self.edges.iter() {
            // Indices of the vertices reported by edge
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            let residual = edge.get_residual(vvec.as_slice());
            assert_no_nan!(residual);

            let offset_edge = edge_map.get(_key).unwrap();

            let mut v = ret.view_mut((*offset_edge, 0), residual.shape());
            assert!(v.norm() < 1e-2);
            v += residual;
        }
        ret
    }
    fn prune_graph_less_than(&mut self, max_vertex: usize) {
        // TODO put prune in a function
        let num_vertices = 400;
        self.vertices.retain(|&key, _value| key < max_vertex);
        self.edges.retain(|&_key, value| {
            let ii = value.get_vertices();
            ii[0] < num_vertices && ii[1] < max_vertex
        });

        self.edges.retain(|&key, _value| key < max_vertex);
    }
}

impl SolverBase {
    pub fn compute_size(&self) -> usize {
        let mut n: usize = 0;
        for (_key, vertex) in self.vertices.iter() {
            if vertex.is_optimizable() {
                n += vertex.get_optim_size();
            }
        }
        n
    }
    pub fn print_info(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
    }

    pub fn print_info_extra(&self) {
        let n = self.compute_size();
        println!("------------");
        println!("Optimizable size is: {}", n);
        println!("Edges size is: {}", self.edges.len());
        println!("Vertices size is: {}", self.vertices.len());
        // println!("State vector is: {:.2}", self.get_x().transpose());
        println!("Residual is: {}", self.get_residual().norm());
        println!("------------");
        // for (_key, vertex) in self.vertices.iter() {
        //     println!("-------vxid: {_key}");
        //     vertex.print();
        // }
        for (_key, edge) in self.edges.iter() {
            let ii = (edge).get_vertices();

            // Actual vertices
            let vvec = self.query_vertices(&ii);
            println!(
                "-------edge: {_key} from: {} to {} {}",
                edge.get_vertices()[0],
                edge.get_vertices()[1],
                edge.get_residual(&vvec).norm()
            );
        }
    }
}
