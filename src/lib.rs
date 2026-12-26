pub mod nalgebra_lie;

pub mod utils;

pub mod prelude;

pub mod edges {
    pub mod binary_lie_between;
    pub mod cam_edge;
    pub mod cam_relative_edge;
    pub mod cam_relative_scale_free_edge;
    pub mod edge;
    pub mod jacobian_tuple;
    pub mod marginal_edge;
    pub mod pt_lie;
    pub mod ridiculous_between;
    pub mod unary_lie;
    pub mod vertex_tuple;
}

pub mod kernels;

pub mod vertices {
    pub mod vertex;
}

pub mod lie_types {
    pub mod composition;
    pub mod force_into;
    pub mod lie;
    pub mod lie_na;
    pub mod matrix;
    pub mod ops;
    pub mod scalar;
    pub mod se2;
    pub mod se3;
    pub mod so3;
    pub mod vertex_data;
}

pub mod na {
    pub mod types;
}

#[cfg(test)]
mod lie_types_test;

pub mod solvers {
    pub mod bayes_solver;
    pub mod bayes_tree;
    pub mod graph;
    pub mod noise;
    pub mod robot_sim;
    pub mod robot_sim_inc;
    pub mod solver_traits;
    pub mod sparse_solver;
    pub mod sparse_workspace;
    pub mod test;
}

pub mod io;

#[cfg(feature = "pymodule")]
pub mod py;
