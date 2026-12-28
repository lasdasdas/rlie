pub mod nalgebra_lie;

pub mod utils;

pub mod prelude;

pub mod edges {
    pub mod binary_lie_between;
    pub mod cam_edge;
    pub mod cam_relative_edge;
    pub mod cam_relative_scale_free_edge;
    pub mod edge;
    #[cfg(test)]
    mod jacobian_oracle_test;
    pub mod jacobian_tuple;
    pub mod pt_lie;
    #[path = "../../examples/ridiculous_edge/ridiculous_between.rs"]
    pub(crate) mod ridiculous_between;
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
    pub(crate) mod bayes;
    pub mod bayes_solver;
    #[cfg(test)]
    mod dense_parity_test;
    pub mod graph;
    pub(crate) mod lm_policy;
    pub mod noise;
    #[path = "../../examples/robot_sim/robot_sim.rs"]
    pub(crate) mod robot_sim;
    #[path = "../../examples/robot_sim/robot_sim_inc.rs"]
    pub(crate) mod robot_sim_inc;
    pub mod solver_traits;
    pub(crate) mod sparse;
    pub mod sparse_solver;
    #[cfg(test)]
    mod test;
}

pub mod io;

#[cfg(feature = "pymodule")]
pub mod py;
