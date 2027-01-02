#![doc = include_str!("../README.md")]

pub mod utils;

pub mod edges {
    pub mod dual_measurement;
    pub mod edge;
    pub mod jacobian_tuple;
    pub mod vertex_tuple;

    /// Concrete edge implementations.
    pub mod impls {
        pub mod binary_lie_between;
        pub mod cam_edge;
        pub mod cam_relative_edge;
        pub mod cam_relative_scale_free_edge;
        mod common;
        pub mod pt_lie;
        pub mod unary_lie;
    }

    pub use dual_measurement::DualMeasurement;
}

pub mod kernels;

pub mod vertices {
    pub mod vertex;
}

pub mod lie_types {
    pub mod composition;
    pub mod lie;
    pub mod lie_na;
    pub mod matrix;
    pub mod ops;
    pub mod scalar;
    pub mod vertex_data;

    /// Concrete Lie group implementations.
    pub mod groups {
        mod rigid;
        pub mod se2;
        pub mod se3;
        pub mod so3;
    }
}

pub mod na {
    pub mod types;
}

pub mod solvers {
    pub mod bayes_solver;
    #[cfg(test)]
    mod dense_parity_test;
    pub mod graph;
    pub(crate) mod lm_loop;
    pub(crate) mod lm_policy;
    pub mod noise;
    pub mod solver_traits;
    #[cfg(feature = "gpu")]
    pub mod sparse_gpu_solver;
    pub mod sparse_solver;
}

pub mod io;

#[cfg(feature = "pymodule")]
pub mod py;
