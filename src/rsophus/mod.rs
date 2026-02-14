mod utils;
pub mod edges {
    // pub mod action;
    pub mod binary_lie_between;
    pub mod cam_edge;
    pub mod edge;
    pub mod linearized_binary_edge;
    pub mod pt_lie;
    pub mod unary_lie;
}
pub mod vertices {
    pub mod vertex;
}

pub mod lie_types {
    pub mod lie;
    pub mod ops;
    pub mod ops_na;
    pub mod se2;
    pub mod se3;
    pub mod so3;
}

pub mod na {
    pub mod types;
}
pub mod solvers {
    pub mod bt;
    pub mod graph_elimination;
    pub mod robot_sim;
    pub mod solver;
    pub mod solver_traits;
    pub mod sparse_utils;
    pub mod sparse_workspace;
    pub mod test;
    pub mod tt;
}

pub mod io;

#[cfg(feature = "pymodule")]
pub mod py;

// pub mod viz {
//     #[cfg(feature = "viz1")]
//     pub mod sample;
// }

mod tests {
    // pub mod toytest;
}
