mod utils;
mod edges {
    // pub mod action;
    pub mod binary_lie_between;
    pub mod edge;
    pub mod pt_lie;
    pub mod unary_lie;
}
mod vertices {
    pub mod vertex;
}

pub mod lie_types {
    pub mod lie;
    pub mod ops;
    pub mod ops_na;
    pub mod playground;
    pub mod playground2;
    pub mod se2;
    pub mod se3;
    pub mod so3;
}

mod solvers {
    // pub mod robot_sim;
    pub mod solver;
    pub mod solver_traits;
    pub mod sparse_utils;
    pub mod sparse_workspace;
    pub mod test;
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
