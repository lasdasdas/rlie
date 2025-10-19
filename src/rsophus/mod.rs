mod utils;
mod edges {
    // pub mod se2_se2;
    pub mod binary_lie_between;
    pub mod sophus_edge;
    // pub mod pointxyz_pointxyz;
    // pub mod pointxyz_prior;
    // pub mod se3_pointxyz;
    // pub mod se3_prior;
    // pub mod se3_se3_expmap;
}
mod vertices {
    pub mod sophus_vertex;
}

pub mod lie_types {
    pub mod core;
    pub mod se2;
    pub mod se3;
    pub mod so3;
    // pub mod quat;
    // pub mod se2example;
    // pub mod se3_new;
    // pub mod se3example;
}

mod solvers {
    pub mod dense_traits;
    pub mod new_tests;
    pub mod solver_base;
    pub mod sparse_traits;
    // // pub mod solver_examples;
    pub mod test;
}

mod io {
    pub mod sophus_io;
}

pub mod py {
    #[cfg(feature = "pymodule")]
    pub mod py;
}

mod tests {
    // pub mod toytest;
}
