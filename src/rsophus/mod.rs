mod utils;
mod edges {
    pub mod binary_lie_between;
    pub mod rsophus_edge;
}
mod vertices {
    pub mod rsophus_vertex;
}

pub mod lie_types {
    pub mod ops;
    pub mod rsophus_lie;
    pub mod se2;
    pub mod se3;
    pub mod so3;
}

mod solvers {
    // pub mod dense_traits;
    // pub mod new_tests;
    // pub mod simplical_cho;
    pub mod solver_base;
    pub mod sparse_traits;
    pub mod test;
}

mod io {
    pub mod rsophus_io;
}

pub mod py {
    #[cfg(feature = "pymodule")]
    pub mod rsophus_py;
}

mod tests {
    // pub mod toytest;
}
