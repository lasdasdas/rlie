mod sophus_solver;
mod utils;
mod edges {
    pub mod pointxyz_pointxyz;
    pub mod pointxyz_prior;
    pub mod se3_pointxyz;
    pub mod se3_prior;
    pub mod se3_se3;
    pub mod sophus_edge;
}
mod vertices {
    pub mod sophus_vertex;
}

mod lie_types {
    pub mod se3;
    pub mod se2;
    pub mod se2example;
    pub mod se3example;
    pub mod so3;
}
