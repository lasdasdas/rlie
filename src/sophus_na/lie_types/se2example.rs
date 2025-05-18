use nalgebra as na;
use crate::sophus_na::lie_types::se2::SE2;

pub fn single_step() -> bool {
    // Start position 
    let X_start = SE2 {
        data: [1.0, 1.0, 0.0].into(),
    };

    // End position
    let X_end = SE2 {
        data: [2.0, 2.0, 0.5].into(),
    };

    // Initial control guess
    let prt_initial_guess = SE2 {
        data: na::Vector3::new(0.2, 0.1, -0.1),
    };

    let has_found_controls = true;
    has_found_controls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn se2_move() {
        let has_found_controls = single_step();

        assert!(has_found_controls)
    }
}