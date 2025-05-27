use nalgebra as na;
use crate::sophus_na::lie_types::se2::SE2;
use std::f64::consts::PI as pi;

pub fn single_step() -> bool {
    // Start position 
    let X_start = SE2 {
        data: [1.0, 1.0, 0.0].into(),
    };

    // End position
    let X_end = SE2 {
        data: [2.0, 2.0, 0.5*pi].into(),
    };

    // Initial control guess
    let control_initial_guess = SE2 {
        data: na::Vector3::new(0.2, 0.1, -0.1),
    };
    let mut optimize = control_initial_guess.get_x();

    // Gleichung 26
    // SE2 und Punkte sind vertices
    // Edges bring information
    // Jacobian: 182
    // 166 to implement for jacobian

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