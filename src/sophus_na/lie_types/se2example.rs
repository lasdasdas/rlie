use nalgebra as na;
use crate::sophus_na::lie_types::se2::SE2;
use std::f64::consts::PI as pi;
use crate::sophus_na::vertices::sophus_vertex::PointXYVertex;
// use crate::sophus::sophus_base::LieTypes;

pub fn single_step() -> bool {
    // The robot moves through control signals
    // which are unknown at this point

    // Start position: set to origin
    let X_1 = SE2 {
        data: [0.0, 0.0, 0.0*pi].into(),
    };
    
    // TODO: This has to be an array of control signals
    // Movement control: v_x, v_y, omega; where v_y = 0
    let u_1 = SE2::Ttype::new(2.0, 0.0, 0.1*pi);
        // na::SMatrix::<f64, 3, 1>::new(2.0, 0.0, 0.1*pi);
        // na::Vector3::new(2.0, 0.0, 0.1*pi);
    let u_2 = na::Vector3::new(3.0, 3.0, 0.5*pi);

    // Beacon positions: vertices
    let B_1 = PointXYVertex::new(na::Vector2::new(2.0, 4.0), false);
    let B_2 = PointXYVertex::new(na::Vector2::new(3.0, -1.0), false);
    let B_3 = PointXYVertex::new(na::Vector2::new(3.0, 3.0), false);

    // TODO: Add to for-loop
    // Updated robot position after applying first control signal
    // Right-Plus (eq. 25)
    let X_2 = X_1 * SE2::Exp(u_1);

    // Estimate local beacon position from new position
    // Rigid motion action (eq. 165)
    // Y_1 = 

    // Initial control guess
    let control_initial_guess = SE2 {
        data: na::Vector3::new(0.2, 0.1, -0.1),
    };
    // let mut optimize = control_initial_guess.get_x();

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