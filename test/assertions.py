import rsophus
import numpy as np
import gtsam


def assert_matrix_close(A, B, msg="", atol=1e-9):
    if not np.allclose(A, B, atol=atol):
        print(f"{msg}\nMatrix A:\n{A}\nMatrix B:\n{B}")
        assert 0


def adjoint_SE2(xi_vec):
    theta = xi_vec[2]
    t = xi_vec[:2]
    Ad = np.eye(3)
    c, s = np.cos(theta), np.sin(theta)
    Ad[0, 0] = c
    Ad[0, 1] = -s
    Ad[1, 0] = s
    Ad[1, 1] = c
    Ad[0:2, 2] = [-t[1], t[0]]
    return Ad


def test(xi_vec):
    xi_rsophus = rsophus.PySE2T(xi_vec)
    J_l = xi_rsophus.left_jacobian()
    J_r = xi_rsophus.right_jacobian()
    J_l_inv = xi_rsophus.left_jacobian_inv()
    J_r_inv = xi_rsophus.right_jacobian_inv()

    M = xi_rsophus.Exp().adjoint()

    print(f"Left Jacobian (J_l):\n{J_l.matrix}")
    print(f"\nRight Jacobian (J_r):\n{J_r.matrix}")
    print(f"\nLeft Jacobian Inverse (J_l_inv):\n{J_l_inv.matrix}")
    print(f"\nRight Jacobian Inverse (J_r_inv):\n{J_r_inv.matrix}")

    J_l_gt = gtsam.Pose2.ExpmapDerivative(xi_vec)
    Ad = adjoint_SE2(xi_vec)
    J_r_gt = J_l_gt @ np.linalg.inv(Ad)
    J_l_inv_gt = np.linalg.inv(J_l_gt)
    J_r_inv_gt = np.linalg.inv(J_r_gt)

    assert_matrix_close(J_l.matrix, J_l_gt, "Left Jacobian mismatch")
    assert_matrix_close(J_r.matrix, J_r_gt, "Right Jacobian mismatch")
    assert_matrix_close(J_l_inv.matrix, J_l_inv_gt, "Left Jacobian inverse mismatch")
    assert_matrix_close(J_r_inv.matrix, J_r_inv_gt, "Right Jacobian inverse mismatch")


test(np.array([1.0, 2.0, 1.5]))
