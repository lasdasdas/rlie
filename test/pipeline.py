import numpy as np
import rlie


def main() -> None:
    xi_np = np.array([1.0, 2.0, 1.5])
    xi_rlie = rlie.PySE2T(xi_np)

    j_l = xi_rlie.left_jacobian().to_array()
    j_r = xi_rlie.right_jacobian().to_array()
    j_l_inv = xi_rlie.left_jacobian_inv().to_array()
    j_r_inv = xi_rlie.right_jacobian_inv().to_array()

    assert j_l.shape == (3, 3)
    assert j_r.shape == (3, 3)
    assert np.all(np.isfinite(j_l))
    assert np.all(np.isfinite(j_r))

    ident = np.eye(3)
    assert np.allclose(j_l @ j_l_inv, ident, atol=1e-9)
    assert np.allclose(j_r @ j_r_inv, ident, atol=1e-9)

    # SE2 hat/vee round trip and exp/log consistency.
    tangent = rlie.PySE2T(np.array([0.1, -0.2, 0.3]))
    algebra = tangent.hat()
    tangent_back = algebra.vee()
    assert np.allclose(tangent_back.to_array().ravel(), np.array([0.1, -0.2, 0.3]), atol=1e-12)

    manifold = tangent.eexp()
    log_back = manifold.llog()
    assert np.allclose(log_back.to_array().ravel(), np.array([0.1, -0.2, 0.3]), atol=1e-10)

    print("pipeline.py: ok")


if __name__ == "__main__":
    main()
