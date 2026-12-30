import numpy as np
import rsophus


def main() -> None:
    xi_np = np.array([1.0, 2.0, 1.5])
    xi_rsophus = rsophus.PySE2T(xi_np)

    j_l = np.asarray(xi_rsophus.left_jacobian())
    j_r = np.asarray(xi_rsophus.right_jacobian())
    j_l_inv = np.asarray(xi_rsophus.left_jacobian_inv())
    j_r_inv = np.asarray(xi_rsophus.right_jacobian_inv())

    assert j_l.shape == (3, 3)
    assert j_r.shape == (3, 3)
    assert np.all(np.isfinite(j_l))
    assert np.all(np.isfinite(j_r))

    ident = np.eye(3)
    assert np.allclose(j_l @ j_l_inv, ident, atol=1e-9)
    assert np.allclose(j_r @ j_r_inv, ident, atol=1e-9)

    # SE2 hat/vee round trip and exp/log consistency.
    tangent = rsophus.PySE2T(np.array([0.1, -0.2, 0.3]))
    algebra = tangent.hat()
    tangent_back = algebra.vee()
    assert np.allclose(np.asarray(tangent_back), np.array([0.1, -0.2, 0.3]), atol=1e-12)

    manifold = tangent.eexp()
    log_back = manifold.llog()
    assert np.allclose(np.asarray(log_back), np.array([0.1, -0.2, 0.3]), atol=1e-10)

    print("pipeline.py: ok")


if __name__ == "__main__":
    main()
