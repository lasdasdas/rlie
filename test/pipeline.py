import rsophus
import numpy as np

xi_np = np.array([1.0, 2.0, 1.5])
xi_rsophus = rsophus.PySE2T(xi_np)
J_l = xi_rsophus.left_jacobian()
J_r = xi_rsophus.right_jacobian()
J_l_inv = xi_rsophus.left_jacobian_inv()
J_r_inv = xi_rsophus.right_jacobian_inv()
