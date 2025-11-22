import numpy as np
import pymlg as mlg

from pymlg.numpy import SO2, SO3, SE2, SE3, SE23

np.set_printoptions(precision=12)

def reorder_jacobian(jac_mat):
    reordered_mat_tmp = jac_mat[:, [1, 2, 0]]
    reordered_mat = reordered_mat_tmp[ [1, 2, 0], :]
    return reordered_mat



# R^n to group directly (using "Capital" notation)
t = np.array([-1.1, -1.0, -3.0])

print("//exp")
print("let exp_test = np_to_na::<3, 3>( \" \n  {} \"\n);".format(SE2.Exp(t)))

# print("let test_x = np_to_na::<3, 3>( \" \n  {} \"\n);".format(SE2.Exp(t)))
print("//ljac")
print("let test_lj = np_to_na::<3, 3>( \" \n  {} \"\n);".format(reorder_jacobian(SE2.left_jacobian(t))))
print("//rjac")
print("let test_rj = np_to_na::<3, 3>( \" \n  {} \"\n);".format(reorder_jacobian(SE2.right_jacobian(t))))

print("//lji")
print("let test_lji = np_to_na::<3, 3>( \" \n  {} \"\n);".format(reorder_jacobian(SE2.left_jacobian_inv(t))))

print("//rji")
print("let test_rji = np_to_na::<3, 3>( \" \n  {} \"\n);".format(reorder_jacobian(SE2.right_jacobian_inv(t))))


print("//adj")
print("let test_adj = np_to_na::<3, 3>( \" \n  {} \"\n);".format(reorder_jacobian(SE2.adjoint(SE2.Exp(t)))))
# print(SE2.Exp(t))
#
# print("---------J_L----------")
# print(SE2.left_jacobian(t))
#
# print("---------J_R----------")
# print(SE2.right_jacobian(t))
#
# print("---------J_L_I----------")
# print(SE2.left_jacobian_inv(t))
#
# print(SE2.right_jacobian_inv(t))
