import enum
import pyrophus as rph
import numpy as np
import gtsam
from typing import List


def flip_jacobian(J_wt: np.ndarray) -> np.ndarray:
    n = 3
    J_rr = J_wt[0:n, 0:n]
    J_rt = J_wt[0:n, n:6]
    J_tr = J_wt[n:6, 0:n]
    J_tt = J_wt[n:6, n:6]
    return np.block([[J_tt, J_tr], [J_rt, J_rr]])


def flip_tangent(t: np.ndarray) -> np.ndarray:
    n = 3

    t_w = t[0:n]
    t_t = t[n:6]

    return np.block([[t_t], [t_w]]).flatten()


def check_equal(name, a, b, tolerance):
    if not np.allclose(a, b, atol=tolerance):
        print(f"{name} mismatch")
        print(a)
        print(b)
        assert 0
    print(f"{name} passed")


def get_gtsam_jacs(
    t1: np.ndarray, t2: np.ndarray, meas: np.ndarray
) -> List[np.ndarray]:
    m1 = gtsam.Pose3.Expmap(t1)
    m2 = gtsam.Pose3.Expmap(t2)
    m_meas = gtsam.Pose3.Expmap(meas)

    factor = gtsam.BetweenFactorPose3(0, 1, m_meas, gtsam.noiseModel.Unit.Create(6))

    values = gtsam.Values()
    values.insert(0, m1)
    values.insert(1, m2)

    err = factor.error(values)

    jacobian_factor = factor.linearize(values)

    j1 = jacobian_factor.getA()[:, 6:]
    j2 = jacobian_factor.getA()[:, :6]
    return [flip_jacobian(j1), flip_jacobian(j2)]


def get_pyrophus_jacs(
    t1: np.ndarray, t2: np.ndarray, meas: np.ndarray
) -> List[np.ndarray]:
    m1 = rph.PySE3Vertex(rph.PySE3T(t1).Exp().matrix)
    m2 = rph.PySE3Vertex(rph.PySE3T(t2).Exp().matrix)

    meas = rph.PySE3T(meas).Exp().matrix

    edge = rph.PyEdgeSE3SE3(meas)

    ret = edge.get_jacobians([m1, m2])
    return ret


def get_gtsam_residual(
    t1: np.ndarray, t2: np.ndarray, meas: np.ndarray
) -> List[np.ndarray]:
    m1 = gtsam.Pose3.Expmap(t1)
    m2 = gtsam.Pose3.Expmap(t2)
    m_meas = gtsam.Pose3.Expmap(meas)

    factor = gtsam.BetweenFactorPose3(0, 1, m_meas, gtsam.noiseModel.Unit.Create(6))

    values = gtsam.Values()
    values.insert(0, m1)
    values.insert(1, m2)

    err = factor.error(values)
    jacobian_factor = factor.unwhitenedError(values)
    return flip_tangent(jacobian_factor)


def get_pyrophus_residual(
    t1: np.ndarray, t2: np.ndarray, meas: np.ndarray
) -> List[np.ndarray]:
    m1 = rph.PySE3Vertex(rph.PySE3T(t1).Exp().matrix)
    m2 = rph.PySE3Vertex(rph.PySE3T(t2).Exp().matrix)

    meas = rph.PySE3T(meas).Exp().matrix

    edge = rph.PyEdgeSE3SE3(meas)

    ret = edge.get_residual([m1, m2])
    return ret


t1 = np.array([0.1, 0.4, 0.0, 3.0, 2.0, 3.0])
t2 = np.array([0.0, 0.6, 0.1, 3.0, 1.0, 1.0])
meas = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
# m1 = gtsam.Pose3.Expmap(t1)
# m2 = gtsam.Pose3.Expmap(t2)
# m_meas = gtsam.Pose3.Expmap(meas)
#
# factor = gtsam.BetweenFactorPose3(0, 1, m_meas, gtsam.noiseModel.Unit.Create(6))

# print(get_gtsam_jacs(t1, t2, meas))
# print("----------")
print(get_pyrophus_residual(flip_tangent(t1), flip_tangent(t2), flip_tangent(meas)))
print("----------")
print(get_gtsam_residual(t1, t2, meas))
r_rpy = get_pyrophus_residual(flip_tangent(t1), flip_tangent(t2), flip_tangent(meas))
r_gtsam = get_gtsam_residual(t1, t2, meas)


check_equal("residual", r_rpy.flatten(), r_gtsam.flatten(), 1e-5)
# print(get_pyrophus_residual(flip_tangent(t1), flip_tangent(t2), flip_tangent(meas)))
# #
j_gt = get_gtsam_jacs(t1, t2, meas)
j_rph = [
    flip_jacobian(x)
    for x in get_pyrophus_jacs(flip_tangent(t1), flip_tangent(t2), flip_tangent(meas))
]

print(j_gt)
print(".........")
print(j_rph)
