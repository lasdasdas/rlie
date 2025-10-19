import numpy as np
import gtsam
import sophus

# Your poses
t1 = np.array([0.1, 0.4, 0.0, 3.0, 2.0, 3.0])
t2 = np.array([0.0, 0.6, 0.1, 3.0, 1.0, 1.0])
meas = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 1.0])

m1 = gtsam.Pose3.Expmap(t1)
m2 = gtsam.Pose3.Expmap(t2)
m_meas = gtsam.Pose3.Expmap(meas)

factor = gtsam.BetweenFactorPose3(0, 1, m_meas, gtsam.noiseModel.Unit.Create(6))

# Relative transform
rel = m1.between(m2, H1=True, H2=True)  # returns relative Pose3
H1_rel = H1 = np.zeros((6, 6))
H2_rel = H2 = np.zeros((6, 6))
rel = m1.between(m2, H1=H1, H2=H2)

# Error vector (unwhitened)
err = gtsam.Pose3.Logmap(rel.inverse().compose(m_meas))

# Chain rule: unwhitened Jacobians
Jlog = np.zeros((6, 6))
gtsam.Pose3.Logmap(rel.inverse().compose(m_meas), H=Jlog)  # computes Jacobian of Logmap
H1_total = Jlog @ H1
H2_total = Jlog @ H2

print("Unwhitened error:\n", err)
print("Unwhitened Jacobian wrt pose 0:\n", H1_total)
print("Unwhitened Jacobian wrt pose 1:\n", H2_total)
