import enum
import pyrophus as rph
import numpy as np
import gtsam
from typing import List

t1 = np.array([0.1, 0.4, 0.0, 3.0, 2.0, 3.0])
t2 = np.array([0.0, 0.6, 0.1, 3.0, 1.0, 1.0])
meas = np.array([0.0, 0.05, 0.0, 0.0, 0.0, 1.0])
m1 = gtsam.Pose3.Expmap(t1)
m2 = gtsam.Pose3.Expmap(t2)
m_meas = gtsam.Pose3.Expmap(meas)

factor = gtsam.BetweenFactorPose3(0, 1, m_meas, gtsam.noiseModel.Unit.Create(6))
values = gtsam.Values()
values.insert(0, m1)
values.insert(1, m2)


H1 = np.zeros((6, 6))
H2 = np.zeros((6, 6))

pose1 = values.atPose3(0)
pose2 = values.atPose3(1)

err = gtsam.BetweenFactorPose3.evaluateError(factor, pose1, pose2, H1, H2)
H1 = np.zeros((6, 6))
H2 = np.zeros((6, 6))
