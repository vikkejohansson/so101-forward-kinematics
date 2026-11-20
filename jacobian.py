import numpy as np
from scipy.spatial.transform import Rotation
from forward_kinematics import forward_kinematics


def jacobian(q, epsilon = 1e-5):
    """6x5 geometric Jacobian: linear then angular velocity in the fixed FK frame."""

    q = np.asarray(q, dtype = float)

    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError("Expected five finite joint angles")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Epsilon must be positive and finite")

    J = np.zeros((6, 5))

    for i in range(5):
        q_plus, q_minus = q.copy(), q.copy()
        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        T_plus = forward_kinematics(q_plus)
        T_minus = forward_kinematics(q_minus)
        J[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * epsilon)

        dR = T_plus[:3, :3] @ T_minus[:3, :3].T
        J[3:, i] = Rotation.from_matrix(dR).as_rotvec() / (2 * epsilon)

    return J
