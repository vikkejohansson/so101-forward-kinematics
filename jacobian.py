import numpy as np
from forward_kinematics import forward_kinematics


def jacobian(q, epsilon=1e-5):
    q = np.asarray(q, dtype=float)
    J = np.zeros((3, 5))

    for i in range(5):
        q_plus = q.copy()
        q_minus = q.copy()

        q_plus[i] += epsilon
        q_minus[i] -= epsilon

        p_plus = forward_kinematics(q_plus)[:3, 3]
        p_minus = forward_kinematics(q_minus)[:3, 3]

        J[:, i] = (p_plus - p_minus) / (2 * epsilon)

    return J