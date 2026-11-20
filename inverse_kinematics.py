import numpy as np
from forward_kinematics import forward_kinematics
from jacobian import jacobian

def inverse_kinematics(p_target, q_start, q_min, q_max, tolerance=1e-4, max_iterations=100, damping=0.01, alpha=0.2):
    p_target = np.asarray(p_target, dtype=float)
    q = np.array(q_start, dtype=float, copy=True)
    q_min = np.asarray(q_min, dtype=float)
    q_max = np.asarray(q_max, dtype=float)

    if p_target.shape != (3,):
        raise ValueError("Target must have x, y, z coordinates")

    if any(a.shape != (5,) for a in (q, q_min, q_max)):
        raise ValueError("Expected five joint angles and limits")

    if np.any(q_min > q_max):
        raise ValueError("Invalid joint limits: q_min cannot be larger than q_max")

    q = np.clip(q, q_min, q_max)


    for iteration in range(max_iterations):
        p_current = forward_kinematics(q)[:3, 3]
        error = p_target - p_current
        error_norm = np.linalg.norm(error)

        if error_norm < tolerance:
            return q, True

        J = jacobian(q)

        A = J @ J.T + damping**2 * np.eye(3)
        dq = J.T @ np.linalg.solve(A, error)
        q = q+alpha*dq
        q = np.clip(q, q_min, q_max)

    p_final = forward_kinematics(q)[:3, 3]
    final_error = np.linalg.norm(p_target - p_final)

    return q, bool(final_error < tolerance)
   