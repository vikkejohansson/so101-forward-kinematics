import numpy as np
from scipy.spatial.transform import Rotation
from forward_kinematics import forward_kinematics
from jacobian import jacobian


def pose_error(T_target, T_current):
    """Position error (m), then rotation-vector error (rad), in the fixed FK frame."""
    return np.concatenate((
        T_target[:3, 3] - T_current[:3, 3],
        Rotation.from_matrix(T_target[:3, :3] @ T_current[:3, :3].T).as_rotvec(),
    ))


def inverse_kinematics(
    T_target, q_start, q_min, q_max, tolerance=1e-4,
    max_iterations=300, damping=0.01, alpha=0.5,
    orientation_tolerance=1e-3, orientation_weight=0.1,
    max_step=0.2, step_tolerance=1e-10,
):
    """Bounded DLS pose IK; returns (angles, success).

    T_target replaces the old position-only p_target argument.
    orientation_weight (m/rad) scales BOTH angular error and Jacobian rows.
    Success requires separate unweighted position and orientation tolerances.
    Five joints cannot satisfy every arbitrary six-dimensional target pose.
    """
    T_target = np.asarray(T_target, dtype=float)
    q = np.array(q_start, dtype=float, copy=True)
    q_min, q_max = np.asarray(q_min, dtype=float), np.asarray(q_max, dtype=float)
    if T_target.shape != (4, 4) or not np.isfinite(T_target).all():
        raise ValueError("Expected a finite 4x4 target transformation")
    R = T_target[:3, :3]
    if (not np.allclose(T_target[3], [0, 0, 0, 1])
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1, atol=1e-6)):
        raise ValueError("Target must contain a proper rotation and homogeneous row")
    if any(a.shape != (5,) or not np.isfinite(a).all() for a in (q, q_min, q_max)):
        raise ValueError("Expected five finite joint angles and limits")
    if np.any(q_min > q_max):
        raise ValueError("Invalid joint limits")
    positive = (tolerance, orientation_tolerance, damping,
                orientation_weight, max_step, step_tolerance)
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        raise ValueError("Tolerances, damping, weight and step limits must be positive")
    if not np.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("Alpha must be in (0, 1]")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("Max iterations must be a positive integer")

    weights = np.array([1., 1., 1., orientation_weight, orientation_weight, orientation_weight])
    q = np.clip(q, q_min, q_max)

    def reached(error):
        return (np.linalg.norm(error[:3]) < tolerance
                and np.linalg.norm(error[3:]) < orientation_tolerance)

    for _ in range(max_iterations):
        error = pose_error(T_target, forward_kinematics(q))
        if reached(error):
            return q, True
        J = weights[:, None] * jacobian(q)
        weighted_error = weights * error
        A = J @ J.T + damping**2 * np.eye(6)
        dq = J.T @ np.linalg.solve(A, weighted_error)
        largest = np.max(np.abs(dq))
        if largest > max_step:
            dq *= max_step / largest

        # Backtrack if a step increases error after applying joint limits.
        scale = alpha
        accepted = False
        for _ in range(12):
            candidate = np.clip(q + scale * dq, q_min, q_max)
            candidate_error = pose_error(T_target, forward_kinematics(candidate))
            if np.linalg.norm(weights * candidate_error) < np.linalg.norm(weighted_error):
                movement = np.max(np.abs(candidate - q))
                q = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        if movement < step_tolerance:
            break  # Stagnation is not success: verify both errors below.

    return q, bool(reached(pose_error(T_target, forward_kinematics(q))))
