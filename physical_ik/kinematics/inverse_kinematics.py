"""Position-only SO-101 inverse kinematics with damped least squares.

Targets: gripperframe XYZ in baseframe, in metres. Angles: model radians.
Orientation is free. This solver checks joint limits, not collisions or paths.
"""
import argparse
from dataclasses import dataclass
import json
import numpy as np
from jacobian import jacobian, MODEL
from so101_fk import fk, parameters, JOINTS


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    position: np.ndarray
    error_m: float
    iterations: int
    attempts: int
    reason: str
    min_singular_value: float

    def as_dict(self):
        return dict(success=self.success, joint_order=JOINTS, q_rad=self.q.tolist(),
                    position_m=self.position.tolist(), error_m=self.error_m,
                    iterations=self.iterations, attempts=self.attempts,
                    reason=self.reason, min_singular_value=self.min_singular_value)


def joint_limits(xml=MODEL):
    """Five model joint limits, as an array of [lower, upper] radians."""
    _, _, rows, _ = parameters(xml)
    limits = np.array([np.fromstring(row['range'], sep=' ') for row in rows])
    if limits.shape != (5, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError('Expected valid finite joint limits in XML')
    return limits


def solve_ik(target, q0=None, *, xml=MODEL, tolerance=1e-3,
             max_iterations=200, damping=0.01, max_step=0.15,
             singular_threshold=0.03, restarts=4, seed=101, joint_margin_rad=0.):
    """Solve XYZ using DLS, bounded updates, backtracking and seeded restarts.

    tolerance is metres; max_step bounds the norm of each joint update (rad).
    damping and singular_threshold use the position Jacobian's m/rad scale.
    max_iterations applies per attempt; restarts are additional attempts.
    Failure means no solution was found, not proof of unreachability.
    q0 outside the XML limits is projected into the valid interval.
    joint_margin_rad shrinks both ends of each XML joint interval.
    """
    target = np.asarray(target, dtype=float)
    q0 = np.zeros(5) if q0 is None else np.asarray(q0, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError('target must contain three finite XYZ coordinates in metres')
    if q0.shape != (5,) or not np.isfinite(q0).all():
        raise ValueError('q0 must contain five finite joint angles in radians')
    for name, value in [('tolerance', tolerance), ('damping', damping),
                        ('max_step', max_step), ('singular_threshold', singular_threshold)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError('max_iterations must be a positive integer')
    if not isinstance(restarts, int) or restarts < 0:
        raise ValueError('restarts must be a nonnegative integer')
    limits = joint_limits(xml)
    lower, upper = limits.T
    if not np.isfinite(joint_margin_rad) or joint_margin_rad < 0:
        raise ValueError('joint_margin_rad must be finite and nonnegative')
    lower = lower + joint_margin_rad
    upper = upper - joint_margin_rad
    if np.any(lower >= upper):
        raise ValueError('joint_margin_rad leaves no valid joint interval')
    rng = np.random.default_rng(seed)
    starts = [np.clip(q0, lower, upper)]
    starts.extend(rng.uniform(lower, upper, size=(restarts, 5)))
    total_steps = 0
    best = None
    minimum_sigma = float('inf')

    for attempt, start in enumerate(starts, 1):
        q = start.copy()
        stalled = 0
        reason = 'iteration_limit'
        for iteration in range(max_iterations + 1):
            p = fk(q, xml)[:3, 3]
            error = target - p
            error_norm = float(np.linalg.norm(error))
            J = jacobian(q, xml)
            sigma = float(np.linalg.svd(J, compute_uv=False)[-1])
            minimum_sigma = min(minimum_sigma, sigma)
            if best is None or error_norm < best[0]:
                best = (error_norm, q.copy(), p.copy())
            if error_norm <= tolerance:
                return IKResult(True, q, p, error_norm, total_steps, attempt,
                                'converged', minimum_sigma)
            if iteration == max_iterations:
                break

            # Increase damping smoothly when the smallest singular value is low.
            lam = damping * (1 + 4*max(0., 1 - sigma/singular_threshold))
            step = J.T @ np.linalg.solve(J @ J.T + lam**2*np.eye(3), error)
            step *= min(1., max_step / max(float(np.linalg.norm(step)), 1e-30))
            accepted = False
            # Project each candidate into limits and accept only reduced error.
            for scale in [1., .5, .25, .125, .0625, .03125, .015625, .0078125]:
                candidate = np.clip(q + scale*step, lower, upper)
                new_error = float(np.linalg.norm(target - fk(candidate, xml)[:3, 3]))
                if new_error < error_norm:
                    q = candidate
                    stalled = stalled + 1 if error_norm - new_error < 1e-9 else 0
                    accepted = True
                    break
            total_steps += 1
            if not accepted or stalled >= 8:
                reason = 'stalled_or_joint_limit'
                break

    error_norm, q, p = best
    return IKResult(False, q, p, error_norm, total_steps, len(starts),
                    'no_convergence:' + reason, minimum_sigma)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', nargs=3, type=float, required=True, metavar=('X','Y','Z'))
    parser.add_argument('--q0', nargs=5, type=float, default=[0.]*5)
    parser.add_argument('--tolerance', type=float, default=1e-3)
    parser.add_argument('--max-iterations', type=int, default=200)
    parser.add_argument('--damping', type=float, default=.01)
    parser.add_argument('--restarts', type=int, default=4)
    args = parser.parse_args()
    result = solve_ik(args.target, args.q0, tolerance=args.tolerance,
                      max_iterations=args.max_iterations, damping=args.damping,
                      restarts=args.restarts)
    print(json.dumps(result.as_dict(), indent=2))
    raise SystemExit(0 if result.success else 1)
