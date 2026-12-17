"""Analytic SO-101 position Jacobian, expressed in the baseframe.

Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
Angles are radians. Position Jacobian units are metres/radian.
Requires NumPy, so101_fk.py, and the model/ directory alongside this file.
"""
import argparse
from pathlib import Path
import numpy as np
from so101_fk import ROOT, JOINTS, parameters, exp_revolute, fk

MODEL = ROOT / 'model' / 'so101_new_calib.xml'


def jacobian(q, xml=MODEL):
    """Return the 3x5 Jacobian of gripperframe position in baseframe.

    Each column is a_i cross (p - o_i), using current base-frame axes.
    The jaw-opening joint does not affect this tool frame.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError('Expected five finite joint angles in radians')

    # S contains the home screw axes; M is the home tool transform.
    S, M, rows, _ = parameters(xml)
    prefix = np.eye(4)
    axes = np.zeros((3, 5))
    origins = np.zeros((3, 5))

    for i in range(5):
        # Only joints BEFORE i move the axis of joint i.
        axes[:, i] = prefix[:3, :3] @ S[:3, i]
        origins[:, i] = (prefix[:3, :3] @ np.asarray(rows[i]['axis_point_m'])
                         + prefix[:3, 3])
        prefix = prefix @ exp_revolute(S[:, i], q[i])

    # All five joint motions move the tool.
    p = (prefix @ M)[:3, 3]
    J = np.zeros((3, 5))
    for i in range(5):
        J[:, i] = np.cross(axes[:, i], p - origins[:, i])
    return J


def numerical_jacobian(q, xml=MODEL, step=1e-6):
    """Central finite differences for checking the analytic Jacobian."""
    q = np.asarray(q, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError('Expected five finite joint angles in radians')
    if not np.isfinite(step) or step <= 0:
        raise ValueError('step must be positive and finite')
    J = np.zeros((3, 5))
    for i in range(5):
        dq = np.zeros(5)
        dq[i] = step
        J[:, i] = (fk(q + dq, xml)[:3, 3] - fk(q - dq, xml)[:3, 3]) / (2*step)
    return J


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', nargs=5, type=float, default=[0.]*5,
                        metavar=('PAN', 'LIFT', 'ELBOW', 'FLEX', 'ROLL'))
    parser.add_argument('--degrees', action='store_true', help='Interpret input angles as degrees')
    parser.add_argument('--xml', type=Path, default=MODEL)
    parser.add_argument('--check', action='store_true', help='Compare with central finite differences')
    args = parser.parse_args()
    q = np.deg2rad(args.q) if args.degrees else np.asarray(args.q)
    J = jacobian(q, args.xml)
    np.set_printoptions(precision=10, suppress=True)
    print('Joint order:', ', '.join(JOINTS))
    print('Position Jacobian (m/rad):\n', J)
    print('Singular values:', np.linalg.svd(J, compute_uv=False))
    if args.check:
        numerical = numerical_jacobian(q, args.xml)
        error = np.max(np.abs(J - numerical))
        print(f'Maximum analytic/finite-difference difference: {error:.3e} m/rad')
        np.testing.assert_allclose(J, numerical, atol=1e-8, rtol=0)
        print('PASS: agreement within 1e-8 m/rad')
