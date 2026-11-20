import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from forward_kinematics import JOINT_NAMES, forward_kinematics
from inverse_kinematics import inverse_kinematics, pose_error

POSITION_TOLERANCE = 1e-4  # metres
ORIENTATION_TOLERANCE = 1e-3  # radians


def load_joint_limits(model_path):
    """Read explicit radian ranges from the calibrated robot XML."""

    root = ET.parse(model_path).getroot()
    compiler = root.find("compiler")

    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("Expected explicit compiler angle='radian'")

    limits = []

    for name in JOINT_NAMES:
        joint = root.find(f".//worldbody//joint[@name='{name}']")

        if joint is None:
            raise ValueError(f"Joint not found: {name}")

        pair = np.fromstring(joint.attrib["range"], sep = " ")

        if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] >= pair[1]:
            raise ValueError(f"Invalid joint limits: {name}")

        limits.append(pair)

    limits = np.array(limits)

    return limits[:, 0], limits[:, 1]


def make_test_cases(q_min, q_max):
    cases = []

    for i, fraction in enumerate([0.2, 0.35, 0.5, 0.65, 0.8], start = 1):
        q_known = q_min + fraction * (q_max - q_min)
        cases.append((f"reachable {i}", forward_kinematics(q_known), True))

    unreachable = np.eye(4)
    unreachable[:3, 3] = [10., 10., 10.]
    cases.append(("unreachable", unreachable, False))

    return cases


def solve_with_restarts(T_target, q_min, q_max):
    rng = np.random.default_rng(101)
    guesses = [(q_min + q_max) / 2]
    guesses.extend(rng.uniform(q_min, q_max) for _ in range(20))

    for attempt, guess in enumerate(guesses, start = 1):
        q, success = inverse_kinematics(
            T_target, guess, q_min, q_max,
            tolerance = POSITION_TOLERANCE,
            orientation_tolerance = ORIENTATION_TOLERANCE,
            max_iterations = 300, damping = 0.01, alpha = 0.5,
        )

        if success:
            break

    return q, success, attempt


def valid_angles(q, q_min, q_max):
    return (q.shape == (5,) and np.isfinite(q).all()
            and np.all(q >= q_min) and np.all(q <= q_max))


def main():
    parser = argparse.ArgumentParser(description = "Test full-pose IK against the PoE model")
    parser.add_argument("--model", type = Path, default = (
        Path.home() / "Koulu" / "Lerobot setti" / "model_files" / "so101_new_calib.xml"
    ), help = "Calibrated XML with explicit joint ranges in radians")
    args = parser.parse_args()
    q_min, q_max = load_joint_limits(args.model)
    cases = make_test_cases(q_min, q_max)

    passed_count = 0

    for name, target, expected in cases:
        q, success, attempt = solve_with_restarts(target, q_min, q_max)

        if not valid_angles(q, q_min, q_max):
            print(f"{name}: FAIL (invalid joint angles)")
            continue

        error = pose_error(target, forward_kinematics(q))
        position_error = np.linalg.norm(error[:3])
        angle_error = np.linalg.norm(error[3:])

        reached = (position_error < POSITION_TOLERANCE
                   and angle_error < ORIENTATION_TOLERANCE)
        passed = (np.isfinite(error).all()
                  and bool(success) == expected and bool(reached) == expected)
        passed_count += int(passed)

        print(f"\n{name}: {'PASS' if passed else 'FAIL'}")
        print(f"Attempts: {attempt}; IK success: {success}; expected: {expected}")
        print(f"Position error: {position_error * 1000:.6f} mm")
        print(f"Orientation error: {np.degrees(angle_error):.6f} deg")

    print(f"\nPassed: {passed_count}/{len(cases)}")

    if passed_count != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
