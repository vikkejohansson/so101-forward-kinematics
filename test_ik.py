import numpy as np
import json
from forward_kinematics import forward_kinematics
from inverse_kinematics import inverse_kinematics


JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

def load_joint_limits(calibration_path):
    with open(calibration_path, "r", encoding="utf-8") as f:
        calibration_data = json.load(f)

    lower_limits = []
    upper_limits = []

    for joint_name in JOINT_NAMES:
        joint_data = calibration_data.get(joint_name)
        if joint_data is None:
            raise ValueError(f"Joint '{joint_name}' not found in calibration data.")

        lower_limits.append(joint_data["lower_limit"])
        upper_limits.append(joint_data["upper_limit"])

    return np.asarray(lower_limits, dtype=float), np.array(upper_limits, dtype=float)

tolerance = 1e-4
q_start = (q_min + q_max) / 2

fractions = [0.2, 0.35, 0.5, 0.65, 0.8]

reachable_targets = [forward_kinematics(q_min + f * (q_max - q_min))[:3, 3] for f in fractions]

test_cases = [(f"reachable {i}", target, True) for i, target in enumerate(reachable_targets, start=1)]

test_cases.append(("unreachable", np.array([10.0, 10.0, 10.0]), False))

for name, p_target, expected_success in test_cases:
    q_result, success = inverse_kinematics(p_target = p_target, 
                                           q_start = q_start, 
                                           q_min = q_min, 
                                           q_max = q_max, 
                                           tolerance = tolerance, 
                                           max_iterations = 100, 
                                           damping = 0.01, 
                                           alpha = 0.1)

    p_result = forward_kinematics(q_result)[:3, 3]
    distance = np.linalg.norm(p_target - p_result)

    limits_check = np.all(q_result >= q_min) and np.all(q_result <= q_max)

    finite_check = np.all(np.isfinite(q_result)) and np.isfinite(distance)

    print(f"Test case: {name}")
    print(f"Target position: {p_target}")
    print(f"Distance error: {distance}")
    print(f"Success: {success}, Expected: {expected_success}")
    print(f"Joint limits check: {limits_check}")
    print(f"Finite check: {finite_check}")

    reached = distance < tolerance

    passed = (finite_check and limits_check and bool(success) == expected_success and bool(reached) == expected_success)

    print(f"Test passed: {passed}\n" if passed else f"Test failed: {passed}\n")