import numpy as np
import xml.etree.ElementTree as ET
from forward_kinematics import forward_kinematics
from inverse_kinematics import inverse_kinematics


JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

def load_joint_limits(model_path):
    root = ET.parse(model_path).getroot()
    if root.find("compiler").get("angle") != "radian":
        raise ValueError("Expected joint limits in radians")
    lower_limits = []
    upper_limits = []
    for joint_name in JOINT_NAMES:
        joint = root.find(f".//worldbody//joint[@name='{joint_name}']")
        if joint is None:
            raise ValueError(f"Joint not found: {joint_name}")
        limits = np.fromstring(joint.attrib["range"], sep=" ")
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError(f"Invalid joint limits: {joint_name}")
        lower_limits.append(limits[0])
        upper_limits.append(limits[1])
    return np.array(lower_limits), np.array(upper_limits)

model_path = r"C:\Users\Vikke\Koulu\Lerobot setti\model_files\so101_new_calib.xml"
q_min, q_max = load_joint_limits(model_path)

tolerance = 1e-4
q_start = (q_min + q_max) / 2

fractions = [0.2, 0.35, 0.5, 0.65, 0.8]

reachable_targets = [forward_kinematics(q_min + f * (q_max - q_min))[:3, 3] for f in fractions]

test_cases = [(f"reachable {i}", target, True) for i, target in enumerate(reachable_targets, start=1)]

test_cases.append(("unreachable", np.array([10.0, 10.0, 10.0]), False))

rng = np.random.default_rng(101)
starting_guesses = [q_start]
for _ in range(20):
    starting_guesses.append(rng.uniform(q_min, q_max))

all_passed = True
for name, p_target, expected_success in test_cases:
    for guess in starting_guesses:
        q_result, success = inverse_kinematics(p_target = p_target, 
                                               q_start = guess, 
                                               q_min = q_min, 
                                               q_max = q_max, 
                                               tolerance = tolerance, 
                                               max_iterations = 200, 
                                               damping = 0.01, 
                                               alpha = 0.2)
        if success:
            break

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

    all_passed = all_passed and passed
    print(f"Test passed: {passed}\n" if passed else f"Test failed: {passed}\n")
if not all_passed:
    raise SystemExit(1)
