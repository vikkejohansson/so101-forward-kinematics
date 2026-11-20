from pathlib import Path

import mujoco
import numpy as np

from forward_kinematics import forward_kinematics
from inverse_kinematics import inverse_kinematics


MODEL_PATH = (
    Path.home()
    / "Koulu"
    / "Lerobot setti"
    / "model_files"
    / "scene.xml.xml"
)

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]


def get_joint_info(model):
    q_min = []
    q_max = []
    position_indices = []

    for joint_name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
        )

        if joint_id < 0:
            raise ValueError(f"Joint not found: {joint_name}")

        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Expected a hinge joint: {joint_name}")

        if not model.jnt_limited[joint_id]:
            raise ValueError(f"Joint has no limits: {joint_name}")

        q_min.append(model.jnt_range[joint_id, 0])
        q_max.append(model.jnt_range[joint_id, 1])
        position_indices.append(model.jnt_qposadr[joint_id])

    return np.array(q_min), np.array(q_max), position_indices


def get_tool_position(model, data, q, position_indices):
    
    mujoco.mj_resetData(model, data)

    for position_index, angle in zip(position_indices, q):
        data.qpos[position_index] = angle

    gripper_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "gripper"
    )

    if gripper_id >= 0:
        gripper_index = model.jnt_qposadr[gripper_id]
        data.qpos[gripper_index] = 0.0

    mujoco.mj_forward(model, data)

    base_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "baseframe"
    )
    tool_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe"
    )

    pan_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan"
    )

    if base_id < 0 or tool_id < 0 or pan_id < 0:
        raise ValueError("Model is missing baseframe, gripperframe or shoulder_pan")

    # Phase 1 space-frame origin: centre of the first joint.
    # Keep the fixed baseframe axis directions, not the rotating shoulder frame.
    origin_world = data.xanchor[pan_id].copy()
    tool_position = data.site_xpos[tool_id].copy()
    base_rotation = data.site_xmat[base_id].reshape(3, 3).copy()

    return base_rotation.T @ (tool_position - origin_world)


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    q_min, q_max, position_indices = get_joint_info(model)

    ik_tolerance = 1e-4          
    validation_tolerance = 0.05
    q_start = (q_min + q_max) / 2

    # Same five target positions as test_ik.py.
    fractions = [0.2, 0.35, 0.5, 0.65, 0.8]
    test_cases = []

    for number, fraction in enumerate(fractions, start=1):
        goal_angles = q_min + fraction * (q_max - q_min)
        target = forward_kinematics(goal_angles)[:3, 3]
        test_cases.append((f"reachable {number}", target, True))

    test_cases.append(
        ("unreachable", np.array([10.0, 10.0, 10.0]), False)
    )

    # Same starting guesses as test_ik.py
    rng = np.random.default_rng(101)
    starting_guesses = [q_start]

    for _ in range(20):
        starting_guesses.append(rng.uniform(q_min, q_max))

    passed_count = 0

    for name, p_target, expected_success in test_cases:
        # Try another starting guess if IK does not converge.
        for attempt, guess in enumerate(starting_guesses, start=1):
            q_result, success = inverse_kinematics(
                p_target=p_target,
                q_start=guess,
                q_min=q_min,
                q_max=q_max,
                tolerance=ik_tolerance,
                max_iterations=200,
                damping=0.01,
                alpha=0.2,
            )

            if success:
                break

        limits_ok = (
            np.all(q_result >= q_min)
            and np.all(q_result <= q_max)
        )


        if not np.all(np.isfinite(q_result)) or not limits_ok:
            print(f"\nTest case: {name}")
            print("FAIL: invalid joint angles")
            continue

        p_fk = forward_kinematics(q_result)[:3, 3]
        p_mujoco = get_tool_position(
            model, data, q_result, position_indices
        )

        fk_error = np.linalg.norm(p_target - p_fk)
        mujoco_error = np.linalg.norm(p_target - p_mujoco)

        finite_ok = (
            np.all(np.isfinite(p_fk))
            and np.all(np.isfinite(p_mujoco))
            and np.isfinite(fk_error)
            and np.isfinite(mujoco_error)
        )

        fk_reached = fk_error < ik_tolerance
        mujoco_reached = mujoco_error <= validation_tolerance

        passed = (
            finite_ok
            and limits_ok
            and bool(success) == expected_success
            and bool(fk_reached) == expected_success
            and bool(mujoco_reached) == expected_success
        )

        print(f"\nTest case: {name}")
        print("Target position (m):", p_target)
        print("MuJoCo position (m):", p_mujoco)
        print("IK attempts:", attempt)
        print("IK success:", success)
        print("Expected success:", expected_success)
        print(f"FK target error: {fk_error * 1000:.6f} mm")
        print(f"MuJoCo target error: {mujoco_error * 1000:.6f} mm")
        print("Joint limits check:", limits_ok)
        print("Finite check:", finite_ok)

        if passed:
            passed_count += 1
            print("PASS")
        else:
            print("FAIL")

    print(f"\nPassed: {passed_count}/{len(test_cases)}")

    if passed_count != len(test_cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()