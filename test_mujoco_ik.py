import argparse
from pathlib import Path
import mujoco
import numpy as np

from forward_kinematics import JOINT_NAMES, forward_kinematics
from inverse_kinematics import pose_error
from test_ik import (
    POSITION_TOLERANCE, ORIENTATION_TOLERANCE,
    make_test_cases, solve_with_restarts, valid_angles,
)


def get_joint_info(model):
    limits, indices = [], []

    for name in JOINT_NAMES:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

        if joint_id < 0:
            raise ValueError(f"Joint not found: {name}")

        if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Expected hinge joint: {name}")

        pair = model.jnt_range[joint_id].copy()

        if (not model.jnt_limited[joint_id] or not np.isfinite(pair).all()
                or pair[0] >= pair[1]):
            raise ValueError(f"Invalid joint limits: {name}")

        limits.append(pair)
        indices.append(model.jnt_qposadr[joint_id])

    limits = np.array(limits)

    return limits[:, 0], limits[:, 1], indices


def get_tool_pose(model, data, q, indices, reference):
    mujoco.mj_resetData(model, data)

    for index, angle in zip(indices, q):
        data.qpos[index] = angle

    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")

    if gripper_id >= 0:
        data.qpos[model.jnt_qposadr[gripper_id]] = 0.

    mujoco.mj_forward(model, data)
    tool_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    if tool_id < 0:
        raise ValueError("Model is missing gripperframe")

    origin_world, base_rotation = reference
    T = np.eye(4)
    T[:3, 3] = base_rotation.T @ (data.site_xpos[tool_id] - origin_world)

    T[:3, :3] = base_rotation.T @ data.site_xmat[tool_id].reshape(3, 3)

    return T


def main():
    parser = argparse.ArgumentParser(description = "Validate full-pose IK in MuJoCo")
    parser.add_argument("--model", type = Path, default = (
        Path.home() / "Koulu" / "Lerobot setti" / "model_files" / "scene.xml.xml"
    ), help = "MuJoCo scene XML (override if named scene.xml)")
    # Preserve the previous positional validation threshold; report errors separately.
    parser.add_argument("--position-tolerance", type = float, default = 0.05, help = "metres")
    parser.add_argument("--orientation-tolerance", type = float, default = np.deg2rad(5), help = "radians")
    args = parser.parse_args()

    if any(not np.isfinite(x) or x <= 0 for x in (
        args.position_tolerance, args.orientation_tolerance
    )):
        parser.error("Validation tolerances must be positive and finite")

    model = mujoco.MjModel.from_xml_path(str(args.model))
    data = mujoco.MjData(model)
    q_min, q_max, indices = get_joint_info(model)
    # Establish a FIXED reference at the Phase 1 zero configuration.
    mujoco.mj_resetData(model, data)
    data.qpos[indices] = 0.
    mujoco.mj_forward(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "baseframe")
    pan_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_pan")

    if base_id < 0 or pan_id < 0:
        raise ValueError("Model is missing baseframe or shoulder_pan")

    reference = (data.xanchor[pan_id].copy(), data.site_xmat[base_id].reshape(3, 3).copy())

    # Report zero-pose disagreement; do not fit an offset that could hide model errors.
    zero_error = pose_error(forward_kinematics(np.zeros(5)),
                            get_tool_pose(model, data, np.zeros(5), indices, reference))

    print(f"Zero-pose FK/MuJoCo mismatch: {np.linalg.norm(zero_error[:3])*1000:.6f} mm, "
          f"{np.degrees(np.linalg.norm(zero_error[3:])):.6f} deg")
    print(f"Validation thresholds: {args.position_tolerance*1000:g} mm, "
          f"{np.degrees(args.orientation_tolerance):g} deg")

    cases = make_test_cases(q_min, q_max)
    passed_count = 0

    for name, target, expected in cases:
        q, success, attempt = solve_with_restarts(target, q_min, q_max)

        if not valid_angles(q, q_min, q_max):
            print(f"{name}: FAIL (invalid joint angles)")
            continue

        fk_error = pose_error(target, forward_kinematics(q))
        sim_error = pose_error(target, get_tool_pose(model, data, q, indices, reference))
        fk_reached = (np.linalg.norm(fk_error[:3]) < POSITION_TOLERANCE
                      and np.linalg.norm(fk_error[3:]) < ORIENTATION_TOLERANCE)

        sim_reached = (np.linalg.norm(sim_error[:3]) <= args.position_tolerance
                       and np.linalg.norm(sim_error[3:]) <= args.orientation_tolerance)
        passed = (np.isfinite(fk_error).all() and np.isfinite(sim_error).all()
                  and bool(success) == expected and bool(fk_reached) == expected
                  and bool(sim_reached) == expected)
        passed_count += int(passed)

        print(f"\n{name}: {'PASS' if passed else 'FAIL'}; attempts: {attempt}")
        print(f"IK success: {success}; expected: {expected}")

        for label, error in (("FK", fk_error), ("MuJoCo", sim_error)):
            print(f"{label}: {np.linalg.norm(error[:3])*1000:.6f} mm, "
                  f"{np.degrees(np.linalg.norm(error[3:])):.6f} deg")

    print(f"\nPassed: {passed_count}/{len(cases)}")

    if passed_count != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
