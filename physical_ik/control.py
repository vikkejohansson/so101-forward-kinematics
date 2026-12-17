"""Conversion, small-step planning, and bounded physical movement."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'kinematics'))
from so101_fk import fk, JOINTS
from inverse_kinematics import solve_ik, joint_limits


def vector(value, count, label):
    value = np.asarray(value, dtype=float)
    if value.shape != (count,) or not np.isfinite(value).all():
        raise ValueError(f'{label}: expected {count} finite numbers')
    return value


def mapping(config):
    sign = vector(config['model_sign'], 5, 'model_sign')
    offset = vector(config['model_offset_deg'], 5, 'model_offset_deg')
    if not np.all(np.isin(sign, [-1, 1])):
        raise ValueError('Each model_sign must be +1 or -1')
    return sign, offset


def to_model(degrees, config):
    sign, offset = mapping(config)
    return np.deg2rad(sign*vector(degrees, 5, 'robot degrees')+offset)


def to_robot(q, config):
    sign, offset = mapping(config)
    return (np.rad2deg(vector(q, 5, 'model radians'))-offset)/sign


def validate_config(config):
    mapping(config)
    caps = dict(max_cartesian_step_m=.01, max_joint_move_deg=5., speed_deg_s=2.,
                command_lead_deg=.5, tracking_abort_deg=3.)
    for key, cap in caps.items():
        value = config[key]
        if not np.isfinite(value) or not 0 < value <= cap:
            raise ValueError(f'{key} must be positive and no greater than {cap}')
    if not np.isfinite(config['joint_margin_deg']) or config['joint_margin_deg'] < 2:
        raise ValueError('joint_margin_deg must be at least 2')


def check_limits(q, config):
    limits = joint_limits()
    margin = np.deg2rad(config['joint_margin_deg'])
    if np.any(q < limits[:,0]+margin) or np.any(q > limits[:,1]-margin):
        raise ValueError('Pose outside model joint limits with configured margin; check mapping')


def plan(start_deg, delta_mm, config, *, offline=False):
    validate_config(config)
    start_deg = vector(start_deg, 5, 'start')
    q0 = to_model(start_deg, config)
    check_limits(q0, config)
    delta = vector(delta_mm, 3, 'delta_mm')/1000
    if not offline and np.linalg.norm(delta) > config['max_cartesian_step_m']+1e-12:
        raise ValueError('Cartesian trial exceeds 10 mm or configured lower limit')
    target = fk(q0)[:3,3]+delta
    # Search within the same margin that the path check requires. A tiny
    # extra reserve avoids crossing the boundary during degree conversions.
    solver_margin = np.deg2rad(config['joint_margin_deg']) + 1e-12
    result = solve_ik(target, q0=q0, restarts=0, tolerance=.0005,
                      joint_margin_rad=solver_margin)
    if not result.success:
        raise ValueError(f'IK did not converge: {result.reason}')
    target_deg = to_robot(result.q, config)
    if not offline and np.max(np.abs(target_deg-start_deg)) > config['max_joint_move_deg']:
        raise ValueError('IK requires too much joint travel; choose a smaller delta')
    # Check the joint-interpolated path, including the configured limit margin.
    for alpha in np.linspace(0, 1, 101):
        check_limits(to_model(start_deg+alpha*(target_deg-start_deg), config), config)
    return dict(start_deg=start_deg.tolist(), target_deg=target_deg.tolist(),
                delta_mm=(delta*1000).tolist(), start_position_m=fk(q0)[:3,3].tolist(),
                target_position_m=target.tolist(), ik=result.as_dict(),
                mapping_verified=config['mapping_verified'] is True, offline_only=bool(offline))


def simulation_check(proposal, config):
    """Reject any modeled contacts along the sampled joint-space path."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT/'kinematics/model/scene.xml'))
    data = mujoco.MjData(model)
    start, end = np.array(proposal['start_deg']), np.array(proposal['target_deg'])
    max_contacts = 0
    for alpha in np.linspace(0, 1, 101):
        q = to_model(start+alpha*(end-start), config)
        data.qpos[:] = model.qpos0
        for name, angle in zip(JOINTS+['gripper'], q.tolist()+[0.]):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f'Missing joint {name}')
            data.qpos[model.jnt_qposadr[jid]] = angle
        mujoco.mj_forward(model, data)
        max_contacts = max(max_contacts, data.ncon)
        if data.ncon:
            raise ValueError('MuJoCo reports a contact on the sampled path; inspect before moving')
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'gripperframe')
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'baseframe')
    if min(sid, bid) < 0:
        raise ValueError('Missing expected frame site')
    p = data.site_xmat[bid].reshape(3,3).T @ (data.site_xpos[sid]-data.site_xpos[bid])
    error = float(np.linalg.norm(p-proposal['target_position_m']))
    if error > .0005:
        raise ValueError('MuJoCo target error exceeds 0.5 mm')
    return dict(samples=101, max_contacts=max_contacts, target_error_m=error,
                limitation='Only sampled modeled geometry; real obstacles are not represented')


def read_joints(robot):
    observation = robot.get_observation()
    return vector([observation[f'{name}.pos'] for name in JOINTS], 5, 'observation')


def move(robot, proposal, config):
    """Execute only a freshly confirmed small move; raises on tracking failures."""
    if proposal.get('offline_only'):
        raise ValueError('Offline simulation plans cannot be sent to hardware')
    if config['mapping_verified'] is not True:
        raise ValueError('Motor-to-model mapping has not been verified')
    validate_config(config)
    start, target = np.array(proposal['start_deg']), np.array(proposal['target_deg'])
    measured = read_joints(robot)
    if np.max(np.abs(measured-start)) > .5:
        raise ValueError('Robot moved since planning; make a new plan')
    if np.max(np.abs(target-start)) > config['max_joint_move_deg']:
        raise ValueError('Joint travel exceeds trial limit')
    duration = max(5., 1.5*np.max(np.abs(target-start))/config['speed_deg_s'])
    interval = .05
    previous_command = measured.copy()
    last_pose = measured.copy()
    progress_time = began = time.monotonic()
    deadline = began+duration+3.
    while True:
        tick = time.monotonic()
        measured = read_joints(robot)
        check_limits(to_model(measured, config), config)
        if np.max(np.abs(measured-previous_command)) > config['tracking_abort_deg']:
            raise RuntimeError('Tracking error exceeds limit')
        if np.max(np.abs(measured-start)) > config['max_joint_move_deg']+.5:
            raise RuntimeError('Measured travel exceeds trial limit')
        if np.max(np.abs(measured-last_pose)) > .1:
            last_pose, progress_time = measured.copy(), tick
        alpha = min(1., (tick-began)/duration)
        desired = start+(3*alpha**2-2*alpha**3)*(target-start)
        remaining = np.max(np.abs(target-measured))
        if alpha >= 1 and remaining <= .5:
            return measured
        if tick > deadline or (remaining > .5 and tick-progress_time > 2.5):
            raise RuntimeError('Movement timed out or stopped making progress')
        command = measured+np.clip(desired-measured, -config['command_lead_deg'], config['command_lead_deg'])
        # Bound commanded slew as well as lead over measured position.
        command = previous_command+np.clip(command-previous_command,
                                           -config['speed_deg_s']*interval,
                                           config['speed_deg_s']*interval)
        sent = robot.send_action({f'{name}.pos': float(value) for name,value in zip(JOINTS,command)})
        previous_command = vector([sent[f'{name}.pos'] for name in JOINTS], 5, 'sent action')
        time.sleep(max(0., interval-(time.monotonic()-tick)))
