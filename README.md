# SO101 pose inverse kinematics

The solver controls end-effector position **and orientation** using a numerical
6x5 geometric Jacobian and damped least squares. Five joints cannot realize every
arbitrary six-dimensional pose. Test targets are therefore generated from FK at
five joint configurations within the calibrated limits, plus one distant target.

## Running on the robot-model computer

Dependencies: Python, NumPy, SciPy and (for simulation validation) MuJoCo.

```powershell
python test_ik.py --model "C:\path\to\so101_new_calib.xml"
python test_mujoco_ik.py --model "C:\path\to\scene.xml"
```

The first script reads explicit joint ranges from a robot XML with
`<compiler angle="radian">`. The MuJoCo script reads joint ranges from the compiled
scene, including files referenced by that scene. Neither script sends robot commands.

## API change

`inverse_kinematics(T_target, q_start, q_min, q_max, ...)` now expects a **4x4**
target transformation, replacing `p_target`. For a known reachable pose:

```python
T_target = forward_kinematics(q_known)  # keep the entire matrix
q_result, success = inverse_kinematics(T_target, q_start, q_min, q_max)
```

The Jacobian rows are ordered `[linear; angular]`, both in the fixed Phase 1
reference frame. Angular columns use the rotation vector of `R_plus @ R_minus.T`.
Pose error uses `[p_target - p_current; rotvec(R_target @ R_current.T)]`.

The solver defaults are 0.1 mm position tolerance, 0.001 rad orientation tolerance,
300 iterations, damping 0.01, step fraction 0.5 and maximum pre-scaled per-joint
update 0.2 rad. Angular error and angular Jacobian rows are both scaled by
`orientation_weight=0.1` m/rad. Joint limits are applied after each trial step;
backtracking rejects increasing weighted error. Stagnation is not success.

## MuJoCo frame and validation

The fixed origin is the shoulder_pan joint centre, with axes taken from baseframe
at the zero configuration. The gripperframe pose is transformed to that frame.
Its tool origin **and axes must match** those used for the PoE home pose M.
The script reports zero-pose mismatch without automatically fitting a tool offset.
If a constant orientation discrepancy appears, inspect those frame definitions.

MuJoCo validation keeps the previous position threshold of **50 mm** and adds an
initial **5 degree** orientation threshold. These are separate from the stricter
IK convergence criteria and must be justified against the assignment/model accuracy;
they are not claims of physical robot precision. Override them in metres/radians:

```powershell
python test_mujoco_ik.py --model "C:\path\to\scene.xml" --position-tolerance 0.005 --orientation-tolerance 0.0174533
```

Both scripts try the joint-range midpoint and up to 20 reproducible random starts
(seed 101), report position/orientation errors, and exit with code 1 on any failed
case. Unreachable targets must return `success=False` and remain outside at least
one pose tolerance. Failure from one start does not prove unreachability.
