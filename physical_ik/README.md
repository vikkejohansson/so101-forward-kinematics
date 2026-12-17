# SO-101 triangle controller

Snapshot of the physical triangle controller and its direct dependencies.
The repository root contains a separate pose-IK assignment implementation;
this folder uses its own position-only DLS IK in `kinematics/`.

Install NumPy and MuJoCo, then run from this directory:

```powershell
python -m pip install -r requirements.txt
Copy-Item robot_config.example.json robot_config.json
python trace_triangle.py --check-only
python trace_triangle.py
```

The viewer performs kinematic playback and model contact checks. It does not
validate motor tracking or collision-free physical execution.

Physical operation additionally requires the existing LeRobot environment,
saved SO101Follower motor calibration, correct serial port, and joint mapping
verified for the particular arm. Fill in the ignored `robot_config.json`
using your own port, robot ID, signs and offsets. The example is unverified
and deliberately blocks hardware execution. Robot-specific settings are not
published; keep your existing local configuration when updating this code.

Home only, with shoulder P24 (I0/D32), at the default speed scale 1:

```powershell
python trace_triangle_real.py --execute --home-only --shoulder-p 24
```

Home, approach, then trace a 100 mm triangle:

```powershell
python trace_triangle_real.py --execute --shoulder-p 24 --side-mm 100
```

Read the printed path and confirmation prompt. Connection/gain setup may
enable torque; support the arm when torque is released and keep the path clear.
The triangle controller retains bounded tracking compensation, 1.5 degree
command lead, joint-limit margins and persistent-tracking-failure stops.
Speed scale accepts values up to 5; absolute joint command speed is capped
at 5 degrees/s. No physical success is claimed by this snapshot.

Offline regression checks (no robot connection):

```powershell
python test_real_triangle.py
python test_triangle_zero.py
python test_triangle_speed.py
python test_speed_scale_five.py
```

The included `kinematics/model` XML and mesh files are copied unchanged from
the working local model. The robot XML retains its Onshape source reference
and generation comments. Logs and machine calibration files are not included.
