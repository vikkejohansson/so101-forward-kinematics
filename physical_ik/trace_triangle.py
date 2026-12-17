"""Offline SO-101 100 mm triangle animation. Never imports LeRobot.

Run python trace_triangle.py, or --check-only to validate without a window.
The demo traces in the vertical base-frame YZ plane with free orientation.
"""
import argparse
import json
from pathlib import Path
from queue import SimpleQueue
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'kinematics'))
from so101_fk import fk, JOINTS
from inverse_kinematics import solve_ik, joint_limits


def triangle_points(side_mm=100., spacing_mm=2.):
    if not np.isfinite(side_mm) or side_mm <= 0 or not np.isfinite(spacing_mm) or spacing_mm <= 0:
        raise ValueError('Side length and point spacing must be positive')
    side = side_mm/1000
    # A centered, accessible position independent of unverified hardware mapping.
    vertices = np.array([[.30,-side/2,.20], [.30,side/2,.20],
                         [.30,0.,.20+np.sqrt(3)*side/2]])
    count = max(2, int(np.ceil(side_mm/spacing_mm)))
    points = [vertices[0]]
    for edge in range(3):
        for alpha in np.linspace(0,1,count+1)[1:]:
            points.append((1-alpha)*vertices[edge]+alpha*vertices[(edge+1)%3])
    return vertices, np.array(points)


def build_path(side_mm=100.):
    vertices, points = triangle_points(side_mm)
    q = np.zeros(5)
    configurations, errors = [], []
    limits = joint_limits()
    for i, point in enumerate(points):
        result = solve_ik(point,q0=q,restarts=0,tolerance=5e-5,max_iterations=250)
        if not result.success:
            raise ValueError(f'IK failed at triangle sample {i}: error {result.error_m:.6g} m')
        if np.any(result.q < limits[:,0]) or np.any(result.q > limits[:,1]):
            raise ValueError('Joint limit violation')
        if i and np.max(np.abs(result.q-q)) > .10:
            raise ValueError(f'Discontinuous joint solution at sample {i}')
        q = result.q
        configurations.append(q.copy())
        errors.append(result.error_m)
    return vertices, points, np.array(configurations), np.array(errors)


def sample_path(configurations, fraction):
    """Interpolate adjacent densely spaced solutions for continuous playback."""
    index = np.clip(fraction,0.,1.)*(len(configurations)-1)
    lo = min(int(index),len(configurations)-2)
    return configurations[lo]+(index-lo)*(configurations[lo+1]-configurations[lo])


def setup_mujoco():
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(ROOT/'kinematics/model/scene.xml'))
    data = mujoco.MjData(model)
    addresses = []
    for name in JOINTS+['gripper']:
        jid = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        if jid < 0:
            raise ValueError(f'Missing joint {name}')
        addresses.append(model.jnt_qposadr[jid])
    base = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'baseframe')
    tool = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'gripperframe')
    if min(base,tool) < 0:
        raise ValueError('Missing base or tool site')
    def set_pose(q):
        data.qpos[:] = model.qpos0
        data.qpos[addresses[:5]] = q
        data.qpos[addresses[5]] = 0.
        mujoco.mj_forward(model,data)
        B = data.site_xmat[base].reshape(3,3)
        return B.T@(data.site_xpos[tool]-data.site_xpos[base])
    return mujoco, model, data, base, tool, set_pose


def validate_simulation(points, configurations, set_pose, data):
    maximum_error = maximum_agreement = 0.
    # Include interval midpoints to check the interpolated playback path as well.
    for i in range(2*len(points)-1):
        fraction = i/(2*(len(points)-1))
        q = sample_path(configurations,fraction)
        reference = sample_path(points,fraction)
        measured = set_pose(q)
        error = float(np.linalg.norm(measured-reference))
        maximum_error = max(maximum_error,error)
        maximum_agreement = max(maximum_agreement,float(np.linalg.norm(measured-fk(q)[:3,3])))
        if data.ncon:
            raise ValueError(f'Modeled contact at playback sample {i}; path rejected')
    if maximum_error > .0002 or maximum_agreement > 1e-9:
        raise ValueError('MuJoCo path error or FK agreement exceeds tolerance')
    return dict(max_target_error_m=maximum_error,max_fk_mujoco_difference_m=maximum_agreement,
                checked_poses=2*len(points)-1,modeled_contacts=0)


def show(vertices,points,configurations,seconds,simulation,*,label='Triangle'):
    mujoco, model, data, base, tool, set_pose = simulation
    import mujoco.viewer
    set_pose(configurations[0])
    origin=data.site_xpos[base].copy()
    rotation=data.site_xmat[base].reshape(3,3).copy()
    world_vertices=vertices@rotation.T+origin
    commands=SimpleQueue()
    def callback(key):
        if key == 32:
            commands.put('toggle')
        elif key in (82,114):
            commands.put('reset')
    elapsed, playing = -1., True  # Hold the starting pose for one second, then play.
    previous=time.monotonic()
    trail=[data.site_xpos[tool].copy()]
    print('OFFLINE ONLY. Auto-start after 1 second. SPACE pause/play; R reset and replay.')
    print(f'Blue: {label} outline. Green: simulated tool trail. Orange: requested point.')
    with mujoco.viewer.launch_passive(model,data,key_callback=callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:]=[.20,0.,.25]
            viewer.cam.distance=.75
            viewer.cam.azimuth=20
            viewer.cam.elevation=-15
        while viewer.is_running():
            now=time.monotonic()
            dt,previous=min(now-previous,.1),now
            while not commands.empty():
                command=commands.get()
                if command=='reset' or (command=='toggle' and elapsed>=seconds):
                    elapsed,playing=-1.,True
                    trail=[]
                else:
                    playing=not playing
            if playing:
                elapsed=min(seconds,elapsed+dt)
                if elapsed>=seconds:
                    playing=False
                    print(f'{label} finished. SPACE or R to replay.')
            fraction=max(0.,elapsed)/seconds
            with viewer.lock():
                set_pose(sample_path(configurations,fraction))
                actual=data.site_xpos[tool].copy()
                if not trail or np.linalg.norm(actual-trail[-1])>.0008:
                    trail.append(actual)
                # At 300 mm total length, roughly 375 segments fit user_scn.
                viewer.user_scn.ngeom=0
                def sphere(position,radius,color):
                    if viewer.user_scn.ngeom>=viewer.user_scn.maxgeom:
                        return
                    geom=viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,
                                       np.array([radius]*3),position,np.eye(3).ravel(),np.array(color,dtype=np.float32))
                    viewer.user_scn.ngeom+=1
                def line(a,b,width,color):
                    if np.linalg.norm(b-a)<1e-9 or viewer.user_scn.ngeom>=viewer.user_scn.maxgeom:
                        return
                    geom=viewer.user_scn.geoms[viewer.user_scn.ngeom]
                    mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,
                                       np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color,dtype=np.float32))
                    mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,width,a,b)
                    viewer.user_scn.ngeom+=1
                for i in range(len(world_vertices)):
                    line(world_vertices[i],world_vertices[(i+1)%len(world_vertices)],.0007,[.15,.45,1.,.75])
                    if len(world_vertices)<=3:
                        sphere(world_vertices[i],.003,[.15,.45,1.,1.])
                for a,b in zip(trail[:-1],trail[1:]):
                    line(a,b,.0012,[.1,1.,.25,1.])
                desired=origin+rotation@sample_path(points,fraction)
                sphere(desired,.002,[1.,.55,.1,1.])
            viewer.sync()
            time.sleep(1/60)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Validate path in MuJoCo without a window')
    parser.add_argument('--seconds',type=float,default=18.,help='Time for all three edges; default 18 seconds')
    args=parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds<=0:
        parser.error('--seconds must be positive')
    print('Planning equilateral triangle with 100 mm sides in the base YZ plane...')
    vertices,points,configurations,errors=build_path()
    simulation=setup_mujoco()
    stats=validate_simulation(points,configurations,simulation[-1],simulation[2])
    folder=ROOT/'logs';folder.mkdir(exist_ok=True)
    report=dict(side_mm=100,vertices_m=vertices.tolist(),waypoints=len(points),
                max_waypoint_ik_error_m=float(max(errors)),mujoco=simulation[0].__version__,
                simulation=stats,hardware_connected=False,
                limitation='Position-only sampled kinematics; no dynamic or physical motion validation')
    (folder/'triangle_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f"PASS: {len(points)} IK waypoints, {stats['checked_poses']} MuJoCo poses; max path error {stats['max_target_error_m']*1000:.4f} mm")
    if not args.check_only:
        show(vertices,points,configurations,args.seconds,simulation)


if __name__=='__main__':
    main()
