"""Checked automatic approach to a fixed triangle; hardware requires --execute.

First homes to q_model=[0,0,0,0,0], then approaches a compact triangle origin
[300,-50,200] mm unless --start-mm selects another origin. A supported start pose must be within model
joint limits and admit a checked approach. Unsafe approaches are rejected
before any target command is sent. --home-only tests homing without tracing.
--skip-home approaches the triangle directly from the measured pose instead.
"""
import argparse
from datetime import datetime, timezone
import json
import time
import numpy as np
from control import (ROOT, JOINTS, fk, to_model, to_robot, vector,
                     validate_config, check_limits, read_joints)
from inverse_kinematics import solve_ik
from jacobian import jacobian
from trace_triangle import setup_mujoco, validate_simulation, show
from shoulder_gain_test import gains_for_p, read_gains, set_gains

# Hardware settling tolerances, distinct from the numerical IK tolerance.
# 1.5 mm was too tight in a recorded run that settled at 1.533 mm and 0.282 deg.
SETTLE_POSITION_M = .002
SETTLE_JOINT_DEG = .3
# The v5 log shows wrist_flex stalled at a saturated 1.0-degree command lead.
# This small increase is still slew-limited and below the 3-degree sent-command
# fault limit. Persistent inability to move still aborts; no retries or pushes.
TRIANGLE_LEAD_DEG = 1.5
BIAS_LIMIT_DEG = 1.0
BIAS_GAIN_PER_S = .8
# Observed normalized degree quantum in the saved STS3215 readings.
# This is readout resolution, not a claim about physical positioning accuracy.
ENCODER_STEP_DEG = 360./4095.


def settling_limits(measured,config):
    """Base tolerances plus a bounded half-count readout allowance.

    A position allowance is propagated through the local position Jacobian.
    Sum of column norms bounds the first-order effect of half a count on each
    joint. The added allowance is capped at 1 mm. Calibration/servo errors are
    not included or excused by this allowance.
    """
    half_count=ENCODER_STEP_DEG/2
    J=jacobian(to_model(measured,config))
    allowance=min(.001,float(np.sum(np.linalg.norm(J,axis=0)))*np.deg2rad(half_count))
    return SETTLE_JOINT_DEG+half_count,SETTLE_POSITION_M+allowance


def waypoint_reached(measured, target, position_error, *, limits=None):
    joint_limit,position_limit=(SETTLE_JOINT_DEG,SETTLE_POSITION_M) if limits is None else limits
    return (np.max(np.abs(target-measured)) <= joint_limit
            and position_error <= position_limit)


def build_current_triangle(start_deg, config, side_mm=100.):
    validate_config(config)
    if not np.isfinite(side_mm) or not 5 <= side_mm <= 100:
        raise ValueError('Side length must be between 5 and 100 mm')
    start_deg=vector(start_deg,5,'start degrees')
    q=to_model(start_deg,config)
    check_limits(q,config)
    A=fk(q)[:3,3]
    side=side_mm/1000
    vertices=np.array([A,A+[0,side,0],A+[0,side/2,np.sqrt(3)*side/2]])
    points=[A.copy()]
    count=int(np.ceil(side_mm/2))
    for i in range(3):
        points.extend((1-alpha)*vertices[i]+alpha*vertices[(i+1)%3]
                      for alpha in np.linspace(0,1,count+1)[1:])
    qs=[q.copy()]
    margin=np.deg2rad(config['joint_margin_deg'])+1e-12
    for i,point in enumerate(points[1:],1):
        result=solve_ik(point,q0=q,restarts=0,tolerance=5e-5,
                        max_iterations=250,joint_margin_rad=margin)
        if not result.success:
            raise ValueError(f'Cannot trace from this pose: IK failed at point {i}; no motion sent')
        check_limits(result.q,config)
        if np.max(np.abs(np.rad2deg(result.q-q)))>5:
            raise ValueError('IK branch jump exceeds 5 degrees between path samples')
        q=result.q
        qs.append(q.copy())
    points,qs=np.array(points),np.array(qs)
    degrees=np.array([to_robot(q,config) for q in qs])
    if np.max(np.abs(degrees-start_deg))>60:
        raise ValueError('Path requires over 60 degrees travel from start; choose another pose')
    return vertices,points,qs,degrees


def validate_speed_scale(value):
    if not np.isfinite(value) or not 0 < value <= 5:
        raise ValueError('speed_scale must be greater than zero and at most 5')
    return float(value)


def path_times(points,degrees,speed_deg_s,*,speed_scale=1.):
    speed_scale=validate_speed_scale(speed_scale)
    # 5 mm/s Cartesian maximum nominal speed; smoothstep peak factor 1.5.
    if not np.isfinite(speed_deg_s) or not 0<speed_deg_s<=5:
        raise ValueError('Base joint speed must be positive and at most 5 deg/s')
    # Keep the existing absolute 5 deg/s cap when scaling above 2x.
    joint_speed=min(5.,speed_deg_s*speed_scale)
    durations=1.5*np.maximum(np.linalg.norm(np.diff(points,axis=0),axis=1)/(.005*speed_scale),
                             np.max(np.abs(np.diff(degrees,axis=0)),axis=1)/joint_speed)
    return np.maximum(durations,.1/speed_scale)


def build_approach(start_deg,config,start_mm=(300.,-50.,200.)):
    """Move into a compact IK pose by checked joint interpolation, not a lift.

    Only the final Cartesian point is constrained during approach; it need not
    follow a vertical/straight tool path. FK samples permit full route checking.
    """
    validate_config(config)
    q=to_model(vector(start_deg,5,'start degrees'),config)
    check_limits(q,config)
    target=vector(start_mm,3,'triangle start mm')/1000
    margin=np.deg2rad(config['joint_margin_deg'])+1e-12
    result=solve_ik(target,q0=q,restarts=0,tolerance=5e-5,
                    max_iterations=250,joint_margin_rad=margin)
    if not result.success:
        raise ValueError('Compact approach target is not reachable; no motion sent')
    count=max(2,int(np.ceil(np.max(np.abs(np.rad2deg(result.q-q)))/.25)))
    qs=np.array([(1-alpha)*q+alpha*result.q for alpha in np.linspace(0,1,count+1)])
    for candidate in qs:
        check_limits(candidate,config)
    points=np.array([fk(candidate)[:3,3] for candidate in qs])
    return points,qs,np.array([to_robot(candidate,config) for candidate in qs])


def compensated_command(desired,measured,previous,bias,dt,speed):
    """Limited integral bias overcomes small persistent servo error without a jump."""
    dt=min(max(float(dt),0.),.05)
    error=desired-measured
    # Preserve bounded integral load compensation across small error reversals.
    # Bias may oppose instantaneous error while counteracting gravity; clearing
    # it abruptly can remove holding effort and cause an overshoot.
    # Freeze integration when already at the command-lead bound (anti-windup).
    integrate=np.abs(error+bias)<TRIANGLE_LEAD_DEG
    bias=np.clip(bias+np.where(integrate,BIAS_GAIN_PER_S*error*dt,0.),
                 -BIAS_LIMIT_DEG,BIAS_LIMIT_DEG)
    goal=measured+np.clip(desired+bias-measured,-TRIANGLE_LEAD_DEG,TRIANGLE_LEAD_DEG)
    command=previous+np.clip(goal-previous,-speed*dt,speed*dt)
    if np.max(np.abs(command-measured))>TRIANGLE_LEAD_DEG+1e-9:
        raise RuntimeError('Cannot maintain command lead and slew bounds; trace stopped')
    return command,bias


def build_zero_approach(start_deg,config):
    """Joint-space homing to q_model=0, sampled for full-path collision checks."""
    validate_config(config)
    q=to_model(vector(start_deg,5,'start degrees'),config)
    check_limits(q,config)
    count=max(2,int(np.ceil(np.max(np.abs(np.rad2deg(q)))/.25)))
    qs=np.array([(1-alpha)*q for alpha in np.linspace(0,1,count+1)])
    for candidate in qs:
        check_limits(candidate,config)
    points=np.array([fk(candidate)[:3,3] for candidate in qs])
    degrees=np.array([to_robot(candidate,config) for candidate in qs])
    return points,qs,degrees


def build_initial_approach(start,config,*,skip_home=False,start_mm=None):
    """Select a checked route without forcing a detour through model zero."""
    if skip_home:
        if start_mm is None:
            raise ValueError('Direct approach requires a triangle start')
        return (*build_approach(start,config,start_mm),0)
    points,qs,degrees=build_zero_approach(start,config)
    home_count=len(points)
    if start_mm is not None:
        extra_p,extra_q,extra_d=build_approach(degrees[-1],config,start_mm)
        points=np.vstack([points,extra_p[1:]])
        qs=np.vstack([qs,extra_q[1:]])
        degrees=np.vstack([degrees,extra_d[1:]])
    return points,qs,degrees,home_count


def tracking_fault(position_error,joint_error,*,homing=False,cartesian_limit_m=.006):
    """Homing is a joint-space task; triangle following is Cartesian."""
    return joint_error>2. or (not homing and position_error>cartesian_limit_m)


def reference_speed_scale(position_error,joint_error,*,homing=False,cartesian_limit_m=.006):
    """Slow reference progression smoothly inside the existing fault envelope.

    Pausing at the 4 mm soft threshold caused a recorded deadlock despite being
    below the 6 mm hard bound. The factor now reaches zero only at the hard
    bound. This changes reference speed, not motor speed/lead or fault limits.
    """
    position_scale=1. if homing else float(np.clip((cartesian_limit_m-position_error)/(cartesian_limit_m/3),0.,1.))
    joint_scale=float(np.clip((2.-joint_error)/1.,0.,1.))
    return min(position_scale,joint_scale)


def adaptive_motion_scale(requested,active,position_error,joint_error,*,homing=False):
    """Latch back to the original speed early if >1x tracking deteriorates.

    Never speeds up again in the same run. Lead/torque allowances and the hard
    error limits are not changed. This does not bypass a present fault.
    """
    if active>1. and (joint_error>=.75 or (not homing and position_error>=.0025)):
        return 1.
    return min(requested,active)


def vertex_stops(points,approach_count=0,home_count=0):
    """Detect real path turns, not every dense IK sample."""
    points=np.asarray(points)
    stops={len(points)-1}
    if 1<approach_count<len(points):
        stops.add(approach_count-1)
    if 1<home_count<len(points):
        stops.add(home_count-1)
    # Homing is a joint-space curve, not a Cartesian polyline to corner-stop.
    for i in range(max(1,approach_count-1,home_count-1),len(points)-1):
        a,b=points[i]-points[i-1],points[i+1]-points[i]
        lengths=np.linalg.norm(a)*np.linalg.norm(b)
        if lengths>1e-14 and np.dot(a,b)/lengths<np.cos(np.deg2rad(30)):
            stops.add(i)
    return sorted(stops)


def smooth_leg_time(schedule,start,end):
    """Zero reference velocity at both ends of a whole edge/approach leg."""
    u=float(np.clip((schedule-start)/(end-start),0.,1.))
    return start+(end-start)*(3*u*u-2*u*u*u)


def execute_path(robot,points,degrees,config,records,*,phase='triangle',bias0=None,
                 approach_count=0,home_count=0,joint_goal_only=False,speed_scale=1.,cartesian_limit_m=.006,
                 joint_speed_deg_s=None,reference_times_s=None,pre_smoothed=False,
                 active_joint_indices=None):
    """Stream a continuous time-indexed path; settle only at the final target.

    Dense IK samples define a reference curve, not 150 independent stop goals.
    Virtual path time pauses for lag; excessive or persistent error still stops
    execution. The command lead, bias and slew bounds are unchanged.
    """
    if config['mapping_verified'] is not True:
        raise ValueError('Joint mapping is unverified')
    validate_config(config)
    if not np.isfinite(cartesian_limit_m) or not .006<=cartesian_limit_m<=.030:
        raise ValueError('Cartesian tracking limit must be between 6 and 30 mm')
    speed_scale=validate_speed_scale(speed_scale)
    timing_speed=config['speed_deg_s'] if joint_speed_deg_s is None else float(joint_speed_deg_s)
    if not np.isfinite(timing_speed) or not 0<timing_speed<=5:
        raise ValueError('Requested joint command cap must be positive and at most 5 deg/s')
    active_motion_scale=speed_scale
    points=np.asarray(points,dtype=float)
    degrees=np.asarray(degrees,dtype=float)
    if (degrees.ndim!=2 or degrees.shape[1]!=5 or len(degrees)<2
            or points.shape!=(len(degrees),3)
            or not np.isfinite(points).all() or not np.isfinite(degrees).all()):
        raise ValueError('Invalid trajectory arrays')
    for candidate in degrees:
        check_limits(to_model(candidate,config),config)
    inactive=np.zeros(5,dtype=bool)
    if active_joint_indices is not None:
        active=list(active_joint_indices)
        if not active or any(type(i) is not int or not 0<=i<5 for i in active):
            raise ValueError('Invalid active joint selection')
        inactive[:]=True;inactive[active]=False
        if np.max(np.abs(degrees[:,inactive]-degrees[0,inactive]),initial=0)>1e-8:
            raise ValueError('Inactive joint targets must remain constant')
    measured=read_joints(robot)
    if np.max(np.abs(measured-degrees[0]))>.5:
        raise ValueError('Robot moved since planning; capture and replan')
    if reference_times_s is None:
        if pre_smoothed:raise ValueError('Pre-smoothed playback requires reference timestamps')
        times=np.r_[0.,np.cumsum(path_times(points,degrees,timing_speed,speed_scale=speed_scale))]
    else:
        times=np.asarray(reference_times_s,dtype=float)
        if (times.shape!=(len(points),) or not np.isfinite(times).all()
                or times[0]!=0 or np.any(np.diff(times)<=0) or speed_scale!=1.):
            raise ValueError('Invalid reference timestamps; use speed_scale=1')
        if np.max(np.abs(np.diff(degrees,axis=0))/np.diff(times)[:,None])>timing_speed+1e-8:
            raise ValueError('Reference exceeds joint speed cap')
    previous=measured.copy()
    bias=np.zeros(5) if bias0 is None else vector(bias0,5,'initial bias').copy()
    if np.max(np.abs(bias))>BIAS_LIMIT_DEG:
        raise ValueError('Initial bias exceeds bound')
    low=np.min(degrees,axis=0)-config['tracking_abort_deg']
    high=np.max(degrees,axis=0)+config['tracking_abort_deg']
    interval=.05
    began=previous_tick=progress_time=time.monotonic()
    progress_pose=measured.copy()
    virtual=schedule=0.
    previous_error=0.
    previous_joint_error=0.
    previous_reference=points[0].copy()
    previous_desired=degrees[0].copy()
    last_progress_index=0
    stops=([len(points)-1] if phase=='home' or joint_goal_only
           else vertex_stops(points,approach_count,home_count))
    leg_number=0
    leg_start=0
    stop_index=stops[0]
    settled_since=None
    while True:
        tick=time.monotonic()
        dt=min(max(tick-previous_tick,0.),.1)
        previous_tick=tick
        measured=read_joints(robot)
        check_limits(to_model(measured,config),config)
        if np.max(np.abs(measured[inactive]-degrees[0,inactive]),initial=0)>.5:
            raise RuntimeError('Inactive joint drift exceeds 0.5 degrees; motion stopped')
        if np.max(np.abs(measured-previous))>config['tracking_abort_deg']:
            raise RuntimeError('Tracking fault relative to sent command; motion stopped')
        if np.any(measured<low) or np.any(measured>high):
            raise RuntimeError('Measured position exceeds planned path envelope')
        if np.max(np.abs(measured-progress_pose))>.1:
            progress_time,progress_pose=tick,measured.copy()
        # Reduce reference speed within the envelope, retaining hard stops.
        # No increase in force or command lead is made for lagging joints.
        homing=(phase=='home' or (home_count>1 and virtual<=times[home_count-1]))
        joint_space=(joint_goal_only or homing or phase=='approach'
                     or (approach_count>1 and virtual<=times[approach_count-1]))
        position=fk(to_model(measured,config))[:3,3]
        current_position_lag=float(np.linalg.norm(position-previous_reference))
        current_joint_lag=float(np.max(np.abs(previous_desired-measured)))
        new_motion_scale=adaptive_motion_scale(speed_scale,active_motion_scale,
                         current_position_lag,current_joint_lag,homing=joint_space)
        if new_motion_scale<active_motion_scale:
            print(f'Tracking lag: reducing requested {speed_scale:g}x motion to 1x for the rest of this run.')
        active_motion_scale=new_motion_scale
        command_speed=min(5.,timing_speed*active_motion_scale)
        feedback_scale=reference_speed_scale(current_position_lag,current_joint_lag,homing=joint_space,
                                             cartesian_limit_m=cartesian_limit_m)
        advance=dt*feedback_scale*active_motion_scale/speed_scale
        schedule=min(times[stop_index],schedule+advance)
        leg_is_home=(phase=='home' or joint_goal_only
                     or (home_count>1 and stop_index<=home_count-1))
        virtual=(schedule if leg_is_home or pre_smoothed
                 else smooth_leg_time(schedule,times[leg_start],times[stop_index]))
        index=min(int(np.searchsorted(times,virtual,side='right')-1),len(times)-2)
        homing=(phase=='home' or (home_count>1 and virtual<=times[home_count-1]))
        joint_space=(joint_goal_only or homing or phase=='approach'
                     or (approach_count>1 and virtual<=times[approach_count-1]))
        alpha=(virtual-times[index])/(times[index+1]-times[index])
        desired=(1-alpha)*degrees[index]+alpha*degrees[index+1]
        reference=(1-alpha)*points[index]+alpha*points[index+1]
        error=float(np.linalg.norm(position-reference))
        joint_error=float(np.max(np.abs(desired-measured)))
        effective_limits=settling_limits(measured,config)
        phase_label=('approach' if index+1<approach_count else 'triangle') if approach_count else phase
        if homing:
            phase_label='home'
        elif joint_space and not joint_goal_only:
            phase_label='approach'
        observation=dict(phase=phase_label,waypoint=index+1,monotonic_s=tick,
                         trajectory_time_s=virtual,measured_deg=measured.tolist(),
                         schedule_time_s=schedule,active_vertex_index=stop_index,
                         reference_speed_scale=feedback_scale,
                         requested_speed_scale=speed_scale,command_speed_limit_deg_s=command_speed,
                         active_speed_scale=active_motion_scale,
                         inferred_position_m=position.tolist(),waypoint_error_m=error,
                         target_deg=degrees[-1].tolist(),desired_deg=desired.tolist(),
                         max_joint_error_deg=joint_error,
                         settling_position_tolerance_m=effective_limits[1],
                         settling_joint_tolerance_deg=effective_limits[0],
                         cartesian_tracking_enforced=not joint_space,
                         control_space='joint' if joint_space else 'cartesian',
                         encoder_step_deg=ENCODER_STEP_DEG)
        records.append(observation)
        if tracking_fault(error,joint_error,homing=joint_space,cartesian_limit_m=cartesian_limit_m):
            raise RuntimeError(f'Trajectory tracking error: {error*1000:.3f} mm, '
                               f'{joint_error:.3f} deg; motion stopped')
        at_stop=schedule>=times[stop_index]
        joint_stop=joint_goal_only and stop_index==len(degrees)-1
        stop_reached=(np.max(np.abs(measured-degrees[stop_index]))<=effective_limits[0]
                      if joint_stop else waypoint_reached(measured,degrees[stop_index],error,limits=effective_limits))
        if at_stop and stop_reached:
            settled_since=tick if settled_since is None else settled_since
            observation['vertex_settling']=True
            if tick-settled_since>=.25:
                observation['vertex_reached']=True
                if stop_index==len(degrees)-1:
                    observation['waypoint_reached']=True
                    print(f'{phase} completed; inferred final tool error {error*1000:.2f} mm; '
                          f'max joint error {np.max(np.abs(measured-degrees[-1])):.3f} deg')
                    return measured
                print(f'Vertex {stop_index} settled; starting next edge.')
                leg_start=stop_index
                leg_number+=1
                stop_index=stops[leg_number]
                settled_since=None
                progress_time=tick
        else:
            settled_since=None
        # Budget for a possible return to the original speed, plus the same
        # feedback/settling allowance. This is still a finite timeout.
        nominal_with_fallback=times[-1]*max(1.,speed_scale)
        if tick-began>3*nominal_with_fallback+10 or (tick-progress_time>4 and joint_error>effective_limits[0]):
            worst=int(np.argmax(np.abs(desired-measured)))
            sent_lead=float(previous[worst]-measured[worst])
            raise RuntimeError(f'Trajectory timeout/stall: reference error {error*1000:.3f} mm, '
                               f'{joint_error:.3f} deg. Worst joint {JOINTS[worst]}, '
                               f'sent lead {sent_lead:.3f} deg / cap {TRIANGLE_LEAD_DEG:.1f}. '
                               'Motors are not tracking; motion stopped')
        command,bias=compensated_command(desired,measured,previous,bias,interval,
                                         command_speed)
        command[inactive]=degrees[0,inactive]
        bias[inactive]=0.
        check_limits(to_model(command,config),config)
        sent=robot.send_action({f'{n}.pos':float(v) for n,v in zip(JOINTS,command)})
        previous=vector([sent[f'{n}.pos'] for n in JOINTS],5,'sent command')
        if np.max(np.abs(previous[inactive]-degrees[0,inactive]),initial=0)>1e-8:
            raise RuntimeError('Driver changed inactive joint targets; motion stopped')
        observation.update(requested_command_deg=command.tolist(),sent_command_deg=previous.tolist(),
                           integral_bias_deg=bias.tolist(),command_lead_limit_deg=TRIANGLE_LEAD_DEG)
        previous_error,previous_joint_error=error,joint_error
        previous_reference,previous_desired=reference.copy(),desired.copy()
        if index-last_progress_index>=25:
            print(f'{phase_label}: sample {index+1}/{len(degrees)-1}; tracking error {error*1000:.2f} mm')
            last_progress_index=index
        time.sleep(max(0.,interval-(time.monotonic()-tick)))




def read_motor_registers(bus,joint):
    """Read servo configuration/telemetry without sending motor target writes.

    Unsupported register names are recorded. Communication failure ends the
    snapshot immediately so disconnect is not delayed by repeated retries.
    """
    result=dict(joint=joint,raw_registers={},note='Raw readings only; no physical units or diagnoses inferred')
    for register in ['Torque_Enable','Operating_Mode','P_Coefficient','I_Coefficient','D_Coefficient',
                     'CW_Dead_Zone','CCW_Dead_Zone','Minimum_Startup_Force',
                     'Max_Torque_Limit','Torque_Limit','Overload_Torque','Protection_Current',
                     'Goal_Position','Present_Position','Present_Load','Present_Current',
                     'Present_Voltage','Present_Temperature','Status']:
        try:
            value=bus.read(register,joint,normalize=False)
            result['raw_registers'][register]=value.item() if isinstance(value,np.generic) else value
        except (ConnectionError,TimeoutError,OSError) as exc:
            result['raw_registers'][register]=dict(error=repr(exc))
            break
        except Exception as exc:
            result['raw_registers'][register]=dict(error=repr(exc))
    return result


def fault_diagnostics(robot,records):
    """Snapshot the worst joint after a fault; no settings or target writes."""
    if not records or getattr(robot,'bus',None) is None:
        return dict(note='No connected motor telemetry available')
    row=records[-1]
    worst=int(np.argmax(np.abs(np.array(row['desired_deg'])-row['measured_deg'])))
    return read_motor_registers(robot.bus,JOINTS[worst])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute',action='store_true',help='Connect, plan from live pose, then ask before motion')
    mode.add_argument('--from-state',help='Offline plan from a captured state or execution log')
    parser.add_argument('--viewer',action='store_true',help='Offline preview only; requires --from-state')
    parser.add_argument('--side-mm',type=float,default=100.)
    parser.add_argument('--start-mm',nargs=3,type=float,default=None,
                        metavar=('X','Y','Z'),help='Cartesian triangle start after homing; default 300 -50 200 mm')
    parser.add_argument('--home-only',action='store_true',help='Only move to all-zero model joint angles; do not trace')
    parser.add_argument('--skip-home',action='store_true',
                        help='Checked direct approach from live pose; avoid the extended zero-pose detour')
    parser.add_argument('--speed-scale',type=float,default=1.,
                        help='Trajectory speed multiplier, >0 to 5; absolute joint command cap stays 5 deg/s')
    parser.add_argument('--shoulder-p',type=int,choices=(16,24,32),default=None,
                        help='Override only shoulder_lift P with I=0 D=32; restore on exit')
    args=parser.parse_args()
    try:
        validate_speed_scale(args.speed_scale)
    except ValueError as exc:
        parser.error(str(exc))
    if args.viewer and args.execute:
        parser.error('Viewer is offline only; use --from-state')
    if not np.isfinite(args.side_mm) or not 5<=args.side_mm<=100:
        parser.error('Side must be between 5 and 100 mm')
    if args.start_mm is not None and not np.isfinite(args.start_mm).all():
        parser.error('--start-mm must contain finite values')
    if args.home_only and args.start_mm is not None:
        parser.error('--home-only cannot be combined with --start-mm')
    if args.home_only and args.skip_home:
        parser.error('--skip-home cannot be combined with --home-only')
    if not args.home_only and args.start_mm is None:
        args.start_mm=[300.,-50.,200.]
    config=json.loads((ROOT/'robot_config.json').read_text(encoding='utf-8-sig'))
    if args.execute and config['mapping_verified'] is not True:
        parser.error('Verify the joint mapping before hardware execution')
    robot=None
    original_gains=None
    records=[]
    report=dict(status='planning',config=config,side_mm=args.side_mm,
                requested_shoulder_gains=None if args.shoulder_p is None else gains_for_p(args.shoulder_p),
                settling_position_tolerance_m=SETTLE_POSITION_M,
                settling_joint_tolerance_deg=SETTLE_JOINT_DEG,
                hardware_execution_requested=args.execute)
    report.update(command_lead_limit_deg=TRIANGLE_LEAD_DEG,integral_bias_limit_deg=BIAS_LIMIT_DEG,
                  controller_version='optional_direct_approach_v13',start_mm=args.start_mm,
                  skip_home=args.skip_home,
                  vertex_dwell_s=.25,
                  speed_fallback_thresholds=dict(position_m=.0025,joint_deg=.75),
                  requested_speed_scale=args.speed_scale,
                  command_speed_limit_deg_s=min(5.,config['speed_deg_s']*args.speed_scale),
                  home_only=args.home_only,zero_model_rad=[0.]*5,
                  zero_robot_deg=to_robot(np.zeros(5),config).tolist(),
                  encoder_step_deg=ENCODER_STEP_DEG,
                  maximum_added_position_allowance_m=.001)
    try:
        if args.from_state:
            from pathlib import Path
            state=json.loads(Path(args.from_state).read_text())
            start=state.get('robot_degrees',state.get('final_robot_degrees'))
            if start is None and state.get('observations'):
                start=state['observations'][-1]['measured_deg']
            if start is None:
                raise ValueError('State needs robot_degrees or final_robot_degrees')
        else:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
            print('Connecting may enable torque. Support the arm; clear the full triangle area.')
            robot=SO101Follower(SO101FollowerConfig(port=config['port'],id=config['robot_id'],
                  use_degrees=True,max_relative_target=TRIANGLE_LEAD_DEG,
                  disable_torque_on_disconnect=True))
            if not robot.calibration:
                raise ValueError('Calibration missing')
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise ValueError('Saved and motor calibration differ')
            if args.shoulder_p is not None:
                original_gains=read_gains(robot.bus)
                report['original_shoulder_gains']=original_gains
                report['applied_shoulder_gains']=set_gains(robot.bus,gains_for_p(args.shoulder_p))
                print('Verified shoulder_lift gains:',report['applied_shoulder_gains'])
            start=read_joints(robot)
        report['initial_robot_degrees']=vector(start,5,'initial degrees').tolist()
        approach_points,approach_qs,approach_degrees,home_count=build_initial_approach(
            start,config,skip_home=args.skip_home,start_mm=args.start_mm)
        report['home_waypoint_count']=home_count
        if args.home_only:
            points=approach_points[-1:]; qs=approach_qs[-1:]; degrees=approach_degrees[-1:]
            vertices=np.repeat(points,3,axis=0)
        else:
            vertices,points,qs,degrees=build_current_triangle(approach_degrees[-1],config,args.side_mm)
        simulation=setup_mujoco()
        approach_stats=validate_simulation(approach_points,approach_qs,simulation[-1],simulation[2])
        stats=None if args.home_only else validate_simulation(points,qs,simulation[-1],simulation[2])
        report.update(status='planned',vertices_m=vertices.tolist(),
                      points_m=points.tolist(),joint_degrees=degrees.tolist(),simulation=stats)
        report['approach']=dict(points_m=approach_points.tolist(),joint_degrees=approach_degrees.tolist(),
                                simulation=approach_stats)
        print('Triangle vertices XYZ in baseframe (mm):\n',vertices*1000)
        print('Model zero is robot degrees:',to_robot(np.zeros(5),config))
        print('Maximum per-joint travel from start (deg):',np.max(np.abs(degrees-degrees[0]),axis=0))
        approach_seconds=sum(path_times(approach_points,approach_degrees,config['speed_deg_s'],speed_scale=args.speed_scale))
        triangle_seconds=sum(path_times(points,degrees,config['speed_deg_s'],speed_scale=args.speed_scale))
        print(f'Nominal duration at least {approach_seconds+triangle_seconds:.1f} s '
              f'(approach {approach_seconds:.1f}, triangle {triangle_seconds:.1f}), plus settling')
        print('Approach tool envelope XYZ min/max (mm):',approach_points.min(axis=0)*1000,
              approach_points.max(axis=0)*1000)
        print('MuJoCo path check:',stats)
        print('Automatic approach check:',approach_stats)
        print(f'Controller: {TRIANGLE_LEAD_DEG:.1f} degree command lead, '
              f'{BIAS_LIMIT_DEG:.1f} degree maximum tracking bias; '
              f'command speed capped at {min(5.,config["speed_deg_s"]*args.speed_scale):g} deg/s '
              f'({args.speed_scale:g}x timing). Faster runs fall back to 1x if tracking lags.')
        if args.from_state:
            if args.viewer:
                show(vertices,approach_points,approach_qs,
                     max(.1,approach_seconds),simulation)
                if not args.home_only:
                    show(vertices,points,qs,max(.1,triangle_seconds),simulation)
            report['status']='offline_preview_only'
            return
        print('Approach directly from the current pose along the checked joint-space route.' if args.skip_home
              else 'First home to all-zero model joint angles along the checked joint-space route.')
        if not args.home_only:
            print('Then trace the printed triangle vertices in the air.')
        print('Orientation is free; clear the whole arm and gripper. Have a physical stop ready.')
        print('End/abort disables torque: support the arm without entering its moving path.')
        confirmation='HOME' if args.home_only else 'TRACE'
        if input(f'Type {confirmation} to proceed: ').strip()!=confirmation:
            report['status']='cancelled'
            return
        report['status']='executing'
        # A single controller preserves command/bias continuity at the transition.
        all_points=np.vstack([approach_points,points[1:]])
        all_degrees=np.vstack([approach_degrees,degrees[1:]])
        final=execute_path(robot,all_points,all_degrees,config,records,
                           approach_count=len(approach_points),home_count=home_count,
                           joint_goal_only=args.home_only,speed_scale=args.speed_scale)
        report.update(status='completed',final_robot_degrees=final.tolist())
        print('Homing complete. Support arm for torque release.' if args.home_only
              else 'Triangle complete. Support arm for torque release.')
    except BaseException as exc:
        report.update(status='aborted',error=repr(exc))
        if isinstance(exc,RuntimeError) and robot is not None and robot.is_connected:
            try:
                report['motor_diagnostics']=fault_diagnostics(robot,records)
            except Exception as diagnostic_error:
                report['motor_diagnostics']=dict(error=repr(diagnostic_error))
        raise
    finally:
        try:
            if robot is not None and robot.is_connected:
                try:
                    if original_gains is not None:
                        report['restored_shoulder_gains']=set_gains(robot.bus,original_gains)
                        report['shoulder_gains_restored']=True
                except BaseException as restore_error:
                    report['shoulder_gains_restored']=False
                    report['gain_restore_error']=repr(restore_error)
                    print('WARNING: shoulder gain restoration failed:',restore_error)
                finally:
                    print('Disconnecting; torque will be disabled. Support the arm.')
                    robot.disconnect()
        finally:
            report['observations']=records
            report['speed_fallback_used']=any(r.get('active_speed_scale',args.speed_scale)<args.speed_scale for r in records)
            folder=ROOT/'logs';folder.mkdir(exist_ok=True)
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            path=folder/f'{stamp}_real_triangle.json'
            path.write_text(json.dumps(report,indent=2)+'\n')
            print('Saved:',path)


if __name__=='__main__':
    main()
