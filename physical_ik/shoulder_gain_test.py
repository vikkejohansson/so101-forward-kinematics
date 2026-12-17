"""Small shoulder-only selectable P=16/24/32 trial with I=0 D=32.

Default: -1.5 robot degrees in 10 seconds, then 3 seconds of measurement.
Only shoulder_lift gets new gains; other arm targets hold their initial angles.
Connection/gain application can enable torque; support the arm during setup
and release. Original shoulder gains are restored in cleanup when possible.
"""
import argparse
from datetime import datetime,timezone
import json
import time
import numpy as np
from control import ROOT,JOINTS,read_joints,to_model,fk,check_limits,simulation_check,validate_config

JOINT='shoulder_lift'
INDEX=JOINTS.index(JOINT)
GAINS={'P_Coefficient':24,'I_Coefficient':0,'D_Coefficient':32}
SPEED=.5
LEAD=1.5
RAMP_SECONDS=10.
HOLD_SECONDS=3.


def gains_for_p(p):
    if type(p) is not int or p not in (16,24,32):
        raise ValueError('P must be one of 16, 24 or 32')
    return dict(GAINS,P_Coefficient=p)


def read_gains(bus):
    return {name:int(bus.read(name,JOINT,normalize=False)) for name in GAINS}


def inspect_integral_limit(bus):
    """Use only an unambiguous driver register; never guess/write address 25."""
    if not hasattr(bus,'motors') or not hasattr(bus,'model_ctrl_table'):
        return dict(supported=False,reason='Bus does not expose a register map; I=1 refused')
    motor=bus.motors[JOINT]
    table=bus.model_ctrl_table[motor.model]
    result=dict(model=motor.model,supported=False,
                documentation='https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation')
    candidates=[name for name in ('Integral_Limit','Integral_Limit_Value','Position_Integral_Limit') if name in table]
    if not candidates:
        result['reason']='Driver has no named integral-limit register; firmware-specific mapping must be verified'
        if table.get('Minimum_Startup_Force')==(24,2):
            result['mapping_conflict']='Driver assigns address 25 to startup-force high byte; ST documentation calls it integral limit'
        return result
    name=candidates[0];address,length=table[name]
    if (address,length)!=(25,1) or any(
        key not in candidates and addr<=25<addr+size for key,(addr,size) in table.items()):
        result['reason']='Integral-limit mapping is unexpected or overlaps another register'
        return result
    value=int(bus.read(name,JOINT,normalize=False))
    if not 0<=value<=254:raise RuntimeError('Invalid integral-limit readback')
    result.update(supported=True,register=name,raw_value=value,bounded=value>0)
    if value==0:result['reason']='Zero disables the integral limit; I=1 trial refused'
    return result


def set_gains(bus,gains):
    """Change only shoulder gains, seeding a current-position hold before enable."""
    with bus.torque_disabled(motors=[JOINT]):
        present=float(bus.read('Present_Position',JOINT,normalize=True))
        if not np.isfinite(present):
            raise RuntimeError('Invalid shoulder reading; gains not applied')
        # A stale Goal_Position must not cause a large jump on torque re-enable.
        bus.write('Goal_Position',JOINT,present,normalize=True)
        for name,value in gains.items():
            bus.write(name,JOINT,int(value),normalize=False)
    actual=read_gains(bus)
    if actual!=gains:
        raise RuntimeError(f'Gain readback mismatch: expected {gains}, got {actual}')
    return actual


def make_plan(start,delta,config):
    validate_config(config)
    if not np.isfinite(delta) or not .5<=abs(delta)<=2:
        raise ValueError('Trial displacement must be 0.5 to 2 degrees in magnitude')
    start=np.asarray(start,dtype=float)
    if start.shape!=(5,) or not np.isfinite(start).all():
        raise ValueError('Expected five finite joint readings')
    target=start.copy();target[INDEX]+=delta
    for angle in [start,target]:
        check_limits(to_model(angle,config),config)
    position=fk(to_model(start,config))[:3,3]
    end_position=fk(to_model(target,config))[:3,3]
    displacement=float(np.linalg.norm(end_position-position))
    if displacement>config['max_cartesian_step_m']+1e-12:
        raise ValueError('Trial exceeds configured Cartesian displacement limit; use --delta-deg -1 or a smaller move')
    return dict(start_deg=start.tolist(),target_deg=target.tolist(),delta_deg=delta,
                target_position_m=end_position.tolist(),cartesian_displacement_m=displacement)


def telemetry(bus):
    values={name:int(bus.read(name,JOINT,normalize=False)) for name in
            ['Status','Present_Temperature','Present_Voltage','Present_Load','Present_Current']}
    if values['Status']!=0:
        raise RuntimeError(f"Servo reports alarm status {values['Status']}")
    if values['Present_Temperature']>=55:
        raise RuntimeError('Servo temperature reached 55 C; test stopped')
    return values


def run_trial(robot,plan,config,records,*,peak_speed=None):
    duration,speed=trial_profile(plan['delta_deg'],peak_speed)
    start=np.array(plan['start_deg']);target=np.array(plan['target_deg'])
    measured=read_joints(robot)
    if np.max(np.abs(measured-start))>.5:
        raise RuntimeError('Arm moved after planning; no trial commands sent')
    previous=measured.copy()
    began=time.monotonic()
    progress_time=began
    progress_angle=measured[INDEX]
    next_telemetry=began
    hold=HOLD_SECONDS
    interval=.05
    previous_tick=None
    previous_measured=None
    previous_send=None
    while True:
        tick=time.monotonic();elapsed=tick-began
        read_started=time.monotonic()
        measured=read_joints(robot)
        read_finished=time.monotonic()
        check_limits(to_model(measured,config),config)
        if np.max(np.abs(measured-previous))>2.:
            raise RuntimeError('Tracking error relative to previous command exceeds 2 degrees')
        others=np.arange(5)!=INDEX
        if np.max(np.abs(measured[others]-start[others]))>.5:
            raise RuntimeError('Another arm joint moved more than 0.5 degrees; trial stopped')
        if abs(measured[INDEX]-start[INDEX])>3.:
            raise RuntimeError('Shoulder moved outside the 3 degree trial envelope')
        u=float(np.clip(elapsed/duration,0.,1.))
        desired=start.copy()
        desired[INDEX]=start[INDEX]+(3*u*u-2*u*u*u)*(target[INDEX]-start[INDEX])
        error=float(desired[INDEX]-measured[INDEX])
        if abs(error)>2.:
            raise RuntimeError('Shoulder reference tracking error exceeds 2 degrees')
        recent=[r['tracking_error_deg'] for r in records if r['elapsed_s']>=elapsed-1.]
        if len(recent)>=10 and np.ptp(recent+[error])>1.5:
            raise RuntimeError('Rapid tracking-error variation exceeds 1.5 degrees; trial stopped')
        if abs(measured[INDEX]-progress_angle)>=.1:
            progress_time,progress_angle=tick,measured[INDEX]
        # Start the no-progress timer only once meaningful demand exists.
        # Tiny beginning-of-ramp commands may be below motor/readout resolution.
        if abs(previous[INDEX]-measured[INDEX])<.75:
            progress_time=tick
        elif elapsed<duration and tick-progress_time>4:
            raise RuntimeError('No shoulder progress for 4 seconds under sustained demand')
        row=dict(elapsed_s=elapsed,measured_deg=measured.tolist(),
                 shoulder_reference_deg=float(desired[INDEX]),tracking_error_deg=error,
                 loop_start_s=tick-began,
                 loop_interval_s=None if previous_tick is None else tick-previous_tick,
                 read_start_s=read_started-began,read_end_s=read_finished-began,
                 read_duration_s=read_finished-read_started,
                 measured_shoulder_step_deg=None if previous_measured is None else float(measured[INDEX]-previous_measured),
                 previous_command_deg=float(previous[INDEX]))
        previous_tick=tick;previous_measured=float(measured[INDEX])
        if tick>=next_telemetry:
            row['telemetry_raw']=telemetry(robot.bus)
            next_telemetry=tick+.5
        records.append(row)
        if elapsed>=duration+hold:
            final_error=float(target[INDEX]-measured[INDEX])
            settling=[r['measured_deg'][INDEX] for r in records if r['elapsed_s']>=duration+1.]
            return dict(status='measurement_complete',measured_delta_deg=float(measured[INDEX]-start[INDEX]),
                        final_error_deg=final_error,within_half_degree=abs(final_error)<=.5,
                        settling_peak_to_peak_deg=float(np.ptp(settling)) if settling else None,
                        note='Gain-response measurement, not full triangle validation')
        # Only the shoulder target changes. Other arm goals stay at initial angles.
        command=start.copy()
        goal=measured[INDEX]+np.clip(error,-LEAD,LEAD)
        command[INDEX]=previous[INDEX]+np.clip(goal-previous[INDEX],-speed*interval,speed*interval)
        if abs(command[INDEX]-measured[INDEX])>LEAD+1e-9:
            raise RuntimeError('Cannot preserve shoulder lead and slew limits')
        check_limits(to_model(command,config),config)
        action={f'{name}.pos':float(value) for name,value in zip(JOINTS,command)}
        send_started=time.monotonic()
        row.update(send_start_s=send_started-began,
                   command_interval_s=None if previous_send is None else send_started-previous_send,
                   requested_deg=command.tolist(),requested_shoulder_step_deg=float(command[INDEX]-previous[INDEX]))
        sent=robot.send_action(action)
        send_finished=time.monotonic()
        row.update(send_end_s=send_finished-began,send_duration_s=send_finished-send_started)
        previous_send=send_started
        sent_array=np.array([sent[f'{name}.pos'] for name in JOINTS],dtype=float)
        if not np.isfinite(sent_array).all():
            raise RuntimeError('Invalid returned motor command')
        if np.max(np.abs(sent_array[others]-start[others]))>1e-6:
            raise RuntimeError('Driver changed a non-shoulder hold target; trial stopped')
        row['requested_deg']=command.tolist();row['sent_deg']=sent_array.tolist()
        previous=sent_array
        row['loop_work_s']=time.monotonic()-tick
        row['overrun_s']=max(0.,row['loop_work_s']-interval)
        time.sleep(max(0.,interval-(time.monotonic()-tick)))


def trial_profile(delta,peak_speed=None):
    if peak_speed is None:return RAMP_SECONDS,SPEED
    if peak_speed not in (.2,.5):raise ValueError('Speed comparison supports 0.2 or 0.5 deg/s')
    # Smoothstep maximum derivative is 1.5; same displacement, different duration.
    return 1.5*abs(delta)/peak_speed,peak_speed


def timing_summary(rows):
    result={}
    for key in ('command_interval_s','read_duration_s','send_duration_s','loop_work_s'):
        values=[r[key] for r in rows if r.get(key) is not None]
        if values:
            result[key]=dict(mean=float(np.mean(values)),maximum=float(max(values)),
                             p95=float(np.percentile(values,95)))
    steps=[abs(r['measured_shoulder_step_deg']) for r in rows if r.get('measured_shoulder_step_deg') is not None]
    if steps:
        result['max_measured_step_deg']=max(steps)
        result['unchanged_read_fraction']=sum(x<1e-9 for x in steps)/len(steps)
    result['loop_overruns']=sum(r.get('overrun_s',0.)>0 for r in rows)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Connect and apply temporary gains; ask MOVE before trial')
    parser.add_argument('--p',type=int,choices=(16,24,32),default=24,
                        help='Shoulder P gain; default 24; D=32 remains fixed')
    parser.add_argument('--i',type=int,choices=(0,1),default=0,
                        help='Compare I=0 and I=1 with --p 24; I=1 requires a readable nonzero integral limit')
    parser.add_argument('--inspect-integral-limit',action='store_true',
                        help='Connect and report integral-limit support, then exit without trial gain or movement commands')
    parser.add_argument('--delta-deg',type=float,default=-1.5,help='Shoulder movement, magnitude 0.5 to 2; default -1.5')
    parser.add_argument('--speed-deg-s',type=float,choices=(.2,.5),default=None,
                        help='Peak smoothstep speed for comparison: 0.2 or 0.5; requires P24/I0/D32')
    args=parser.parse_args()
    requested_gains=gains_for_p(args.p)
    if args.i and args.p!=24:parser.error('I comparison requires P=24 (D stays 32)')
    requested_gains['I_Coefficient']=args.i
    if args.speed_deg_s is not None and (args.p!=24 or args.i!=0):
        parser.error('Speed comparison requires P=24 I=0 D=32')
    if not args.execute:parser.error('Use --execute for the guarded physical test')
    if not np.isfinite(args.delta_deg) or not .5<=abs(args.delta_deg)<=2:
        parser.error('--delta-deg magnitude must be between 0.5 and 2')
    ramp_seconds,command_speed=trial_profile(args.delta_deg,args.speed_deg_s)
    config=json.loads((ROOT/'robot_config.json').read_text(encoding='utf-8-sig'))
    if config['mapping_verified'] is not True:parser.error('Verified robot/model mapping is required')
    validate_config(config)
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    robot=SO101Follower(SO101FollowerConfig(port=config['port'],id=config['robot_id'],
                           use_degrees=True,max_relative_target=LEAD,disable_torque_on_disconnect=True))
    folder=ROOT/'logs';folder.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    speed_label='' if args.speed_deg_s is None else f'_speed{args.speed_deg_s:g}'
    path=folder/f'{stamp}{speed_label}{"_I1" if args.i else ""}_P{args.p}_shoulder_gain_test.json'
    report=dict(status='initializing',joint=JOINT,requested_gains=requested_gains,
                trial_version='timed_speed_comparison_v3',
                trial_parameters=dict(delta_deg=args.delta_deg,ramp_seconds=ramp_seconds,
                                      hold_seconds=HOLD_SECONDS,control_interval_s=.05),
                speed_profile=dict(requested_peak_deg_s=args.speed_deg_s,command_cap_deg_s=command_speed),
                timing_note='Host timestamps bracket read/send calls; not servo sampling or motor actuation timestamps',
                connection_note='Original gains are captured after normal LeRobot connection configuration; only shoulder gains are overridden by this trial',
                limits=dict(delta_deg=2,speed_deg_s=SPEED,lead_deg=LEAD,tracking_deg=2,
                            cartesian_displacement_m=config['max_cartesian_step_m'],
                            rapid_error_variation_deg=1.5,
                            other_joint_drift_deg=.5,trial_travel_deg=3,temperature_c=55),
                observations=[])
    original=None;gain_change_attempted=False
    def save():path.write_text(json.dumps(report,indent=2)+'\n')
    try:
        if not robot.calibration:raise RuntimeError('Existing calibration missing')
        print('Support arm during setup. Connection and temporary gain application enable torque.')
        robot.connect(calibrate=False)
        if not robot.is_calibrated:raise RuntimeError('Calibration mismatch')
        original=read_gains(robot.bus)
        report['original_gains']=original
        report['initial_telemetry_raw']=telemetry(robot.bus)
        report['integral_limit']=inspect_integral_limit(robot.bus)
        print('Integral limit:',json.dumps(report['integral_limit'],indent=2))
        save()
        if args.inspect_integral_limit:
            report['status']='inspection_complete';return
        if args.i and (not report['integral_limit'].get('supported') or not report['integral_limit'].get('bounded')):
            raise RuntimeError('I=1 refused: no verified bounded integral-limit register. See integral_limit in log.')
        save()  # Preserve original settings before attempting any gain writes.
        gain_change_attempted=True
        report['applied_gains']=set_gains(robot.bus,requested_gains)
        print('Shoulder gains verified:',report['applied_gains'])
        time.sleep(1.)
        start=read_joints(robot)
        plan=make_plan(start,args.delta_deg,config)
        report['plan']=plan
        report['simulation']=simulation_check(plan,config)
        report['status']='ready';save()
        print('Starting robot degrees:',start)
        print('Shoulder target:',plan['target_deg'][INDEX],'; all other targets held constant.')
        print(f'{ramp_seconds:g} second ramp, {HOLD_SECONDS:g} second measurement hold. Clear path; have a stop/power disconnect ready.')
        print('For comparison, use the same starting pose and payload for each gain value; this test does not return the arm automatically.')
        if input('Type MOVE to start the shoulder-only trial: ').strip()!='MOVE':
            report['status']='cancelled';return
        report.update(run_trial(robot,plan,config,report['observations'],peak_speed=args.speed_deg_s))
        rows=report['observations']
        ramp=[r['tracking_error_deg'] for r in rows if r['elapsed_s']<=ramp_seconds]
        if ramp:
            report['ramp_rms_error_deg']=float(np.sqrt(np.mean(np.square(ramp))))
            report['ramp_max_abs_error_deg']=float(np.max(np.abs(ramp)))
        sign=float(np.sign(args.delta_deg))
        if rows:
            report['overshoot_beyond_target_deg']=max(0.,max(
                sign*(r['measured_deg'][INDEX]-plan['target_deg'][INDEX]) for r in rows))
        report['timing_summary']=timing_summary(rows)
        print(json.dumps({k:v for k,v in report.items() if k in ['status','measured_delta_deg','final_error_deg','within_half_degree']},indent=2))
        input('Test finished. Support the arm, then press Enter to restore gains and release torque...')
    except BaseException as exc:
        report.update(status='aborted',error=repr(exc))
        raise
    finally:
        try:
            if robot.is_connected and gain_change_attempted and original is not None:
                print('Restoring original shoulder gains and releasing torque; support the arm.')
                try:
                    report['restored_gains']=set_gains(robot.bus,original)
                    report['gains_restored']=True
                except Exception as exc:
                    report.update(gains_restored=False,restore_error=repr(exc))
                    print('GAIN RESTORATION FAILED:',exc)
        finally:
            try:
                if robot.is_connected:robot.disconnect()
            finally:
                report['timing_summary']=timing_summary(report['observations'])
                save();print('Saved:',path)


if __name__=='__main__':main()
