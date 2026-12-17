"""Offline regression for continuous homing and triangle playback."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import trace_triangle_real as t


def main():
    failure=json.loads(Path(r'C:\Users\Vikke\Koulu\Lerobot setti\physical_ik\logs\20261207T110509650472Z_real_triangle.json').read_text())
    cfg=failure['config']
    start=np.array(failure['observations'][-1]['measured_deg'])
    hp,hq,hd=t.build_zero_approach(start,cfg)
    np.testing.assert_allclose(hq[-1],np.zeros(5),atol=1e-12)
    np.testing.assert_allclose(hd[-1],[-5,12.4,2,0,0],atol=1e-12)
    np.testing.assert_allclose(hd[0],start)
    for q in hq:
        t.check_limits(q,cfg)
    # Planning should accept different valid starting poses, not assume a prior
    # triangle start. Reachability/collision checks remain separate.
    for q in [[.4,-.3,.5,-.4,.2],[-.5,.4,-.7,.3,-.6]]:
        p,qpath,d=t.build_zero_approach(t.to_robot(np.array(q),cfg),cfg)
        np.testing.assert_allclose(qpath[-1],np.zeros(5))
    vertices,points,qs,degrees=t.build_current_triangle(hd[-1],cfg)
    all_points=np.vstack([hp,points[1:]])
    all_degrees=np.vstack([hd,degrees[1:]])
    class Robot:
        def __init__(self,mode='deadband'):
            self.q=start.copy()
            self.command=start.copy()
            self.mode=mode
            self.sent=0
        def get_observation(self):
            return {f'{n}.pos':v for n,v in zip(t.JOINTS,self.q)}
        def send_action(self,action):
            command=np.array([action[f'{n}.pos'] for n in t.JOINTS])
            assert np.max(np.abs(command-self.command))<=.1+1e-9
            error=command-self.q
            assert np.max(np.abs(error))<=t.TRIANGLE_LEAD_DEG+1e-9
            if self.mode!='blocked':
                self.q+=np.sign(error)*np.minimum(np.maximum(np.abs(error)-.55,0.),.1)
            self.command=command.copy();self.sent+=1
            return action
    clock=[0.]
    original=t.time
    def sleep(seconds):
        clock[0]+=seconds
    t.time=SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep)
    try:
        records=[]
        final=t.execute_path(Robot(),hp,hd,cfg,records,phase='home',joint_goal_only=True)
        error=np.linalg.norm(t.fk(t.to_model(final,cfg))[:3,3]-hp[-1])
        assert t.waypoint_reached(final,hd[-1],error,limits=t.settling_limits(final,cfg))
        records=[]
        final=t.execute_path(Robot(),all_points,all_degrees,cfg,records,approach_count=len(hp),home_count=len(hp))
        assert records[-1]['waypoint_reached']
        assert any(row['phase']=='home' for row in records)
        assert any(row['phase']=='triangle' for row in records)
        blocked=Robot('blocked')
        try:
            t.execute_path(blocked,hp,hd,cfg,[])
        except RuntimeError as exc:
            assert 'stall' in str(exc) or 'tracking' in str(exc)
        else:
            raise AssertionError('Blocked motor did not cause an abort')
        stale=Robot();stale.q[0]+=1
        try:
            t.execute_path(stale,hp,hd,cfg,[])
        except ValueError:
            assert stale.sent==0
        else:
            raise AssertionError('Stale starting pose accepted')
    finally:
        t.time=original
    print('PASS: model-zero conversion, multiple initial poses, continuous homing/triangle with deadband, blocked motor and stale-pose stops')
    print('No robot connection; full fresh MuJoCo collision checks still required before hardware movement.')


if __name__=='__main__':
    main()
