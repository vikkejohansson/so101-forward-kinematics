"""Offline timing and command-speed checks for the 2x option."""
import json
from types import SimpleNamespace
import numpy as np
import trace_triangle_real as t


def main():
    cfg=json.loads((t.ROOT/'robot_config.json').read_text(encoding='utf-8-sig'))
    points,qs,degrees=t.build_zero_approach([-4.,10.,4.,-3.,1.],cfg)
    normal=t.path_times(points,degrees,cfg['speed_deg_s'])
    fast=t.path_times(points,degrees,cfg['speed_deg_s'],speed_scale=2.)
    np.testing.assert_allclose(fast,normal/2,atol=1e-12)
    for bad in [0,-1,5.1,np.inf,np.nan]:
        try:
            t.validate_speed_scale(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid speed multiplier accepted')
    original=t.time
    clock=[0.]
    def sleep(seconds):
        clock[0]+=seconds
    t.time=SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep)
    class Robot:
        def __init__(self):
            self.q=degrees[0].copy()
            self.maximum_step=0.
        def get_observation(self):
            return {f'{n}.pos':v for n,v in zip(t.JOINTS,self.q)}
        def send_action(self,action):
            q=np.array([action[f'{n}.pos'] for n in t.JOINTS])
            step=float(np.max(np.abs(q-self.q)))
            assert step<=.2+1e-9  # 4 degrees/s at 20 Hz.
            assert step<=t.TRIANGLE_LEAD_DEG+1e-9
            self.maximum_step=max(self.maximum_step,step)
            self.q=q
            return action
    try:
        robot=Robot();records=[]
        final=t.execute_path(robot,points,degrees,cfg,records,phase='home',
                             joint_goal_only=True,speed_scale=2.)
        assert records[-1]['waypoint_reached']
        assert all(r['requested_speed_scale']==2 and r['command_speed_limit_deg_s']==4 for r in records)
        assert records[-1]['trajectory_time_s']<=sum(fast)+1e-9
        _,triangle_points,_,triangle_degrees=t.build_current_triangle(degrees[-1],cfg)
        full_points=np.vstack([points,triangle_points[1:]])
        full_degrees=np.vstack([degrees,triangle_degrees[1:]])
        full_records=[]
        t.execute_path(Robot(),full_points,full_degrees,cfg,full_records,
                       home_count=len(points),approach_count=len(points),speed_scale=2.)
        assert full_records[-1]['waypoint_reached']
    finally:
        t.time=original
    print(f'PASS: planned timing {sum(normal):.3f} s -> {sum(fast):.3f} s at 2x')
    print('PASS: 4 deg/s command cap; joint/lead limits and feedback slowdown unchanged; invalid speeds rejected')
    print('No robot connection; actual timing can be longer when tracking feedback slows progress.')


if __name__=='__main__':
    main()
