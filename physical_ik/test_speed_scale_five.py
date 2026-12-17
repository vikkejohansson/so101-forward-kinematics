"""5x timing request retains the existing absolute 5 deg/s joint cap."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import trace_triangle_real as t
from control import ROOT
cfg=json.loads((ROOT/'robot_config.json').read_text(encoding='utf-8-sig'))
assert t.validate_speed_scale(5)==5
points=np.zeros((2,3));degrees=np.zeros((2,5));degrees[-1,0]=5
duration=t.path_times(points,degrees,2.,speed_scale=5.)[0]
assert duration>=1.5*5/5  # smoothstep peak speed cannot exceed 5 deg/s
np.testing.assert_allclose(t.path_times(points,degrees,2.,speed_scale=2.),t.path_times(points,degrees,2.)/2)
start=t.to_robot(np.zeros(5),cfg)
degrees=np.array([start,start+np.array([1.,0,0,0,0])])
points=np.array([t.fk(t.to_model(d,cfg))[:3,3] for d in degrees])
clock=[0.]
class Robot:
    def __init__(self):self.q=start.copy()
    def get_observation(self):return {f'{n}.pos':v for n,v in zip(t.JOINTS,self.q)}
    def send_action(self,action):
        q=np.array([action[f'{n}.pos'] for n in t.JOINTS])
        assert np.max(np.abs(q-self.q))<=.25+1e-8
        assert np.max(np.abs(q-self.q))<=t.TRIANGLE_LEAD_DEG
        self.q=q;return action
fake=SimpleNamespace(monotonic=lambda:clock[0],sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
rows=[]
with patch.object(t,'time',fake):
    t.execute_path(Robot(),points,degrees,cfg,rows,joint_goal_only=True,speed_scale=5.)
assert rows[-1]['waypoint_reached']
assert all(r['command_speed_limit_deg_s']<=5 for r in rows)
assert all(r['requested_speed_scale']==5 for r in rows)
assert t.adaptive_motion_scale(5.,5.,0.,.8,homing=True)==1.
assert t.tracking_fault(0.,2.01,homing=True)
print('PASS: speed_scale=5 accepted; reference timing and command slew capped at 5 deg/s; 2x behavior/fallback/tracking retained')
print('No hardware connection or movement.')
