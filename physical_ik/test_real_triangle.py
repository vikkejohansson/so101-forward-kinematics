"""Offline geometry and motor-interface tests. Never connects to a robot."""
import json
from types import SimpleNamespace
import numpy as np
import trace_triangle_real as t
from control import ROOT, JOINTS, fk, to_model


def main():
    cfg=json.loads((ROOT/'robot_config.json').read_text(encoding='utf-8-sig'))
    cfg['mapping_verified']=True  # Mock tests only.
    start=np.array([-3.03,1.10,12.66,3.52,1.27])
    vertices,points,qs,degrees=t.build_current_triangle(start,cfg)
    np.testing.assert_allclose(qs[0],to_model(start,cfg))
    for i in range(3):
        np.testing.assert_allclose(np.linalg.norm(vertices[i]-vertices[(i+1)%3]),.1,atol=1e-12)
    np.testing.assert_allclose(points[0],points[-1],atol=1e-12)
    for point,q in zip(points,qs):
        assert np.linalg.norm(fk(q)[:3,3]-point)<5e-5
    assert np.max(np.abs(np.diff(degrees,axis=0)))<=5
    class Robot:
        def __init__(self,stalled=False):
            self.q=start.copy()
            self.command=start.copy()
            self.sent=0
            self.stalled=stalled
        def get_observation(self):
            return {f'{n}.pos':v for n,v in zip(JOINTS,self.q)}
        def send_action(self,action):
            command=np.array([action[f'{n}.pos'] for n in JOINTS])
            assert np.max(np.abs(command-self.command))<=cfg['speed_deg_s']*.05+1e-9
            assert np.max(np.abs(command-self.q))<=t.TRIANGLE_LEAD_DEG+1e-9
            self.command=command.copy()
            if not self.stalled:
                self.q=command.copy()
            self.sent+=1
            return action
    original=t.time
    clock=[0.]
    def sleep(seconds):
        clock[0]+=seconds
    t.time=SimpleNamespace(monotonic=lambda:clock[0],sleep=sleep)
    try:
        robot=Robot()
        final=t.execute_path(robot,points,degrees,cfg,[])
        assert robot.sent>0
        assert np.linalg.norm(fk(to_model(final,cfg))[:3,3]-points[-1])<=t.SETTLE_POSITION_M
        for scenario in ['stale','stalled','unverified']:
            robot=Robot(stalled=scenario=='stalled')
            settings=dict(cfg)
            if scenario=='stale':
                robot.q[0]+=1
            if scenario=='unverified':
                settings['mapping_verified']=False
            try:
                t.execute_path(robot,points,degrees,settings,[])
            except (ValueError,RuntimeError):
                pass
            else:
                raise AssertionError(f'{scenario} was not rejected')
            if scenario!='stalled':
                assert robot.sent==0
    finally:
        t.time=original
    print('PASS: anchored 100 mm closed path, IK limits/continuity, bounded mock execution, stale pose, stall and mapping guards')
    print('No robot was connected; hardware tracking and MuJoCo checks must be run separately.')


if __name__=='__main__':
    main()
