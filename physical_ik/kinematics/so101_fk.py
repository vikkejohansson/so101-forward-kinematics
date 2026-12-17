"""SO-101 space-frame PoE, derived from the bundled MJCF (NumPy only)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parent
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']

def skew(w):
    x, y, z = w
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])

def fixed(element):
    """MJCF local-to-parent transform; quaternions are scalar-first."""
    if any(k in element.attrib for k in ['euler', 'axisangle', 'xyaxes', 'zaxis']):
        raise ValueError('This extractor supports pos/quat frames only')
    q = np.fromstring(element.get('quat', '1 0 0 0'), sep=' ')
    q /= np.linalg.norm(q)
    w, x, y, z = q
    T = np.eye(4)
    T[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    T[:3, 3] = np.fromstring(element.get('pos', '0 0 0'), sep=' ')
    return T

def parameters(xml=ROOT / 'model' / 'so101_new_calib.xml'):
    root = ET.parse(xml).getroot()
    if root.find('compiler').get('angle') != 'radian':
        raise ValueError('Expected radian MJCF')
    body = root.find("worldbody/body[@name='base']")
    base = fixed(body) @ fixed(body.find("site[@name='baseframe']"))
    T = fixed(body)
    screws, rows = [], []
    for name in JOINTS:
        matches = [b for b in body.findall('body') if b.find(f"joint[@name='{name}']") is not None]
        if len(matches) != 1:
            raise ValueError(f'Unexpected chain for {name}')
        body = matches[0]
        joint = body.find(f"joint[@name='{name}']")
        if joint.get('type') != 'hinge' or float(joint.get('ref', '0')) != 0:
            raise ValueError('Expected zero-reference hinge')
        T = T @ fixed(body)
        B = np.linalg.solve(base, T)
        axis = np.fromstring(joint.get('axis', '0 0 1'), sep=' ')
        axis /= np.linalg.norm(axis)
        omega = B[:3, :3] @ axis
        point = B[:3, 3] + B[:3, :3] @ np.fromstring(joint.get('pos', '0 0 0'), sep=' ')
        screws.append(np.r_[omega, -np.cross(omega, point)])
        rows.append(dict(joint=name, body=body.get('name'), pos=body.get('pos'),
                         quat=body.get('quat', '1 0 0 0'), range=joint.get('range'),
                         axis_point_m=point.tolist(), omega=omega.tolist()))
    site = body.find("site[@name='gripperframe']")
    M = np.linalg.solve(base, T @ fixed(site))
    return np.array(screws).T, M, rows, dict(site.attrib)

def exp_revolute(S, theta):
    omega, v = S[:3], S[3:]
    W = skew(omega)
    R = np.eye(3) + np.sin(theta)*W + (1-np.cos(theta))*(W@W)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (np.eye(3)*theta + (1-np.cos(theta))*W + (theta-np.sin(theta))*(W@W)) @ v
    return T

def fk(q, xml=ROOT / 'model' / 'so101_new_calib.xml'):
    """Return T_base_gripperframe for five model joint angles in radians."""
    q = np.asarray(q, dtype=float)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError('Expected five finite joint angles in radians')
    S, M, _, _ = parameters(xml)
    T = np.eye(4)
    for i, angle in enumerate(q):
        T = T @ exp_revolute(S[:, i], angle)
    return T @ M

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q', nargs=5, type=float, default=[0., 0., 0., 0., 0.],
                        metavar=('PAN', 'LIFT', 'ELBOW', 'FLEX', 'ROLL'),
                        help='Joint angles in radians, or degrees with --degrees')
    parser.add_argument('--degrees', action='store_true')
    parser.add_argument('--xml', type=Path, default=ROOT / 'model' / 'so101_new_calib.xml')
    args = parser.parse_args()
    q = np.deg2rad(args.q) if args.degrees else np.asarray(args.q)
    T = fk(q, args.xml)
    np.set_printoptions(precision=10, suppress=True)
    print('Joint order:', ', '.join(JOINTS))
    print('Angles (rad):', q)
    print('Position relative to base (m):\n', T[:3, 3])
    print('Orientation relative to base (rotation matrix):\n', T[:3, :3])
    print('T_base_gripperframe:\n', T)
