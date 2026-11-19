import mujoco
import numpy as np
from scipy.linalg import expm

np.set_printoptions(precision=4, suppress=True)

MODEL_PATH = r"C:\Koulu\Lerobot setti\model_files\scene.xml"

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
]


model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

data.qpos[:] = 0
mujoco.mj_forward(model, data)

#S values from the calculations
S1 = np.array([0, 0, -1, 0, 0,0])
S2 = np.array([0, 1, 0, -0.062, 0, 0.033])
S3 = np.array([0, 1, 0, -0.178, 0, 0.033])
S4 = np.array([0, 1, 0, -0.178, 0, 0.166])
S5 = np.array([-1, 0, 0, 0, -0.178, 0])

S_list = np.array([S1, S2, S3, S4, S5])


def screw_matrix(S):
    wx, wy, wz, vx, vy, vz = S

    return np.array([
        [0, -wz, wy, vx],
        [wz, 0, -wx, vy],
        [-wy, wx, 0, vz],
        [0, 0, 0, 0]
    ])




#uses the values from the measurements
M = np.array([
    [1, 0, 0, 0.336],
    [0, 1, 0, 0],
    [0, 0, 1, 0.178],
    [0, 0, 0, 1]
])


def forward_kinematics(q):
    """
    Calculates the end-effector transformation using PoE.

    Parameters
    ----------
    q : array_like
        Five joint angles in radians.

    Returns
    -------
    T : ndarray, shape (4, 4)
        End-effector homogeneous transformation matrix.
    """

    q = np.asarray(q, dtype=float)

    if q.shape != (5,):
        raise ValueError("Expected five joint angles")

    T = np.eye(4)

    for S, angle in zip(S_list, q):
        T = T @ expm(screw_matrix(S) * angle)

    return T @ M
