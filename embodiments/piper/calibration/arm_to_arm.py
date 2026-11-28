"""Transform between the two arm bases, from the two head-camera hand-eye results (no parallel-arm assumption).

    python3 arm_to_arm.py          # reads $PIPER_CALIB_DIR/he_left.json and he_right.json
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation as Ro

import calib_common as K

L = np.array(json.load(open(K.cal('he_left.json')))['T_base_head'])
R = np.array(json.load(open(K.cal('he_right.json')))['T_base_head'])
T_L_R = L @ np.linalg.inv(R)          # right base -> left base
print('right base origin in left frame', np.round(T_L_R[:3, 3], 4).tolist())
print('rotation right->left (deg, xyz)', np.round(Ro.from_matrix(T_L_R[:3, :3]).as_euler('xyz', degrees=True), 2).tolist())
