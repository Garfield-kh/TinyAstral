"""Piper dual-arm geometry: head camera -> each arm's flange-target frame -> TinyAstral table frame.

Frames
------
* cam   : head camera colour frame, metres (rgbd_locate xyz_mm / 1000).
* arm   : each arm's own base frame, "flange target" units = the flange pose goto.py
          must reach to grip that point with the fixed top-down orientation
          (calibration fits cam -> flange-at-grasp, so the finger offset is inside).
          +x forward (toward the wall), +y robot's left, +z up.
* table : TinyAstral / RoboTwin table frame, cm. +x = robot's right, +y = away from the
          robot, z = height above the table. Two-arm base line at y = -42 cm and the
          arms' midpoint at x = 0, exactly like the simulator (sim span 60.3 cm, ours ~60.7 cm).

Arm names: Piper "left" is the arm on the robot's own left = left side of the head image
(checked by projecting both bases into the head camera). TinyAstral's "left" is also the
robot's own left, so the mapping is the identity.

Machine-specific numbers (safety boxes, grasp heights and orientations, table plane, gripper range) come from the
Piper config (piper_config.py); the camera-to-arm transforms from $PIPER_CALIB_DIR/T_top2{left,right}.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import piper_config as C  # noqa: E402

_CFG = C.load()
CAL = C.calib_dir()

#: model arm name -> our arm name (identity, see module doc)
MODEL_TO_OURS = {'left': 'left', 'right': 'right'}
OURS_TO_MODEL = {v: k for k, v in MODEL_TO_OURS.items()}

#: right-arm point = left-arm point + this (m), from two right-arm grasp samples.
#: Only used while T_top2right.json does not exist.
RIGHT_FROM_LEFT = np.array(_CFG['right_from_left'], float)

#: table plane in LEFT flange-target units: z = a*x + b*y + c (calibration/fit_table.py)
TABLE_L = tuple(_CFG['table_plane'])

SIM_BASE_Y_CM = -42.0

#: per-arm safety room (each arm's own frame); robot_side/piper_cart.py enforces the same box
SAFETY = {a: {k: tuple(v) for k, v in box.items()} for a, box in _CFG['safety'].items()}
#: calibrated top-down grasp height for an orange-sized object (m, own frame)
GRASP_Z = dict(_CFG['grasp_z'])
GRASP_RPY = dict(_CFG['grasp_rpy'])
Z_SAFE = _CFG['z_safe']
#: max gripper reading (m) when fully open (the two grippers of one robot can differ)
GRIP_MAX = dict(_CFG['grip_max'])


def _load(name):
    p = os.path.join(CAL, name)
    if not os.path.exists(p):
        return None
    T = json.load(open(p))
    return np.asarray(T['R'], float), np.asarray(T['t'], float), float(T.get('scale', 1.0))


class Geom:
    def __init__(self):
        self.TL = _load('T_top2left.json')
        if self.TL is None:
            raise SystemExit('%s missing (run the calibration or set PIPER_CALIB_DIR)' % os.path.join(CAL, 'T_top2left.json'))
        self.TR = _load('T_top2right.json')      # preferred once the right calibration exists
        self.right_source = 'T_top2right.json' if self.TR else 'left + offset %s' % RIGHT_FROM_LEFT.tolist()
        mid_y = -RIGHT_FROM_LEFT[1] / 2.0          # arms' midpoint in the left frame
        self.mid_y = mid_y

    # ---- cam <-> arm frames ----
    def cam_to_arm(self, arm, c):
        c = np.asarray(c, float)
        if arm == 'right' and self.TR is not None:
            R, t, s = self.TR
            return s * (c @ R.T) + t
        R, t, s = self.TL
        p = s * (c @ R.T) + t
        return p + RIGHT_FROM_LEFT if arm == 'right' else p

    def arm_to_left(self, arm, p):
        """a point in `arm`'s frame -> left frame (the frame the table frame is built on)."""
        p = np.asarray(p, float)
        if arm == 'left':
            return p
        if self.TR is not None:                   # go through the camera
            R, t, s = self.TR
            c = ((p - t) / s) @ R
            return self.cam_to_arm('left', c)
        return p - RIGHT_FROM_LEFT

    def left_to_arm(self, arm, p):
        p = np.asarray(p, float)
        if arm == 'left':
            return p
        if self.TR is not None:
            R, t, s = self.TL
            c = ((p - t) / s) @ R
            return self.cam_to_arm('right', c)
        return p + RIGHT_FROM_LEFT

    # ---- left frame <-> table cm ----
    @staticmethod
    def table_z_left(x, y):
        a, b, c = TABLE_L
        return a * x + b * y + c

    def left_to_cm(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        X = -(p[:, 1] - self.mid_y) * 100.0
        Y = p[:, 0] * 100.0 + SIM_BASE_Y_CM
        Z = (p[:, 2] - self.table_z_left(p[:, 0], p[:, 1])) * 100.0
        out = np.stack([X, Y, Z], 1)
        return out[0] if np.asarray(p).shape[0] == 1 else out

    def cm_to_left(self, q):
        X, Y, Z = map(float, q)
        y = -X / 100.0 + self.mid_y
        x = (Y - SIM_BASE_Y_CM) / 100.0
        return np.array([x, y, self.table_z_left(x, y) + Z / 100.0])

    # ---- reach ----
    @staticmethod
    def in_safety(arm, p, margin=0.0):
        L = SAFETY[arm]
        bad = []
        for i, k in enumerate('xyz'):
            lo, hi = L[k]
            if not (lo + margin <= p[i] <= hi - margin):
                bad.append('%s=%.3f outside [%.3f, %.3f]' % (k, p[i], lo, hi))
        return bad

    def shared_zone_cm(self):
        """bounding box (table cm) of the points both arms can reach at grasp height; None if empty."""
        pts = []
        for X in np.arange(-40, 40.1, 0.5):
            for Y in np.arange(-40, 20.1, 1.0):
                L = self.cm_to_left([X, Y, 0.0])
                if len(self.reachable_arms(L[:2])) == 2:
                    pts.append((X, Y))
        if not pts:
            return None
        a = np.array(pts)
        return [float(a[:, 0].min()), float(a[:, 0].max()), float(a[:, 1].min()), float(a[:, 1].max())]

    def reachable_arms(self, p_left_xy):
        """which arms can reach this table point (xy only, at grasp height)."""
        out = []
        for arm in ('left', 'right'):
            p = self.left_to_arm(arm, [p_left_xy[0], p_left_xy[1], 0.0])
            p[2] = GRASP_Z[arm]
            if not self.in_safety(arm, p):
                out.append(arm)
        return out
