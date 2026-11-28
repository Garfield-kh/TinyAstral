"""Shared helpers of the calibration scripts: paths, robot calls through the adapter, the ChArUco board."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), 'adapter')
sys.path[:0] = [ADAPTER, os.path.dirname(HERE)]
import piper_config as C  # noqa: E402

#: the printed board (make_board.py): 8 x 5 squares of 30 mm, 22 mm markers, DICT_5X5_100
BOARD_SQUARES = (8, 5)
BOARD_SQUARE_M = 0.030
BOARD_MARKER_M = 0.022


def board():
    import cv2
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    return d, cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_M, BOARD_MARKER_M, d)


def cal(name):
    d = C.calib_dir()
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def sh(*a, env=None, check=False):
    """run a command in the adapter directory; returns (returncode, stdout + stderr)."""
    r = subprocess.run(list(a), capture_output=True, text=True, cwd=ADAPTER, env=dict(os.environ, **(env or {})))
    if check and r.returncode:
        raise SystemExit('FAILED %s\n%s%s' % (a, r.stdout[-500:], r.stderr[-500:]))
    return r.returncode, r.stdout + r.stderr


def goto(arm, x, y, z, grip=None, rpy=None, check=True):
    """adapter/goto.py for `arm`; returns its JSON line (or None when check=False and the move failed)."""
    a = ['python3', 'goto.py', '%.4f' % x, '%.4f' % y, '%.4f' % z] + (['--grip', str(grip)] if grip is not None else [])
    rc, o = sh(*a, env={'PIPER_ARM': arm, 'GRASP_RPY': rpy or C.load()['grasp_rpy'][arm]}, check=check)
    if rc:
        return None
    return json.loads(o.strip().splitlines()[-1])


def cart_dry(arm):
    import cart
    r = cart.cart_json(['--dry'], arm)
    if r is None:
        raise RuntimeError('cart --dry failed for %s' % arm)
    return r


def snapshot(tag, clock='before'):
    """snapshot of the three cameras into $PIPER_CALIB_DIR/snaps/<tag>; returns the directory."""
    import transport
    d = os.path.join(cal('snaps'), tag)
    rc, err = transport.snapshot(d, clock=clock)
    if rc:
        raise SystemExit('snapshot failed: %s' % err[-300:])
    return d
