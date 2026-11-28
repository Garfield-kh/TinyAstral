"""Locate a named object in an RGB-D snapshot: SAM3 mask on colour -> 3-D in the colour camera frame.

Depth (depth camera frame) is back-projected, moved into the colour frame with the factory depth->colour
extrinsic, and projected into the colour image; the depth points that land inside the SAM3 mask give the object's
visible surface. The centre estimate pushes the surface median back along the viewing ray by --radius-mm (half the
object's thickness).

    python3 rgbd_locate.py SNAPDIR OBJECT [--serial S] [--radius-mm 27]
SNAPDIR holds S.jpg (colour), S.raw + S.json (depth), S.param.json (intrinsics and depth->colour extrinsic).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import sam3_client as sam3  # noqa: E402


def load(snap, s):
    rgb = np.asarray(Image.open(os.path.join(snap, s + '.jpg')).convert('RGB'))
    m = json.load(open(os.path.join(snap, s + '.json')))
    dep = np.fromfile(os.path.join(snap, s + '.raw'), np.uint16).reshape(m['h'], m['w']).astype(np.float32) * m['scale']
    par = json.load(open(os.path.join(snap, s + '.param.json')))
    return rgb, dep, par


def depth_in_color(dep, par):
    """Return (uv in colour pixels Nx2, xyz in colour frame Nx3 mm) for valid depth pixels."""
    di, ci = par['depth'], par['rgb']
    v, u = np.nonzero(dep > 0)
    z = dep[v, u]
    P = np.stack([(u - di['cx']) * z / di['fx'], (v - di['cy']) * z / di['fy'], z], 1)
    R = np.asarray(par['d2c_rot'], float).reshape(3, 3)
    t = np.asarray(par['d2c_trans_mm'], float)
    Q = P @ R.T + t
    uv = np.stack([ci['fx'] * Q[:, 0] / Q[:, 2] + ci['cx'], ci['fy'] * Q[:, 1] / Q[:, 2] + ci['cy']], 1)
    return uv, Q


def locate(rgb, dep, par, name, radius_mm=27.0, sam_url=None):
    res = sam3.segment(rgb, [name], url=sam_url or sam3.DEFAULT_URL)
    cands = res.get(name) or []
    if not cands:
        return None
    c = cands[0]
    mask = c['mask']
    uv, Q = depth_in_color(dep, par)
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < mask.shape[1]) & (vi >= 0) & (vi < mask.shape[0])
    sel = np.zeros(len(Q), bool)
    sel[ok] = mask[vi[ok], ui[ok]]
    if sel.sum() < 30:
        return {'score': float(c['score']), 'box': [float(x) for x in c['box']], 'n_depth': int(sel.sum()), 'xyz_mm': None}
    S = Q[sel]
    # keep the nearer surface (reject background leaking through mask edges)
    zmed = np.median(S[:, 2])
    S = S[np.abs(S[:, 2] - zmed) < 60]
    surf = np.median(S, 0)
    ray = surf / np.linalg.norm(surf)
    centre = surf + radius_mm * ray
    return {'score': round(float(c['score']), 3), 'box': [round(float(x), 1) for x in c['box']],
            'n_depth': int(len(S)), 'surface_mm': [round(float(x), 1) for x in surf],
            'xyz_mm': [round(float(x), 1) for x in centre]}


if __name__ == '__main__':
    import piper_config as C
    ap = argparse.ArgumentParser()
    ap.add_argument('snap')
    ap.add_argument('object')
    ap.add_argument('--serial', default=None, help='camera serial (default: the head camera of the config)')
    ap.add_argument('--radius-mm', type=float, default=27.0)
    a = ap.parse_args()
    rgb, dep, par = load(a.snap, a.serial or C.cameras()[0])
    print(json.dumps(locate(rgb, dep, par, a.object, a.radius_mm)))
