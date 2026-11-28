"""Wrist (eye-in-hand) calibration for the fixed top-down grasp orientation.

The object sits at a known flange target T (the arm just placed it there). The arm hovers at
several flange positions F_i (same orientation) and the wrist RGB-D camera measures the object
centre c_i (rgbd_locate estimator, colour frame, m). For a fixed orientation the relation is affine:
    T - F_i = A @ c_i + b        (A ~ rotation, b ~ camera offset incl. finger offset)
so later, from any hover F with a wrist measurement c, the grasp target is F + A @ c + b (adapter/wrist_locate.py).

    python3 wrist_topdown.py collect ARM TX TY [--tz Z] [--z 0.24,0.28] [--d 0.03] [--object orange]
    python3 wrist_topdown.py solve ARM          # writes $PIPER_CALIB_DIR/T_wrist_ARM.json
"""
import argparse, json
import numpy as np

import calib_common as K

WRIST = K.C.cameras()[1]
RPY = K.C.load()['grasp_rpy']


def collect(a):
    zs = [float(z) for z in a.z.split(',')]
    offs = [(0, 0), (a.d, 0), (-a.d, 0), (0, a.d), (0, -a.d), (a.d, a.d), (-a.d, -a.d)]
    out = a.out or K.cal('wrist_%s.jsonl' % a.arm)
    n = 0
    for z in zs:
        for dx, dy in (offs if z == zs[0] else offs[:5]):
            F = [a.tx + dx, a.ty + dy, z]
            end = K.goto(a.arm, F[0], F[1], F[2])['end']
            tag = K.snapshot('w%s_%d' % (a.arm[0], n))
            rc, o = K.sh('python3', 'rgbd_locate.py', tag, a.object, '--serial', WRIST[a.arm], check=True)
            loc = json.loads(o.strip().splitlines()[-1] or 'null') or {}
            rec = {'T': [a.tx, a.ty, a.tz], 'F': end[:3], 'rpy': end[3:], 'c': loc.get('xyz_mm'), 'loc': loc, 'tag': tag}
            open(out, 'a').write(json.dumps(rec) + '\n')
            print(json.dumps({'F': [round(v, 4) for v in end[:3]], 'c': loc.get('xyz_mm'), 'n_depth': loc.get('n_depth'), 'score': loc.get('score')}), flush=True)
            n += 1


def fit(C, D):
    """D = s*R@C + b (similarity, Umeyama)."""
    mc, md = C.mean(0), D.mean(0)
    X, Y = C - mc, D - md
    U, S, Vt = np.linalg.svd(Y.T @ X / len(C))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / (X ** 2).sum(1).mean()
    return s, R, md - s * R @ mc


def solve(a):
    S = [json.loads(l) for l in open(a.inp or K.cal('wrist_%s.jsonl' % a.arm))]
    S = [r for r in S if r['c']]
    C = np.array([r['c'] for r in S]) / 1000.0
    D = np.array([np.subtract(r['T'], r['F']) for r in S])
    s, R, b = fit(C, D)
    res = np.linalg.norm(s * C @ R.T + b - D, axis=1) * 1000
    loo, loo_xy = [], []
    for i in range(len(S)):
        m = np.arange(len(S)) != i
        si, Ri, bi = fit(C[m], D[m])
        e = si * Ri @ C[i] + bi - D[i]
        loo.append(np.linalg.norm(e) * 1000)
        loo_xy.append(np.linalg.norm(e[:2]) * 1000)
    print('n', len(S), 'scale %.3f' % s)
    print('fit 3d mm', np.round(res, 1).tolist())
    print('loo 3d mm', np.round(loo, 1).tolist(), 'mean %.1f' % np.mean(loo))
    print('loo xy mm', np.round(loo_xy, 1).tolist(), 'mean %.1f max %.1f' % (np.mean(loo_xy), max(loo_xy)))
    print('camera axis in base (R@[0,0,1])', np.round(R[:, 2], 3).tolist(), ' b', np.round(b, 4).tolist())
    json.dump({'arm': a.arm, 'serial': WRIST[a.arm], 'rpy': RPY[a.arm], 'scale': s, 'R': R.tolist(), 'b': b.tolist(),
               'model': 'target = F + scale*R@c_m + b  (F flange at hover, same top-down rpy; c wrist colour frame, rgbd_locate radius 27, m)',
               'n': len(S), 'loo_xy_mean_mm': round(float(np.mean(loo_xy)), 1), 'loo_xy_max_mm': round(float(max(loo_xy)), 1)},
              open(K.cal('T_wrist_%s.json' % a.arm), 'w'), indent=1)


ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=('collect', 'solve')); ap.add_argument('arm', choices=('left', 'right'))
ap.add_argument('tx', type=float, nargs='?'); ap.add_argument('ty', type=float, nargs='?')
ap.add_argument('--tz', type=float, default=None, help='flange z of the placed object (default: grasp_z of the config)')
ap.add_argument('--z', default='0.24,0.28')
ap.add_argument('--d', type=float, default=0.03)
ap.add_argument('--object', default='orange')
ap.add_argument('--out'); ap.add_argument('--in', dest='inp')
a = ap.parse_args()
if a.cmd == 'collect':
    a.tz = a.tz if a.tz is not None else K.C.load()['grasp_z'][a.arm]
    collect(a)
else:
    solve(a)
