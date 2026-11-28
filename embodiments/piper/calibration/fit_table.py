"""Refit the table plane (config `table_plane`, left flange-target frame: z = a*x + b*y + c) from a head depth snapshot.

Table points are the depth points within 3 cm of the current plane; three rounds of least squares with 4 mm
outlier rejection. Take the snapshot with both arms at joint zero and a clear table.

    python3 fit_table.py SNAPDIR [--write]       # --write stores the new plane in the config file in use
"""
import argparse, json
import numpy as np

import calib_common as K
import piper_geom as PG
import piper_tools as T

ap = argparse.ArgumentParser(); ap.add_argument('snap'); ap.add_argument('--write', action='store_true')
a = ap.parse_args()
g = PG.Geom(); sc = T.Scene(a.snap, g, take=False)
P = g.cam_to_arm('left', sc.Q)
h = P[:, 2] - g.table_z_left(P[:, 0], P[:, 1])
m = np.abs(h) < 0.03
A = np.c_[P[m, 0], P[m, 1], np.ones(m.sum())]
for _ in range(3):
    c, *_ = np.linalg.lstsq(A, P[m, 2], rcond=None)
    r = P[m, 2] - A @ c; k = np.abs(r) < 0.004; A = A[k]; m = np.where(m)[0][k]; m = np.isin(np.arange(len(P)), m)
rms = np.std(P[m, 2] - np.c_[P[m, 0], P[m, 1], np.ones(m.sum())] @ c) * 1000
print('old table_plane', list(PG.TABLE_L), 'new', np.round(c, 4).tolist(), 'n', int(m.sum()), 'rms mm %.1f' % rms)
for xy in [(0.2, -0.3), (0.2, -0.6), (0.2, 0.0), (0.3, -0.3)]:
    print(xy, 'old %.4f new %.4f' % (g.table_z_left(*xy), c[0] * xy[0] + c[1] * xy[1] + c[2]))
if a.write:
    p = K.C.config_path()
    cfg = json.load(open(p)); cfg['table_plane'] = [round(float(v), 4) for v in c]
    json.dump(cfg, open(p, 'w'), indent=1)
    print('written to', p)
