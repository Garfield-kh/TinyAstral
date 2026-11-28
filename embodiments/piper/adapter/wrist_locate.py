"""wrist_locate.py ARM OBJECT [--near X,Y] : from the current hover pose, predict the grasp target of OBJECT with the wrist camera.

With --near (arm frame, m) every SAM3 candidate is measured and the one whose target is closest to X,Y wins
(two identical objects can both be in the wrist view); otherwise the highest-scoring candidate is used.
Uses the wrist calibration $PIPER_CALIB_DIR/T_wrist_ARM.json (calibration/wrist_topdown.py); refuses depth older
than 2 s. Prints one JSON line {"ok", "target" (arm frame, m), ...}.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import cart  # noqa: E402
import piper_config as C  # noqa: E402
import rgbd_locate as RL  # noqa: E402
import sam3_client as sam3  # noqa: E402
import transport  # noqa: E402
try:
    import sam_log  # noqa: E402  (runtime SAM3 log; active only when SAM_LOG_DIR is set)
except Exception:  # noqa: BLE001
    sam_log = None
ap = argparse.ArgumentParser()
ap.add_argument('arm')
ap.add_argument('object')
ap.add_argument('--near')
a = ap.parse_args()
T = json.load(open(os.path.join(C.calib_dir(), 'T_wrist_%s.json' % a.arm)))
SERIAL = C.cameras()[1][a.arm]
F = cart.cart_json(['--dry'], a.arm)['end']
tag = os.path.join(C.work_dir(), 'wl_%s' % a.arm)
shutil.rmtree(tag, ignore_errors=True)
transport.snapshot(tag, clock='before')
rgb, dep, par = RL.load(tag, SERIAL)
meta = json.load(open(os.path.join(tag, SERIAL + '.json')))
nf = os.path.join(tag, 'now_ms')
if os.path.exists(nf) and int(open(nf).read()) - int(meta['stamp_ms']) > 2000:
    print(json.dumps({'ok': False, 'why': 'wrist depth stale %d ms' % (int(open(nf).read()) - int(meta['stamp_ms']))}))
    sys.exit(1)
cands = sam3.segment(rgb, [a.object]).get(a.object) or []
cam = a.arm + '_wrist'
sam_id = sam_log.log_call(cam, SERIAL, a.object, cands, os.path.join(tag, SERIAL + '.jpg'), copy_image=True) if sam_log else None
uv, Q = RL.depth_in_color(dep, par)
ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
ok = (ui >= 0) & (ui < rgb.shape[1]) & (vi >= 0) & (vi < rgb.shape[0])
best = None
for ci, c in enumerate(cands[:6]):
    sel = np.zeros(len(Q), bool)
    sel[ok] = c['mask'][vi[ok], ui[ok]]
    if sel.sum() < 30:
        continue
    S = Q[sel]
    S = S[np.abs(S[:, 2] - np.median(S[:, 2])) < 60]
    surf = np.median(S, 0)
    cen = (surf + 27.0 * surf / np.linalg.norm(surf)) / 1000.0
    tgt = np.array(F[:3]) + T['scale'] * np.array(T['R']) @ cen + np.array(T['b'])
    key = -float(c['score']) if not a.near else float(np.hypot(*(tgt[:2] - np.array(list(map(float, a.near.split(',')))))))
    if best is None or key < best[0]:
        best = (key, tgt, float(c['score']), int(len(S)), ci)
if sam_log:
    sam_log.log_pick(cam, SERIAL, a.object, sam_id, best[4] if best else None, best[2] if best else None,
                     ('nearest to --near %s' % a.near) if a.near else 'top score')
if best is None:
    print(json.dumps({'ok': False, 'F': F[:3], 'n_cands': len(cands)}))
    sys.exit(1)
print(json.dumps({'ok': True, 'F': F[:3], 'target': [round(float(v), 4) for v in best[1]], 'score': round(best[2], 3),
                  'n_depth': best[3], 'n_cands': len(cands)}))
