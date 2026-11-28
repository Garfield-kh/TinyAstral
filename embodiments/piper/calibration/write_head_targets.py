"""Write T_top2ARM.json (head camera -> flange target of each arm) from the hand-eye result and grasp samples.

flange target = R @ cam_m + t, with R, t from he_ARM.json (T_base_head) plus a constant grasp offset: the median
difference between the flange at grasp and the hand-eye prediction over the grasp samples (grasp_samples.py).
The offset carries the finger length and the centre estimate of the head camera.

    python3 write_head_targets.py [left] [right]
"""
import json, sys
import numpy as np

import calib_common as K

for arm in (sys.argv[1:] or ['left', 'right']):
    H = np.array(json.load(open(K.cal('he_%s.json' % arm)))['T_base_head'])
    rows = [json.loads(l) for l in open(K.cal('samples_%s.jsonl' % arm))]
    rows = [r for r in rows if r.get('cam')]
    C = np.array([r['cam'] for r in rows]) / 1000; F = np.array([r['base'] for r in rows])
    P = C @ H[:3, :3].T + H[:3, 3]; off = np.median(F - P, 0)
    res = np.linalg.norm((F - P - off)[:, :2], axis=1) * 1000
    print(arm, 'offset', np.round(off, 4).tolist(), 'xy residual mm', np.round(res, 1).tolist())
    json.dump({'R': H[:3, :3].tolist(), 't': (H[:3, 3] + off).tolist(), 'scale': 1.0,
               'model': 'base_%s flange target = R@cam_m + t ; R,t from ChArUco hand-eye + grasp offset (median over %d grasp samples)' % (arm, len(rows)),
               'grasp_offset': off.tolist(), 'n_offset': len(rows), 'xy_res_mm': np.round(res, 1).tolist(),
               'source': 'he_%s.json' % arm}, open(K.cal('T_top2%s.json' % arm), 'w'), indent=1)
