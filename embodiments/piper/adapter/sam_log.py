"""Runtime log of every SAM3 call, so replays show the real masks instead of recomputed ones.

Enabled when the env var SAM_LOG_DIR is set (run_episode.py sets it to the run directory; child
processes such as wrist_locate.py inherit it). Each call appends one line to
SAM_LOG_DIR/sam_calls.jsonl and writes the candidate masks to SAM_LOG_DIR/sam/.
Logging must never break a run: every public function swallows its own errors.

Line kinds:
  call : {kind, t_ms, cam, serial, prompt, image, n, cands: [{i, score, box, mask}]}
  pick : {kind, t_ms, cam, serial, prompt, call_id, chosen, score, why}
"""
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

_N = [0]


def _dir():
    return os.environ.get('SAM_LOG_DIR') or None


def log_call(cam, serial, prompt, cands, image_path=None, copy_image=False):
    """Record one SAM3 result. Returns a call id (str) for log_pick, or None if logging is off/failed."""
    d = _dir()
    if not d:
        return None
    try:
        sd = os.path.join(d, 'sam')
        os.makedirs(sd, exist_ok=True)
        t_ms = int(time.time() * 1000)
        cid = '%d_%s_%d' % (t_ms, cam, _N[0])
        _N[0] += 1
        img = image_path
        if copy_image and image_path and os.path.exists(image_path):
            img = os.path.join(sd, cid + '.jpg')
            shutil.copyfile(image_path, img)
        out = []
        for i, c in enumerate(cands or []):
            mp = os.path.join(sd, '%s_m%d.png' % (cid, i))
            Image.fromarray(np.asarray(c['mask']) > 0).convert('1').save(mp, optimize=False)
            out.append({'i': i, 'score': round(float(c.get('score', 0)), 4),
                        'box': [round(float(v), 1) for v in (c.get('box') or [])], 'mask': os.path.relpath(mp, d)})
        rec = {'kind': 'call', 't_ms': t_ms, 'id': cid, 'cam': cam, 'serial': serial, 'prompt': prompt,
               'image': os.path.relpath(img, d) if img and os.path.isabs(img) and img.startswith(d) else img,
               'n': len(out), 'cands': out}
        with open(os.path.join(d, 'sam_calls.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
        return cid
    except Exception:          # noqa: BLE001  logging only
        return None


def log_pick(cam, serial, prompt, call_id, chosen, score=None, why=None):
    """Which candidate of a call the adapter used (chosen=None: none usable)."""
    d = _dir()
    if not d:
        return
    try:
        rec = {'kind': 'pick', 't_ms': int(time.time() * 1000), 'cam': cam, 'serial': serial, 'prompt': prompt,
               'call_id': call_id, 'chosen': chosen, 'score': None if score is None else round(float(score), 4),
               'why': why}
        with open(os.path.join(d, 'sam_calls.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
    except Exception:          # noqa: BLE001
        pass
