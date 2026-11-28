"""Client of the SAM3 text-prompt segmentation server (perception/sam3_srv.py, /seg API).

The planner names objects in natural language (grasp(object="pink block")); SAM3 turns a name into masks on the
full-resolution colour image, which are then lifted to 3-D with the aligned depth.

    POST /seg {"image_b64": jpg base64, "prompts": [..], "top_k": 3, "min_score": 0.1}
      -> {"results": {prompt: [{"score", "box": [x0, y0, x1, y1], "mask": png base64}]}}

Server address: $SAM3_URL (default http://127.0.0.1:8134).
"""
from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request

import numpy as np

DEFAULT_URL = os.environ.get('SAM3_URL', 'http://127.0.0.1:8134')

#: object name -> SAM3 prompt: word splits and synonyms only. Appearance (colour, shape) is never guessed here; the
#: planner supplies it through locate(descriptions={...}) because it sees the images.
PHRASE = {
    'toycar': 'toy car',
    'skillet': 'frying pan',
}

#: upload encoding: JPEG q92 is several times smaller than PNG and segments as well
UPLOAD_FORMAT = 'JPEG'
UPLOAD_QUALITY = 92


class Sam3Error(RuntimeError):
    pass


def to_prompt(name):
    """object name -> SAM3 prompt (underscores to spaces, then the PHRASE table)."""
    k = str(name).strip().lower().replace('_', ' ')
    return PHRASE.get(k, k)


def _img_b64(rgb, fmt=None, quality=None):
    from PIL import Image
    fmt = fmt or UPLOAD_FORMAT
    buf = io.BytesIO()
    im = Image.fromarray(np.asarray(rgb)).convert('RGB')
    if fmt.upper() == 'JPEG':
        im.save(buf, format='JPEG', quality=int(quality or UPLOAD_QUALITY))
    else:
        im.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def _decode_mask(b64, shape):
    from PIL import Image
    m = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))))
    if m.ndim == 3:
        m = m[..., 0]
    m = m > 127
    if m.shape != tuple(shape):
        raise Sam3Error('mask shape %s does not match the image %s' % (m.shape, tuple(shape)))
    return m


def health(url=DEFAULT_URL, timeout=5):
    try:
        with urllib.request.urlopen(url.rstrip('/') + '/health', timeout=timeout) as r:
            return json.load(r).get('ok') is True
    except Exception:                                        # noqa: BLE001
        return False


def segment(rgb, names, url=DEFAULT_URL, top_k=3, min_score=0.1, timeout=120, fmt=None, quality=None):
    """Text-prompt segmentation of one full-resolution RGB image.

    Returns {name: [{'score', 'box' (x0, y0, x1, y1), 'mask' (H, W bool), 'prompt'}]}, candidates sorted by score.
    A name that is not found maps to an empty list (no exception: "not seen" is a normal tool result)."""
    rgb = np.asarray(rgb)
    names = [names] if isinstance(names, str) else list(names)
    prompts = [to_prompt(n) for n in names]
    payload = {'image_b64': _img_b64(rgb, fmt, quality), 'prompts': prompts,
               'top_k': int(top_k), 'min_score': float(min_score)}
    req = urllib.request.Request(url.rstrip('/') + '/seg', json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json'})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise Sam3Error('HTTP %s: %s' % (e.code, e.read()[:400].decode('utf-8', 'replace')))
    except urllib.error.URLError as e:
        raise Sam3Error('cannot reach SAM3 at %s: %s' % (url, e.reason))
    res = r.get('results') or {}
    out = {}
    for name, prompt in zip(names, prompts):
        hits = []
        for h in (res.get(prompt) or []):
            hits.append({'score': float(h['score']),
                         'box': [float(v) for v in h['box']],
                         'mask': _decode_mask(h['mask'], rgb.shape[:2]),
                         'prompt': prompt})
        hits.sort(key=lambda x: -x['score'])
        out[name] = hits
    return out
