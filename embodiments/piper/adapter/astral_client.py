"""Planner requests and reply parsing for the Piper episode loop, in the format of the bimanual harness H*.

* SYSTEM is the bimanual H* system prompt, read from harness/bimanual/planner.py (the module-level `SYSTEM = ...`
  literal plus every `SYSTEM += ...` literal, in file order) without importing the simulator stack; it is checked
  against its length and md5 prefix.
* No `tools` / `tool_choice` field: the tool list is the system prompt itself.
* Assistant turns in the history carry only the call: the reasoning before `</think>` is stripped.
* Only the latest KEEP_IMG_TURNS user turns keep their images; older user turns keep the three camera labels.
* User content: "head camera:", image, "left wrist camera:", image, "right wrist camera:", image, then the text.
* Images: 320x240 JPEG (quality 85), resized from the full camera frame without cropping.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PLANNER = os.path.join(REPO, 'harness', 'bimanual', 'planner.py')

KEEP_IMG_TURNS = 2
CAMERA_LABELS = ('head camera:', 'left wrist camera:', 'right wrist camera:')
IMG_WH = (320, 240)
IMG_JPEG_QUALITY = 85
SYSTEM_LEN = 12075
SYSTEM_MD5_8 = 'b2ef1070'


def load_system(path=PLANNER, verify=True):
    """The bimanual H* SYSTEM prompt (12075 characters, md5 prefix b2ef1070)."""
    tree = ast.parse(open(path, encoding='utf-8').read())
    s = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'SYSTEM' for t in n.targets):
            s = ast.literal_eval(n.value)
        elif isinstance(n, ast.AugAssign) and getattr(n.target, 'id', None) == 'SYSTEM' and isinstance(n.op, ast.Add):
            s += ast.literal_eval(n.value)
    if verify:
        md5 = hashlib.md5((s or '').encode()).hexdigest()[:8]
        if s is None or len(s) != SYSTEM_LEN or md5 != SYSTEM_MD5_8:
            raise ValueError('SYSTEM check failed: len=%s md5=%s, expected len=%d md5=%s'
                             % (None if s is None else len(s), md5, SYSTEM_LEN, SYSTEM_MD5_8))
    return s


def to_jpeg_b64(rgb, wh=IMG_WH, quality=IMG_JPEG_QUALITY):
    """RGB array -> data:image/jpeg;base64,... at the planner's image size."""
    from PIL import Image
    im = Image.fromarray(np.asarray(rgb)).convert('RGB')
    if (im.width, im.height) != tuple(wh):
        im = im.resize(tuple(wh), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format='JPEG', quality=quality)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


def body_first_turn(task, objects, arms, task_note=None, calls_used=0, cap=30):
    """text of the first user turn."""
    t = 'Task: %s\n' % task
    if task_note:
        t += 'Task note (from earlier practice on this task):\n%s\n' % task_note.rstrip('\n')
    t += 'Objects in the scene: %s\n' % ', '.join(objects)
    return t + arms + '\nCalls used: %d/%d.' % (calls_used, cap)


def user_turn(body, images=None):
    """one user turn: three camera labels, each followed by its image (head, left wrist, right wrist), then the text."""
    blocks = []
    for i, label in enumerate(CAMERA_LABELS):
        blocks.append({'type': 'text', 'text': label})
        if images is not None:
            blocks.append({'type': 'image_url', 'image_url': {'url': images[i]}})
    blocks.append({'type': 'text', 'text': body})
    return {'role': 'user', 'content': blocks}


def strip_think(text):
    """the part of a reply after </think> (replies have no opening <think> tag: the chat template emits it)."""
    t = text or ''
    return t.split('</think>')[-1].lstrip('\n') if '</think>' in t else t


def append_assistant(msgs, raw_text):
    msgs.append({'role': 'assistant', 'content': strip_think(raw_text)})
    return msgs


def drop_old_images(msgs, keep=KEEP_IMG_TURNS):
    """copy of msgs in which only the last `keep` user turns keep their images."""
    idx = [i for i, m in enumerate(msgs) if m.get('role') == 'user']
    keep_set = set(idx[-keep:]) if keep > 0 else set()
    out = []
    for i, m in enumerate(msgs):
        if m.get('role') != 'user' or i in keep_set or not isinstance(m.get('content'), list):
            out.append(m)
            continue
        out.append({'role': 'user', 'content': [b for b in m['content'] if b.get('type') == 'text']})
    return out


def build_body(msgs, model='qwen', temperature=0.0, max_tokens=4096, enable_thinking=True,
               keep_img_turns=KEEP_IMG_TURNS):
    return {'model': model,
            'messages': drop_old_images(msgs, keep_img_turns),
            'temperature': float(temperature),
            'max_tokens': int(max_tokens),
            'chat_template_kwargs': {'enable_thinking': bool(enable_thinking)}}


class AstralError(RuntimeError):
    pass


def chat(msgs, url='http://127.0.0.1:8000/v1', model='qwen', attempt=0, timeout=600, **kw):
    """POST /chat/completions; returns (reply text, response JSON). A retry (attempt > 0) samples at 0.6."""
    body = build_body(msgs, model=model, temperature=0.0 if attempt == 0 else 0.6, **kw)
    req = urllib.request.Request(url.rstrip('/') + '/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', 'Authorization': 'Bearer EMPTY'})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise AstralError('HTTP %s: %s' % (e.code, e.read()[:500].decode('utf-8', 'replace')))
    except urllib.error.URLError as e:
        raise AstralError('cannot reach the planner at %s: %s' % (url, e.reason))
    msg = r['choices'][0]['message']
    return (msg.get('content') or ''), r


_RE_THINK = re.compile(r'<think>(.*?)</think>', re.S)
_RE_CALL = re.compile(r'<tool_call>(.*?)</tool_call>', re.S)


def parse(text, message=None):
    """(think, name, arguments) of one reply.

    Reasoning: a paired <think>...</think>, else everything before </think>, else message.reasoning_content.
    Call: the first <tool_call>...</tool_call>, else the outermost braces of the text after the reasoning."""
    t = text or ''
    think = ''
    m = _RE_THINK.search(t)
    if m:
        think = m.group(1).strip()
    elif '</think>' in t:
        think = t.split('</think>')[0].strip()
    elif message is not None:
        think = (message.get('reasoning_content') or '').strip()
    rest = t.split('</think>')[-1] if '</think>' in t else _RE_THINK.sub('', t)
    m = _RE_CALL.search(rest) or _RE_CALL.search(t)
    if m:
        payload = m.group(1)
    else:
        i, j = rest.find('{'), rest.rfind('}')
        if i < 0 or j <= i:
            raise AstralError('no <tool_call> and no braces in the reply: %r' % t[:300])
        payload = rest[i:j + 1]
    try:
        v, _ = json.JSONDecoder().raw_decode(payload.strip())
    except ValueError as e:
        raise AstralError('cannot decode the JSON in <tool_call> (%s): %r' % (e, payload[:300]))
    if not isinstance(v, dict) or 'name' not in v:
        raise AstralError('call without a name field: %r' % (v,))
    return think, str(v['name']), (v.get('arguments') or {})
