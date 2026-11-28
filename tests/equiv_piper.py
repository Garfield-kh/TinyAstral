#!/usr/bin/env python
"""Request and replay checks of the AgileX Piper embodiment (embodiments/piper/), without the robot.

[1] SYSTEM: embodiments/piper/adapter/astral_client.py reads the bimanual H* system prompt from
    harness/bimanual/planner.py; its length and md5 prefix must be 12075 / b2ef1070.
[2] Request format: a fixed three-turn conversation (first turn, two tool results, one reply with reasoning) is built
    with astral_client and serialised exactly as astral_client.chat sends it; the SHA-256 of its text view (base64
    images replaced by a placeholder) must equal REF_TEXT_SHA256, the digest of the same conversation built by the
    request code used on the robot.
[3] Offline replay (--run-dir RUN, a run directory written by run_episode.py with its snapNN snapshots and
    sam_calls.jsonl): a local stub (127.0.0.1, random port) answers POST /chat/completions with the run's recorded
    planner replies in order and POST /seg with the SAM3 masks recorded for the same snapshot; run_episode.py then
    replays the episode in dry mode from the archived snapshots (--replay). Checked: every planner request carries
    the H* SYSTEM prompt and the parsed tool calls equal the recorded ones. Reported per step: whether the result
    equals the recorded result (dry mode simulates the arm, so steps whose outcome depends on motion, the wrist
    camera or a fresh look after moving can differ). With --ref DIR (the --out of an earlier replay, e.g. from
    another tree) the step log and the request text digests must match it exactly.
    PIPER_CONFIG must name the camera serials of the robot that recorded the run, and PIPER_CALIB_DIR its calibration.

  python tests/equiv_piper.py [--run-dir RUN [--task T --objects O --steps N] [--out DIR] [--ref DIR]]
Exit code 0 = every check that was run passed."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PIPER = REPO / "embodiments" / "piper"
sys.path[:0] = [str(PIPER / "adapter"), str(PIPER)]

REF_TEXT_SHA256 = "bfa3eb8a299b9fb0cebbccb4b0b1d98a0a282c6b9cf8bd40ad62aa2ee84ae2b0"
GIVE_UP = '</think>\n\n<tool_call>\n{"name": "give_up", "arguments": {"reason": "replay finished"}}\n</tool_call>'


def noimg(body: bytes) -> bytes:
    return re.sub(rb"data:image/[a-z]+;base64,[A-Za-z0-9+/=]+", b"<IMG>", body)


def check_system():
    import astral_client as AP
    s = AP.load_system(verify=False)
    md5 = hashlib.md5(s.encode()).hexdigest()[:8]
    ok = len(s) == 12075 and md5 == "b2ef1070"
    print(f"[1] SYSTEM len={len(s)} md5={md5}: {'PASS' if ok else 'FAIL'}")
    return ok


def synthetic_body():
    """the fixed conversation of check [2], serialised as astral_client.chat sends it."""
    import astral_client as AP
    imgs = ["data:image/jpeg;base64,SU1HMA==", "data:image/jpeg;base64,SU1HMQ==", "data:image/jpeg;base64,SU1HMg=="]
    arms = ("Arms: left: gripper at [-30.5, -36.9, 5.6] cm, opening 100%, holding nothing; "
            "right: gripper at [30.5, -36.9, 5.6] cm, opening 100%, holding nothing.")
    msgs = [{"role": "system", "content": AP.load_system()}]
    msgs.append(AP.user_turn(AP.body_first_turn("Move both blocks onto the purple plate.",
                                                ["pink block", "green block", "black plate", "purple plate"], arms, cap=20), imgs))
    AP.append_assistant(msgs, 'The blocks are on the right.\n</think>\n\n<tool_call>\n{"name": "grasp", "arguments": '
                              '{"arm": "right", "object": "pink block"}}\n</tool_call>')
    msgs.append(AP.user_turn('Result of grasp: {"right": {"code": "OK"}}\n' + arms + "\nCalls used: 1/20.", imgs))
    AP.append_assistant(msgs, '<tool_call>\n{"name": "home", "arguments": {"arm": "right"}}\n</tool_call>')
    msgs.append(AP.user_turn('Result of home: {"right": {"code": "OK"}}\n' + arms + "\nCalls used: 2/20.", imgs))
    return json.dumps(AP.build_body(msgs, model="qwen", temperature=0.0)).encode()


def check_request():
    h = hashlib.sha256(noimg(synthetic_body())).hexdigest()
    ok = h == REF_TEXT_SHA256
    print(f"[2] request text view sha256 {h[:16]}: {'PASS' if ok else 'FAIL (expected ' + REF_TEXT_SHA256[:16] + ')'}")
    return ok


class Stub:
    """/chat/completions: the recorded replies in order (then give_up); /seg: the recorded SAM3 masks."""

    def __init__(self, run_dir: Path, head_serial: str):
        import numpy as np
        from PIL import Image
        self.np, self.Image = np, Image
        log = json.load(open(run_dir / "log.json"))
        self.replies = [x["raw"] if x.get("raw") is not None else
                        "<tool_call>%s</tool_call>" % json.dumps(x["call"]) for x in log]
        self.bodies = []
        self.run = run_dir
        calls = [json.loads(l) for l in open(run_dir / "sam_calls.jsonl")]
        self.sam = [c for c in calls if c.get("kind") == "call" and c.get("cam") == "head"]
        self.snaps = {}
        for d in sorted(run_dir.glob("snap*")):
            p = d / (head_serial + ".jpg")
            if p.exists():
                self.snaps[d.name] = self._small(Image.open(p))
        self.misses = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.endswith("/chat/completions"):
                    k = len(stub.bodies)
                    stub.bodies.append(body)
                    reply = stub.replies[k] if k < len(stub.replies) else GIVE_UP
                    out = {"choices": [{"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}]}
                else:
                    out = {"results": stub.seg(json.loads(body))}
                b = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def _small(self, im):
        return self.np.asarray(im.convert("L").resize((160, 100)), float)

    def seg(self, req):
        np, Image = self.np, self.Image
        im = self._small(Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))))
        snap = min(self.snaps, key=lambda k: float(np.abs(self.snaps[k] - im).mean()))
        res = {}
        for p in req.get("prompts", []):
            hit = next((c for c in self.sam if c["prompt"] == p and c["image"].replace("\\", "/").split("/")[-2] == snap), None)
            if hit is None:
                self.misses.append((snap, p))
            out = []
            for cd in (hit or {}).get("cands", []):
                m = np.asarray(Image.open(self.run / cd["mask"]).convert("L")) > 0
                buf = io.BytesIO()
                Image.fromarray((m * 255).astype(np.uint8)).save(buf, format="PNG")
                out.append({"score": cd["score"], "box": cd["box"], "mask": base64.b64encode(buf.getvalue()).decode()})
            res[p] = out
        return res


def norm_commands(cmds):
    """commands of one step, independent of where robot_side lives on the robot host."""
    out = []
    for c in cmds:
        if "robot" in c:
            out.append([c["arm"], re.sub(r"^cd [^;]*; ", "", c["robot"])])
        else:
            out.append([c.get("arm"), c.get("env"), c["cmd"]])
    return out


def replay(a):
    import piper_config as C
    run = Path(a.run_dir).resolve()
    task = {}
    if (run / "task.json").exists():
        task = json.load(open(run / "task.json"))
    for k in ("task", "objects", "steps"):
        if getattr(a, k) is None:
            setattr(a, k, task.get(k))
    if not a.task or not a.objects:
        print("[3] --task and --objects are needed (no task.json in the run directory)")
        return False
    out = Path(a.out or tempfile.mkdtemp(prefix="piper_replay_"))
    out.mkdir(parents=True, exist_ok=True)
    stub = Stub(run, C.cameras()[0])
    env = {**os.environ, "SAM3_URL": f"http://127.0.0.1:{stub.port}", "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, str(PIPER / "adapter" / "run_episode.py"), "--task", a.task, "--objects", a.objects,
           "--steps", str(a.steps or 20), "--replay", str(run), "--out", str(out),
           "--url", f"http://127.0.0.1:{stub.port}/v1", "--model", "qwen"]
    with open(out / "replay.out", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(out), timeout=1800)
    stub.srv.shutdown()
    digests = [hashlib.sha256(noimg(b)).hexdigest() for b in stub.bodies]
    json.dump(digests, open(out / "request_text_sha256.json", "w"), indent=1)
    json.dump([hashlib.sha256(b).hexdigest() for b in stub.bodies], open(out / "request_full_sha256.json", "w"), indent=1)
    rec = json.load(open(run / "log.json"))
    new = json.load(open(out / "log.json")) if (out / "log.json").exists() else []
    ok = rc == 0 and len(new) == len(rec)
    print(f"[3] replay rc={rc} steps {len(new)}/{len(rec)} requests={len(stub.bodies)} out={out}")
    sys_ok = all(json.loads(b)["messages"][0]["content"] == __import__("astral_client").load_system() for b in stub.bodies)
    ok &= sys_ok
    print(f"    SYSTEM in every request: {sys_ok}")
    for x, y in zip(new, rec):
        same_call = x["call"] == y["call"]
        ok &= same_call
        print(f"    step {x['step']:2d} {x['call']['name']:9s} call {'=' if same_call else 'DIFFERS'}  "
              f"result {'= recorded' if x['result'] == y['result'] else '!= recorded'}")
    if stub.misses:
        print(f"    SAM3 requests without a recorded answer (answered empty): {sorted(set(stub.misses))}")
    if a.ref:
        ref = Path(a.ref)
        rl = json.load(open(ref / "log.json"))
        rd = json.load(open(ref / "request_text_sha256.json"))
        same = len(rl) == len(new) and all(
            all(p[k] == q[k] for k in ("step", "call", "raw", "think", "result", "arms", "depth_age_ms"))
            and norm_commands(p["commands"]) == norm_commands(q["commands"]) for p, q in zip(new, rl))
        print(f"    vs --ref: step log {'identical' if same else 'DIFFERS'}, request text digests "
              f"{'identical' if rd == digests else 'DIFFER'}")
        ok &= same and rd == digests
    print(f"[3] {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir")
    ap.add_argument("--task")
    ap.add_argument("--objects")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--out")
    ap.add_argument("--ref")
    a = ap.parse_args()
    ok = check_system()
    ok &= check_request()
    if a.run_dir:
        ok &= replay(a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
