"""goto.py x y z [--grip MM] : move the $PIPER_ARM flange to (x, y, z) m in <= 5 cm chunks, fixed top-down orientation.

Sideways moves happen at Z_SAFE (the flange first rises to it in place); the orientation is $GRASP_RPY (deg).
Prints one JSON line {"end": flange pose, "gripper": gripper status}; exits non-zero when a chunk is not reached,
the target exceeds a limit, or a joint jumps by more than 30 deg within one chunk.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import cart as _cart  # noqa: E402
import piper_config as C  # noqa: E402

RPY = os.environ.get('GRASP_RPY') or C.load()['grasp_rpy'][os.environ.get('PIPER_ARM', 'left')]


def cart(args):
    out = _cart.cart(args)
    for line in out[::-1]:
        if line.startswith('{'):
            return json.loads(line)
    raise SystemExit('cart failed: ' + '\n'.join(out[-5:]))


x, y, z = map(float, sys.argv[1:4])
Z_SAFE = C.load()['z_safe']   # flange height for sideways moves; place() lifts higher in place before carrying over a stack
_d = cart(['--dry'])
cur = _d['end'][:3]
_q = [_d.get('joints_deg')]


def _jump_guard(r):
    # A chunk of at most 5 cm never needs a large joint change: a jump of more than 30 deg in any joint means the
    # arm did not follow the commanded path (e.g. it lost torque), so the whole move stops.
    q = r.get('joints_deg')
    if q and _q[0] and max(abs(a - b) for a, b in zip(q, _q[0])) > 30:
        raise SystemExit('stopped: joint jump %s -> %s' % (_q[0], q))
    if q:
        _q[0] = q


def line(cur, tgt):
    n = max(1, math.ceil(math.dist(cur, tgt) / 0.05))
    for i in range(1, n + 1):
        p = [c + (t - c) * i / n for c, t in zip(cur, tgt)]
        r = cart(['--abs', '%.4f,%.4f,%.4f,%s' % (*p, RPY), '--speed', '8'])
        if r.get('reached') is False or 'EXCEEDS' in r.get('arm_status', ''):
            raise SystemExit('stopped: %s' % json.dumps(r)[:300])
        _jump_guard(r)
    return list(tgt)


if math.dist(cur[:2], (x, y)) > 0.01:
    if cur[2] < Z_SAFE - 0.005:
        cur = line(cur, (cur[0], cur[1], Z_SAFE))
    cur = line(cur, (x, y, max(Z_SAFE, cur[2])))
cur = line(cur, (x, y, z))
if '--grip' in sys.argv:
    cart(['--gripper-mm', sys.argv[sys.argv.index('--grip') + 1], '--force', os.environ.get('GRIP_FORCE', '1.5'),
          '--grip-ramp', os.environ.get('GRIP_RAMP', '1.5')])
r = cart(['--dry'])
print(json.dumps({'end': r['end'], 'gripper': r['gripper'][:400]}))
