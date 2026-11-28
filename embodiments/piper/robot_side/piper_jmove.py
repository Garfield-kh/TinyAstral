"""Move one arm ($PIPER_ARM, default left) to a joint target by linear joint interpolation, checking FK height on the way.

    piper_jmove.py [--steps N] [--min-z 0.15] [--speed 10] [--dry] -- J1,..,J6 (deg)

The interpolated path is checked with the arm's forward kinematics first: if the flange would pass below --min-z
(m, base frame) nothing moves. Prints the start pose and FK heights, then {"end_deg": [...]} when the target is held.
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piper_io as A  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('target'); ap.add_argument('--steps', type=int, default=10)
ap.add_argument('--min-z', type=float, default=0.15); ap.add_argument('--speed', type=int, default=10); ap.add_argument('--dry', action='store_true')
a = ap.parse_args()
tgt = [math.radians(float(v)) for v in a.target.split(',')]
from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel
r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version='default', interface='socketcan', channel=A.channel_for(os.environ.get('PIPER_ARM', 'left'))))
r.connect()
try:
    time.sleep(.5)
    cur = list(A.feedback(r)[0].msg)
    path = [[c + (t - c) * i / a.steps for c, t in zip(cur, tgt)] for i in range(1, a.steps + 1)]
    zs = []
    for q in path:
        f = r.fk(q)
        f = f[-1] if isinstance(f, (list, tuple)) and f and isinstance(f[0], (list, tuple)) else f
        zs.append(round(float(f[2]), 3))
    print(json.dumps({'start_deg': [round(math.degrees(v), 1) for v in cur], 'fk_z': zs}))
    if min(zs) < a.min_z:
        sys.exit('path goes below min z')
    if a.dry:
        sys.exit(0)
    r.set_speed_percent(a.speed)
    for q in path:
        t0 = time.monotonic(); ok = 0
        while time.monotonic() - t0 < 6:
            r.move_j(q)
            act = list(A.feedback(r)[0].msg)
            ok = ok + 1 if max(abs(x - y) for x, y in zip(act, q)) < math.radians(.5) else 0
            if ok >= 5: break
            time.sleep(.02)
        else:
            sys.exit('step timeout at %s' % [round(math.degrees(v), 1) for v in act])
    print(json.dumps({'end_deg': [round(math.degrees(v), 1) for v in A.feedback(r)[0].msg]}))
finally:
    r.disconnect()
