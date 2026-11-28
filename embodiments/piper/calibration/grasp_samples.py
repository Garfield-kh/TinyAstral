"""Grasp samples for the head-camera grasp offset: pairs (object centre seen by the head camera, flange at grasp).

The arm holds an orange-sized object (top-down grasp at the calibrated grasp height). For each table point X,Y
(arm frame, m) it puts the object down there, rises, moves to --park to clear the head camera's view, measures the
object centre with the head camera (rgbd_locate), and grasps the object again. Appends
{"x", "y", "base": flange xyz at the release, "cam": centre in the head colour frame (mm), "loc": ...}
to $PIPER_CALIB_DIR/samples_ARM.jsonl. 3-8 points spread over the arm's half of the table are enough.

    python3 grasp_samples.py ARM X1,Y1 X2,Y2 ... [--object orange] [--park 0.118,-0.144]
"""
import argparse, json, os

import calib_common as K

ap = argparse.ArgumentParser()
ap.add_argument('arm', choices=('left', 'right'))
ap.add_argument('points', nargs='+')
ap.add_argument('--object', default='orange')
ap.add_argument('--park', default=None, help='x,y of the parking spot (arm frame, m); default: the config park pose')
ap.add_argument('--z-grasp', type=float, default=None, help='default: grasp_z of the config')
a = ap.parse_args()
cfg = K.C.load()
Z_GRASP, Z_SAFE = (a.z_grasp if a.z_grasp is not None else cfg['grasp_z'][a.arm]), cfg['z_safe']
PARK = tuple(map(float, a.park.split(','))) if a.park else tuple(cfg['park'][a.arm][:2])
OUT = K.cal('samples_%s.jsonl' % a.arm)
for x, y in [tuple(map(float, p.split(','))) for p in a.points]:
    K.goto(a.arm, x, y, Z_SAFE)
    end = K.goto(a.arm, x, y, Z_GRASP, grip=80)['end']          # put down + open
    K.goto(a.arm, x, y, Z_SAFE)                                  # straight up
    K.goto(a.arm, PARK[0], PARK[1], Z_SAFE)                      # clear the head camera's view
    tag = K.snapshot('gs_%s_%.3f_%.3f' % (a.arm[0], x, y))
    rc, o = K.sh('python3', 'rgbd_locate.py', tag, a.object, check=True)
    loc = json.loads(o.strip().splitlines()[-1] or 'null')
    rec = {'x': x, 'y': y, 'base': end[:3], 'cam': (loc or {}).get('xyz_mm'), 'loc': loc}
    open(OUT, 'a').write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)
    K.goto(a.arm, x, y, Z_SAFE)
    g = K.goto(a.arm, x, y, Z_GRASP, grip=0)                     # grasp again
    if float(g['gripper'].split('value:')[1].split()[0]) < 0.03:
        raise SystemExit('re-grasp missed at %s' % ((x, y),))
    K.goto(a.arm, x, y, Z_SAFE)
print('done')
