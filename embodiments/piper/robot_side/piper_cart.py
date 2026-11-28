"""Small Cartesian step for one Piper arm ($PIPER_ARM, default left), plus optional gripper command.

Base frame, flange pose. Relative step: --dx/--dy/--dz in mm, --dpitch about the
base Y axis and --dyaw about base Z in degrees (applied in the world frame).
Or --abs x,y,z,roll,pitch,yaw (m, deg). Streams move_p at 50 Hz until the
fresh flange pose is within tolerance or the timeout passes. No homing, no
disable at the end: the arm holds where it stops. Targets outside the arm's safety room
(config `safety`) and steps longer than MAX_STEP are refused before anything moves.
Prints one JSON status line; with $PIPER_CONTROL_LOG set it is also appended to that file.

    piper_cart.py --dry                                  # status only
    piper_cart.py --abs 0.30,-0.10,0.22,180,18.2,-179.7 --speed 8
    piper_cart.py --gripper-mm 80 --force 1.0 --grip-ramp 1.5
"""
import argparse
import json
import os
import math
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import piper_config as C  # noqa: E402
import piper_io as A  # noqa: E402

# Safety room (flange, metres, each arm's own base frame), measured from the head depth camera: x stops short of
# the wall, z above the table (per arm: the fingers of the two arms sit at different heights), y keeps each arm out
# of the far side of the other arm.
SAFETY = {a: {k: tuple(v) for k, v in box.items()} for a, box in C.load()['safety'].items()}
LIM = SAFETY[os.environ.get('PIPER_ARM', 'left')]
MAX_STEP = 0.06  # metres per call


def check(robot):
    # TARGET_POS_EXCEEDS_LIMIT (0x4) only reports that the last target was
    # rejected; the arm is otherwise fine, so do not treat it as a fault.
    st = robot.get_arm_status()
    if st is not None and int(st.msg.arm_status) == 4:
        joints, _ = A.feedback(robot)
        return list(joints.msg)
    return A.check_motion(robot)


def rpy2R(r, p, y):
    cr, sr, cp, sp, cy, sy = map(lambda f: f, (math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)))
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def R2rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-6:
        r = math.atan2(R[2, 1], R[2, 2]); y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = 0.0; y = math.atan2(-R[0, 1], R[1, 1])
    return r, p, y


def Ry(a):
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


ap = argparse.ArgumentParser()
for k in ('dx', 'dy', 'dz', 'dpitch', 'dyaw'):
    ap.add_argument('--' + k, type=float, default=0.0)
ap.add_argument('--abs')
ap.add_argument('--gripper-mm', type=float, help='gripper opening in mm (0 = close)')
ap.add_argument('--force', type=float, default=1.0)
ap.add_argument('--grip-ramp', type=float, default=0.0, help='seconds to move the gripper gradually to the target (0 = at once)')
ap.add_argument('--speed', type=int, default=10)
ap.add_argument('--seconds', type=float, default=8)
ap.add_argument('--dry', action='store_true')
a = ap.parse_args()
if not 1 <= a.speed <= 25:
    sys.exit('speed 1..25')

from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel  # noqa: E402

robot = AgxArmFactory.create_arm(create_agx_arm_config(
    robot=ArmModel.PIPER, firmeware_version='default', interface='socketcan', channel=A.channel_for(os.environ.get('PIPER_ARM', 'left'))))
robot.connect()
out = {}
try:
    time.sleep(.5)
    check(robot)
    grip = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    time.sleep(.2)
    cur = list(robot.get_flange_pose().msg)
    out['start'] = [round(v, 4) for v in cur[:3]] + [round(math.degrees(v), 1) for v in cur[3:]]
    move = a.abs is not None or any(getattr(a, k) for k in ('dx', 'dy', 'dz', 'dpitch', 'dyaw'))
    if move:
        if a.abs:
            v = [float(s) for s in a.abs.split(',')]
            tgt = v[:3] + [math.radians(x) for x in v[3:]]
        else:
            R = Rz(math.radians(a.dyaw)) @ Ry(math.radians(a.dpitch)) @ rpy2R(*cur[3:])
            tgt = [cur[0] + a.dx / 1000, cur[1] + a.dy / 1000, cur[2] + a.dz / 1000] + list(R2rpy(R))
        step = math.dist(cur[:3], tgt[:3])
        if step > MAX_STEP:
            sys.exit(f'step {step:.3f} m exceeds {MAX_STEP}')
        for i, k in enumerate('xyz'):
            if not LIM[k][0] <= tgt[i] <= LIM[k][1]:
                sys.exit(f'{k}={tgt[i]:.3f} outside {LIM[k]}')
        out['target'] = [round(v, 4) for v in tgt[:3]] + [round(math.degrees(v), 1) for v in tgt[3:]]
        if not a.dry:
            if not all(robot.get_joints_enable_status_list()):
                sys.exit('motors not all enabled')
            robot.set_speed_percent(a.speed)
            t0 = time.monotonic(); ok = 0
            while time.monotonic() - t0 < a.seconds:
                robot.move_p(tgt)
                check(robot)
                p = robot.get_flange_pose().msg
                dpos = math.dist(p[:3], tgt[:3])
                Re = rpy2R(*p[3:]).T @ rpy2R(*tgt[3:])
                dang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Re) - 1) / 2))))
                ok = ok + 1 if dpos < 0.004 and dang < 1.5 else 0
                if ok >= 10:
                    break
                time.sleep(.02)
            out['reached'] = ok >= 10
            out['t_s'] = round(time.monotonic() - t0, 2); out['ang_err'] = round(dang, 1)
    if a.gripper_mm is not None and not a.dry:
        tgt = a.gripper_mm / 1000
        if a.grip_ramp > 0:
            # close/open gradually: step the commanded width from the current reading to the target
            w0 = float(getattr(grip.get_gripper_status(), 'msg', None).value)
            n = max(1, int(a.grip_ramp / .02))
            for i in range(1, n + 1):
                grip.move_gripper_m(w0 + (tgt - w0) * i / n, force=a.force)
                time.sleep(.02)
        for _ in range(int(2.5 / .02)):
            grip.move_gripper_m(tgt, force=a.force)
            time.sleep(.02)
    p = robot.get_flange_pose().msg
    out['end'] = [round(v, 4) for v in p[:3]] + [round(math.degrees(v), 1) for v in p[3:]]
    out['arm_status'] = str(robot.get_arm_status().msg.arm_status)
    out['joints_deg'] = [round(math.degrees(v), 1) for v in robot.get_joint_angles().msg]
    gs = grip.get_gripper_status()
    out['gripper'] = str(getattr(gs, 'msg', gs)).replace('\n', ' ')[:200]
    out['t'] = time.time(); out['argv'] = sys.argv[1:]
    print(json.dumps(out))
    log = os.environ.get('PIPER_CONTROL_LOG')
    if log:
        with open(log, 'a') as f:
            f.write(json.dumps(out) + '\n')
finally:
    robot.disconnect()
