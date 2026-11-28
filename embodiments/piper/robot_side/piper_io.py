"""Small AgileX pyAgxArm helpers shared by the robot-side scripts (Piper over socketcan).

    python3 piper_io.py status  left|right
    python3 piper_io.py enable  left|right      # enable all six joint motors (the arm may twitch: support it)
    python3 piper_io.py disable left|right      # remove motor torque: a raised arm FALLS

CAN channel of each arm: config `arms.<arm>.can`, overridden by $PIPER_CAN_LEFT / $PIPER_CAN_RIGHT.
Bring the CAN interfaces up first, e.g. `sudo ip link set can0 up type can bitrate 1000000`.
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piper_config as C  # noqa: E402

#: arm_status codes that are not faults: 0 normal; 4 = the last target was rejected (TARGET_POS_EXCEEDS_LIMIT),
#: the arm itself is fine (callers see it in the status string and stop the move)
OK_STATUS = (0, 4)


def channel_for(arm):
    env = os.environ.get('PIPER_CAN_' + arm.upper())
    return env or C.load()['arms'][arm]['can']


def connect(arm, settle=0.5):
    from pyAgxArm import create_agx_arm_config, AgxArmFactory, ArmModel
    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot=ArmModel.PIPER, firmeware_version='default', interface='socketcan', channel=channel_for(arm)))
    robot.connect()
    time.sleep(settle)
    return robot


def feedback(robot, timeout=1.0):
    """(joint angles message, arm status message); raises when either is missing or the feedback stream is stale."""
    t0 = time.monotonic()
    while True:
        joints, status = robot.get_joint_angles(), robot.get_arm_status()
        ok = joints is not None and status is not None and (not hasattr(robot, 'is_ok') or robot.is_ok())
        if ok:
            return joints, status
        if time.monotonic() - t0 > timeout:
            raise RuntimeError('Missing or stale arm feedback')
        time.sleep(0.02)


def check_motion(robot):
    """current joint angles (rad); exits when the arm reports a fault (emergency stop, joint or communication error,
    collision, over-temperature, ...)."""
    joints, status = feedback(robot)
    code = int(status.msg.arm_status)
    if code not in OK_STATUS:
        sys.exit('arm fault: arm_status %s' % status.msg.arm_status)
    return list(joints.msg)


def enable(robot, timeout=3.0):
    t0 = time.monotonic()
    while not robot.enable():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.01)
    return True


def disable(robot, tries=50):
    for _ in range(tries):
        if robot.disable():
            return True
        time.sleep(0.05)
    return False


def status(robot):
    joints, st = feedback(robot)
    return {'enabled': robot.get_joints_enable_status_list(), 'arm_status': str(st.msg.arm_status),
            'joints_deg': [round(math.degrees(v), 1) for v in joints.msg]}


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in ('status', 'enable', 'disable') or sys.argv[2] not in ('left', 'right'):
        sys.exit(__doc__)
    cmd, arm = sys.argv[1:]
    r = connect(arm)
    try:
        if cmd == 'enable':
            print('enable', enable(r))
        elif cmd == 'disable':
            print('disable', disable(r))
        time.sleep(0.5)
        print(json.dumps(status(r)))
    finally:
        r.disconnect()
