"""piper_gripper.py left|right status|disable|reset : gripper-only maintenance (arm motors untouched).

reset clears a latched gripper fault (e.g. over-temperature, which freezes the fingers part-way).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import piper_io as A  # noqa: E402
arm, cmd = sys.argv[1], sys.argv[2]
r = A.connect(arm)
try:
    g = r.init_effector(r.OPTIONS.EFFECTOR.AGX_GRIPPER); time.sleep(0.5)
    if cmd == 'disable': print('disable', g.disable_gripper())
    if cmd == 'reset': print('reset', g.reset_gripper())
    time.sleep(0.5)
    s = g.get_gripper_status(); print(str(getattr(s, 'msg', s)).replace('\n', ' '))
finally:
    r.disconnect()
