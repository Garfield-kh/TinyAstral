"""One call of robot_side/piper_cart.py on the robot host (one Cartesian step and/or a gripper command).

    python3 cart.py --dry                       # read-only status of $PIPER_ARM (default left)
    python3 cart.py --abs x,y,z,r,p,y --speed 8

Prints the last lines of the robot-side output; the final line is a JSON status. Each call is bounded by a 25 s
timeout on the robot and a 45 s timeout around the whole call (a stalled link must not leave the arm waiting).
Every status line is appended to $PIPER_ROBOT_DIR/logs/<PIPER_LOG>[_right]/control.jsonl on the robot host.
"""
import json
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import transport  # noqa: E402


def cart(args, arm=None):
    """run piper_cart.py with `args` for `arm` (default $PIPER_ARM); returns its last output lines."""
    arm = arm or os.environ.get('PIPER_ARM', 'left')
    log = os.environ.get('PIPER_LOG', 'control')
    if arm == 'right':
        log += '_right'
    logdir = transport.ROBOT_DIR.rstrip('/') + '/logs/' + log
    remote = transport.side('mkdir -p %s; PIPER_ARM=%s PIPER_CONTROL_LOG=%s/control.jsonl timeout 25 %s piper_cart.py %s 2>&1'
                            % (logdir, arm, logdir, transport.py(), ' '.join(shlex.quote(a) for a in args)))
    r = transport.run(remote, timeout=45)
    lines = [l for l in (r.stdout or '').strip().splitlines() if 'WARN' not in l]
    return lines[-3:]


def cart_json(args, arm=None):
    """the JSON status line of a piper_cart.py call, or None."""
    for line in cart(args, arm)[::-1]:
        if line.startswith('{'):
            return json.loads(line)
    return None


if __name__ == '__main__':
    print('\n'.join(cart(sys.argv[1:])))
