"""How the host-side code reaches the robot host: locally, or over ssh.

  PIPER_TRANSPORT  local | ssh   (default: ssh if PIPER_SSH_HOST is set, else local)
  PIPER_SSH_HOST   ssh destination of the robot host (user@host or an ssh config alias)
  PIPER_SSH_OPTS   extra ssh options (split on spaces)
  PIPER_ROBOT_DIR  embodiments/piper on the robot host (default: this checkout when local, ~/tinyastral_piper over ssh)

Every robot-side command is a shell string run in $PIPER_ROBOT_DIR/robot_side.
"""
import io
import os
import shlex
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import piper_config as C  # noqa: E402

SSH_HOST = os.environ.get('PIPER_SSH_HOST', '')
MODE = os.environ.get('PIPER_TRANSPORT') or ('ssh' if SSH_HOST else 'local')
ROBOT_DIR = os.environ.get('PIPER_ROBOT_DIR') or (C.ROOT if MODE == 'local' else '~/tinyastral_piper')
SIDE = ROBOT_DIR.rstrip('/') + '/robot_side'
SSH_BASE = ['-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3']


def py():
    """python interpreter on the robot host (needs pyAgxArm)."""
    return os.environ.get('PIPER_ROBOT_PYTHON') or C.load().get('robot', {}).get('python', 'python3')


def command(remote):
    """argv that runs the shell string `remote` on the robot host."""
    if MODE == 'ssh':
        if not SSH_HOST:
            raise SystemExit('PIPER_TRANSPORT=ssh needs PIPER_SSH_HOST')
        return ['ssh'] + SSH_BASE + os.environ.get('PIPER_SSH_OPTS', '').split() + [SSH_HOST, remote]
    return ['bash', '-c', remote]


def run(remote, timeout=None, binary=False):
    """run a robot-side shell string; returns CompletedProcess (stdout bytes if binary)."""
    try:
        return subprocess.run(command(remote), capture_output=True, text=not binary, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, 124, b'' if binary else '', 'timeout after %ss' % timeout)


def side(script_cmd):
    """shell string that runs `script_cmd` inside robot_side/."""
    return 'cd %s; %s' % (SIDE, script_cmd)


def snapshot(dest, clock='after'):
    """Copy the latest colour JPEG and depth frame of the three cameras from the robot host into `dest`.

    `now_ms` (robot clock) is written before or after the copy, so callers can check how old each depth frame is.
    Returns (returncode, stderr)."""
    cfg = C.load()
    head, wrist = C.cameras()
    serials = [head, wrist['left'], wrist['right']]
    rb = cfg.get('robot', {})
    remote = side('bash snapshot.sh %s %s %s %s' % (clock, shlex.quote(rb.get('depth_dir', 'depth_live')),
                                                    shlex.quote(rb.get('frame_url', 'http://127.0.0.1:8080/frame/{serial}.jpg')),
                                                    ' '.join(shlex.quote(s) for s in serials)))
    r = run(remote, timeout=60, binary=True)
    if r.returncode:
        err = r.stderr.decode('utf-8', 'replace') if isinstance(r.stderr, bytes) else str(r.stderr)
        return r.returncode, err
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        for m in tf.getmembers():
            if m.isfile() and '/' not in m.name.lstrip('./') and not m.name.startswith('/'):
                m.name = os.path.basename(m.name)
                tf.extract(m, dest)
    return 0, ''
