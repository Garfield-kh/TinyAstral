"""Locations and machine-specific settings of the Piper embodiment (host side and robot side).

Settings come from one JSON file, the first that exists of:
  $PIPER_CONFIG, embodiments/piper/config/piper.json, embodiments/piper/config/piper.example.json
Calibration results live in $PIPER_CALIB_DIR (default embodiments/piper/calib); scratch snapshots taken during
calibration and wrist looks go to $PIPER_WORK_DIR (default embodiments/piper/work).
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(ROOT))


def config_path():
    for p in (os.environ.get('PIPER_CONFIG'), os.path.join(ROOT, 'config', 'piper.json'),
              os.path.join(ROOT, 'config', 'piper.example.json')):
        if p and os.path.exists(p):
            return p
    raise SystemExit('no Piper config found (set PIPER_CONFIG)')


_CFG = []


def load():
    if not _CFG:
        _CFG.append(json.load(open(config_path())))
    return _CFG[0]


def calib_dir():
    return os.environ.get('PIPER_CALIB_DIR') or os.path.join(ROOT, 'calib')


def work_dir():
    d = os.environ.get('PIPER_WORK_DIR') or os.path.join(ROOT, 'work')
    os.makedirs(d, exist_ok=True)
    return d


def cameras():
    """(head serial, {'left': wrist serial, 'right': wrist serial})"""
    c = load()['cameras']
    return c['head'], {'left': c['wrist_left'], 'right': c['wrist_right']}
