"""TinyAstral tool calls -> Piper dual arm.

Supported: locate, grasp (top-down only), place (on / in / beside / table xy),
release, home, handover (through the table), done/verify (simple checks), give_up.
Everything else returns NOT_IMPLEMENTED with the reason, never a silent success.

Execution goes through goto.py (one arm at a time, <=5 cm chunks, robot_side/piper_cart.py
enforces the safety room on the robot) and robot_side/piper_jmove.py for joint moves. dry=True
(default) only prints the commands and returns simulated results; nothing is sent to the robot.
Results use OUR arm names as keys; run_episode.py maps them to model names.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import piper_config as C          # noqa: E402
import rgbd_locate as RL          # noqa: E402  (read-only reuse: load(), depth_in_color())
import sam3_client as sam3        # noqa: E402
import transport                  # noqa: E402

import piper_geom as PG           # noqa: E402
import sam_log                    # noqa: E402

_CFG = C.load()
TOP, WRIST = C.cameras()
SAM_URL = sam3.DEFAULT_URL
FRESH_MS = 2000
#: offline replay: take every snapshot from this archived run directory instead of the robot (set by run_episode.py)
REPLAY_DIR = None
#: high pose: top-down wrist above the table; every Cartesian move starts from here
HIGH_Q = dict(_CFG['high_q'])
#: home = joint zero, folded next to the base and out of the head camera's view
#: (the high pose hides the near half of the table from the head camera)
HOME_Q = dict(_CFG['home_q'])
#: flange (own frame) at joint zero
HOME_TCP = {a: tuple(v) for a, v in _CFG['home_tcp'].items()}
#: holding pose near the base, out of the head camera's view
PARK = {a: list(v) for a, v in _CFG['park'].items()}
#: wrist hover heights (flange z) where the wrist depth camera sees a table object at 23-27 cm
WRIST_HOVER = dict(_CFG['wrist_hover'])
WRIST_MAX_CORR = 0.06      # larger head/wrist disagreement means a different object was found
HELD_MIN_M = 0.010         # closed on nothing reads ~0
ORANGE_CENTRE_M = 0.027    # GRASP_Z was calibrated on an orange (centre ~2.7 cm up)
TRAVEL_CLEAR_CM = 12.0     # place() rises above the support before carrying; beyond ~12 cm the arm runs out of reach

NOT_IMPL = {
    'carry': 'holding above a target is not wired on Piper yet',
    'pour': 'needs wrist roll motions; only fixed top-down poses are wired on Piper',
    'handover': 'needs both arms close together in the middle; not wired on Piper yet',
    'lift': 'not wired yet; grasp already lifts to 22 cm flange height',
    'articulate': 'needs handle grasps along a door arc; only top-down grasps are wired',
    'press': 'not wired on Piper yet',
    'push': 'not wired on Piper yet',
    'move': 'free offsets are not wired yet (safety room checks first)',
    'bimanual': 'one arm moves at a time on Piper for now',
    'present': 'not wired on Piper yet',
}


def _say(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ scene
class Scene:
    """One top-camera snapshot + SAM3 cache. Read-only."""

    def __init__(self, snap_dir, geom, take=True):
        self.dir, self.g = snap_dir, geom
        if take and REPLAY_DIR:
            src = os.path.join(REPLAY_DIR, os.path.basename(snap_dir.rstrip('/')))
            if not os.path.isdir(src):
                raise RuntimeError('snapshot failed: no archived snapshot %s' % src)
            os.makedirs(snap_dir, exist_ok=True)
            for f in os.listdir(src):
                shutil.copyfile(os.path.join(src, f), os.path.join(snap_dir, f))
        elif take:
            rc, err = transport.snapshot(snap_dir, clock='after')
            if rc:
                raise RuntimeError('snapshot failed: %s' % err[-300:])
        self.rgb, self.dep, self.par = RL.load(snap_dir, TOP)
        self.age_ms = self._ages()
        self._seg = {}
        self._sam_id = {}
        uv, Q = RL.depth_in_color(self.dep, self.par)
        self.uv, self.Q = uv, Q / 1000.0

    def _ages(self):
        p = os.path.join(self.dir, 'now_ms')
        now = int(open(p).read()) if os.path.exists(p) else None
        out = {}
        for s in [TOP] + list(WRIST.values()):
            j = os.path.join(self.dir, s + '.json')
            out[s] = (now - json.load(open(j))['stamp_ms']) if (now and os.path.exists(j)) else None
        return out

    def fresh(self):
        a = self.age_ms.get(TOP)
        return a is not None and 0 <= a <= FRESH_MS

    def images(self):
        """model order: head, left wrist, right wrist (model names == ours)."""
        out = []
        for s in (TOP, WRIST['left'], WRIST['right']):
            out.append(np.asarray(Image.open(os.path.join(self.dir, s + '.jpg')).convert('RGB')))
        return out

    def seg(self, prompts):
        need = [p for p in prompts if p not in self._seg]
        if need:
            res = sam3.segment(self.rgb, need, url=SAM_URL)
            for p in need:
                self._seg[p] = res.get(p) or []
                self._sam_id[p] = sam_log.log_call('head', TOP, p, self._seg[p], os.path.join(self.dir, TOP + '.jpg'))
        return {p: self._seg[p] for p in prompts}

    def points_left(self, mask):
        ui, vi = np.round(self.uv[:, 0]).astype(int), np.round(self.uv[:, 1]).astype(int)
        ok = (ui >= 0) & (ui < mask.shape[1]) & (vi >= 0) & (vi < mask.shape[0])
        sel = np.zeros(len(self.Q), bool)
        sel[ok] = mask[vi[ok], ui[ok]]
        S = self.Q[sel]
        if len(S) == 0:
            return S
        S = S[np.abs(S[:, 2] - np.median(S[:, 2])) < 0.06]      # drop background leaking through edges
        # Centre estimate used by the calibration (rgbd_locate): surface median pushed 27 mm back
        # along the viewing ray. The top camera looks down at a slant from behind the robot, so the
        # plain surface median sits 1-1.5 cm too close to the robot, enough to push the object when grasping.
        surf = np.median(S, 0)
        self.last_centre_left = self.g.cam_to_arm('left', surf + 0.027 * surf / np.linalg.norm(surf))
        P = self.g.cam_to_arm('left', S)
        h = P[:, 2] - self.g.table_z_left(P[:, 0], P[:, 1])
        return P[h > 0.006]                                      # drop table points


# ------------------------------------------------------------------ state
class State:
    """Arm states (own frames) + what each arm holds; persisted between steps."""

    def __init__(self, path):
        self.path = path
        if os.path.exists(path):
            self.d = json.load(open(path))
        else:
            self.d = {a: {'tcp': list(HOME_TCP[a]), 'grip_m': PG.GRIP_MAX[a], 'holding': None,
                          'at_home': True, 'source': 'assumed home (dry)'} for a in ('left', 'right')}

    def save(self):
        json.dump(self.d, open(self.path, 'w'), indent=1)

    def read_live(self):
        for a in ('left', 'right'):
            r = _cart_dry(a)
            self.d[a]['tcp'] = r['end'][:3]
            self.d[a]['grip_m'] = _grip_m(r['gripper'])
            self.d[a]['source'] = 'live %s' % time.strftime('%H:%M:%S')

    def arms_line(self, g):
        parts = []
        for m in ('left', 'right'):
            a = PG.MODEL_TO_OURS[m]
            s = self.d[a]
            cm = g.left_to_cm(g.arm_to_left(a, s['tcp']))
            pct = float(np.clip(s['grip_m'] / PG.GRIP_MAX[a] * 100.0, 0, 100))
            parts.append('%s: gripper at [%.1f, %.1f, %.1f] cm, opening %.0f%%, holding %s'
                         % (m, cm[0], cm[1], cm[2], pct, s['holding'] or 'nothing'))
        return 'Arms: ' + '; '.join(parts) + '.'


def _grip_m(s):
    try:
        return float(s.split('value:')[1].split()[0])
    except (IndexError, ValueError):
        return 0.0


def _cart_dry(arm):
    """read-only status (piper_cart.py --dry sends no motion)."""
    import cart
    r = cart.cart_json(['--dry'], arm)
    if r is None:
        raise RuntimeError('cart --dry failed for %s' % arm)
    return r


# ------------------------------------------------------------------ executor
class Exec:
    def __init__(self, dry=True, grip_force='1.5'):
        self.dry, self.force, self.log = dry, grip_force, []
        self.stowed = {'left': True, 'right': True}   # assume joint zero; jmove to the high pose is harmless if already there

    def goto(self, arm, p, grip=None):
        if self.stowed.get(arm, True):
            # leave joint zero through the high pose (top-down orientation) before any Cartesian move
            if not self.jmove(arm, HIGH_Q[arm]):
                raise RuntimeError('could not reach the high pose')
            self.stowed[arm] = False
        bad = PG.Geom.in_safety(arm, p)
        if bad:
            raise ValueError('%s target %s outside safety room: %s.%s' % (arm, np.round(p, 4).tolist(), '; '.join(bad), shared_hint()))
        cmd = ['python3', 'goto.py', '%.4f' % p[0], '%.4f' % p[1], '%.4f' % p[2]]
        if grip is not None:
            cmd += ['--grip', str(grip)]
        env = {'PIPER_ARM': arm, 'GRASP_RPY': PG.GRASP_RPY[arm], 'GRIP_FORCE': self.force}
        self.log.append({'arm': arm, 'env': env, 'cmd': cmd})
        _say('    %s %s%s' % ('DRY ' if self.dry else 'RUN ', ' '.join('%s=%s' % kv for kv in env.items()), ' ' + ' '.join(cmd)))
        if self.dry:
            return {'end': list(p), 'gripper': 'value: %s' % ((PG.GRIP_MAX[arm] if grip and float(grip) > 0 else 0.0) if grip is not None else 'n/a')}
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, env=dict(os.environ, **env))
        if r.returncode:
            raise RuntimeError('goto failed: %s' % (r.stdout[-300:] + r.stderr[-300:]))
        return json.loads(r.stdout.strip().splitlines()[-1])

    def wrist_target(self, arm, prompt, near=None):
        """Wrist RGB-D measurement from the current hover pose -> grasp target (arm frame), or None."""
        cmd = ['python3', 'wrist_locate.py', arm, prompt] + (['--near', '%.4f,%.4f' % tuple(near)] if near is not None else [])
        self.log.append({'arm': arm, 'cmd': cmd})
        _say('    %s %s' % ('DRY ' if self.dry else 'RUN ', ' '.join(cmd)))
        if self.dry:
            return None
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        try:
            out = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        return out.get('target') if out.get('ok') else None

    def jmove(self, arm, q):
        # the motors can drop their enable after a long idle: re-enable first (harmless if already on)
        py = transport.py()
        remote = transport.side("timeout 30 %s piper_io.py enable %s 2>&1 | grep -v WARN | tail -1; "
                                "PIPER_ARM=%s timeout 90 %s piper_jmove.py "
                                "--min-z 0.12 -- %s 2>&1 | grep -v WARN | tail -2" % (py, arm, arm, py, q))
        self.log.append({'arm': arm, 'robot': remote})
        _say('    %s home %s: %s' % ('DRY ' if self.dry else 'RUN ', arm, remote))
        if self.dry:
            return True
        r = transport.run(remote, timeout=150)
        return r.returncode == 0 and 'end_deg' in r.stdout

    def home(self, arm):
        # high pose first: going straight from a top-down pose to zero sweeps low over the table
        ok = self.jmove(arm, HIGH_Q[arm]) and self.jmove(arm, HOME_Q[arm])
        if ok:
            self.stowed[arm] = True
        return ok


_SHARED = []
#: object -> arm (ours) that must finish the task with it after a relay through the shared area
_RELAY = {}


def _reach_x_cm():
    """table-x reach limit of each arm: left arm reaches x <= hi, right arm reaches x >= lo (cm)."""
    g = PG.Geom()
    out = {}
    for arm in ('left', 'right'):
        xs = [X for X in np.arange(-40, 40.1, 1.0) for Y in (-30.0, -20.0, -10.0)
              if arm in g.reachable_arms(g.cm_to_left([X, Y, 0.0])[:2])]
        out[arm] = (min(xs), max(xs)) if xs else None
    return out


def shared_hint():
    """Who reaches where, so the model can relay an object through the table. Each arm's limit is stated
    separately: a single shared-area sentence was read as "the left arm reaches the whole area"."""
    if not _SHARED:
        _SHARED.append((PG.Geom().shared_zone_cm(), _reach_x_cm()))
    z, rx = _SHARED[0]
    if not z:
        return ''
    t = ' Shared area (BOTH arms reach it): table x %.0f..%.0f cm, y %.0f..%.0f cm.' % tuple(z)
    if rx.get('left') and rx.get('right'):
        t += ' The left arm cannot reach x > %.0f cm; the right arm cannot reach x < %.0f cm.' % (rx['left'][1], rx['right'][0])
    return t + (' To bring an object to the other side, call handover(object, to_arm): the holding arm puts it '
                'down near table (0, -20) and the other arm picks it up. (Or place it at xy [0, -20] yourself, home, '
                'and grasp it with the OTHER arm.)')


# ------------------------------------------------------------------ tools
def _our_arm(arm):
    a = str(arm or '').lower()
    if a not in PG.MODEL_TO_OURS:
        return None
    return PG.MODEL_TO_OURS[a]


TASK_OBJECTS = []      # set by run_episode.py from --objects; used for the free-spot check in place()


def _instances(scene, name, min_points=40):
    """All visible instances of name: list of (left-frame centre xy, top_z cm)."""
    prompt = getattr(scene, 'desc', {}).get(name) or sam3.to_prompt(name)
    out = []
    hs = scene.seg([prompt]).get(prompt) or []
    top = max([float(h['score']) for h in hs] or [0.0])
    for h in hs:
        if float(h['score']) < 0.6 * top:
            continue                                           # weak match, usually a different-coloured object
        P = scene.points_left(h['mask'])
        if len(P) >= min_points:
            out.append((np.asarray(scene.last_centre_left[:2], float), float(np.percentile(scene.g.left_to_cm(P)[:, 2], 99))))
    return out


def _occupied(scene, xyL, skip_xy, ref_xy, r=0.05):
    """Name of a task object (other than the held one and the reference) whose centre is within r of xyL."""
    for n in TASK_OBJECTS:
        if ref_xy is not None and any(min(B['size']) > 10.0 for B in _all_boxes(scene, n)):
            continue          # a plate / tray under the reference is a support, not an obstacle
        for c, _ in _instances(scene, n):
            if skip_xy is not None and np.hypot(*(c - skip_xy)) < 0.06:
                continue
            if ref_xy is not None and np.hypot(*(c - ref_xy)) < 0.03:
                continue
            if np.hypot(*(c - np.asarray(xyL[:2]))) < r:
                return n
    return None


LAST_SEEN = {}          # name -> left-frame xy the model was last told (grasp aims at that instance of a repeated name)


def locate(scene, objects, descriptions=None, min_points=40, exclude_near=None, prefer_near=None):
    objects = [objects] if isinstance(objects, str) else list(objects or [])
    desc = dict(descriptions or {})
    scene.desc = getattr(scene, 'desc', {})
    scene.desc.update(desc)
    prompt = {n: scene.desc.get(n) or sam3.to_prompt(n) for n in objects}
    res = scene.seg(list(set(prompt.values())))
    out = {}
    for n in objects:
        found = None
        hs = res.get(prompt[n]) or []
        top = max([float(h['score']) for h in hs] or [0.0])
        pn = (prefer_near or {}).get(n) if isinstance(prefer_near, dict) else None
        best_d = None
        for h in hs:
            if float(h['score']) < 0.6 * top:
                continue
            P = scene.points_left(h['mask'])
            if len(P) >= min_points:
                if exclude_near is not None and np.hypot(*(np.asarray(scene.last_centre_left[:2]) - exclude_near)) < 0.06:
                    continue                                   # that instance is the one in the gripper
                if pn is None:
                    found = (h, P, scene.last_centre_left)
                    break
                d = float(np.hypot(*(np.asarray(scene.last_centre_left[:2]) - np.asarray(pn))))
                if best_d is None or d < best_d:
                    best_d, found = d, (h, P, scene.last_centre_left)
        if found:
            sam_log.log_pick('head', TOP, prompt[n], getattr(scene, '_sam_id', {}).get(prompt[n]), hs.index(found[0]),
                             found[0]['score'], 'locate %s' % n)
        else:
            sam_log.log_pick('head', TOP, prompt[n], getattr(scene, '_sam_id', {}).get(prompt[n]), None, None,
                             'locate %s: no usable candidate' % n)
        if not found:
            out[n] = {'visible': False, 'why': 'the cameras cannot find %s; try locate with a visual description' % n}
            continue
        h, P, centre_left = found
        C = scene.g.left_to_cm(P)
        lo, hi = np.percentile(C, 1, 0), np.percentile(C, 99, 0)
        top = float(hi[2])
        ctr = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, top / 2]       # single top view: bottom = table
        size = [hi[0] - lo[0], hi[1] - lo[1], top]
        xy_left = np.asarray(centre_left[:2])                         # same estimator as the calibration
        try:                                                       # width across the long axis (PCA in table xy)
            Q = C[:, :2] - C[:, :2].mean(0)
            w, V = np.linalg.eigh(np.cov(Q.T))
            m = Q @ V[:, 0]
            minor_cm = float(np.percentile(m, 98) - np.percentile(m, 2))
        except Exception:
            minor_cm = None
        topm = C[:, 2] >= top - 1.5                                   # top face of a tall object: its xy centre
        top_xy_left = np.asarray(P[topm][:, :2].mean(0)) if topm.sum() >= 20 else None
        out[n] = {'visible': True, 'center': [round(float(v), 1) for v in ctr], '_minor_cm': minor_cm,
                  '_top_xy_left': None if top_xy_left is None else [round(float(v), 4) for v in top_xy_left],
                  'size': [round(float(v), 1) for v in size], 'top_z': round(top, 1),
                  '_bottom_z': round(float(lo[2]), 1),
                  '_left_xy': [round(float(v), 4) for v in xy_left], '_n': int(len(P)),
                  '_score': round(float(h['score']), 3), '_prompt': prompt[n],
                  '_reach': scene.g.reachable_arms(xy_left),
                  'reachable_by': [PG.OURS_TO_MODEL[r] for r in scene.g.reachable_arms(xy_left)] or ['none']}
        LAST_SEEN[n] = [float(v) for v in xy_left]
        try:
            boxes = _all_boxes(scene, n)
            if len(boxes) > 1:
                plates = {pn: _all_boxes(scene, pn) for pn in TASK_OBJECTS if pn != n and 'plate' in pn}
                inst = []
                for B in boxes:
                    on = [pn for pn, Ps in plates.items() if Ps and _on_xy(B, Ps)]
                    inst.append({'center': [round(float(B['center'][0]), 1), round(float(B['center'][1]), 1)], 'on': on[0] if on else 'table'})
                out[n]['count'] = len(inst)
                out[n]['instances'] = inst
                out[n]['hint'] = 'several %s: to grasp a specific one call grasp(arm, object, xy=[x, y]) with its center' % n
        except Exception as e:
            _say('    instance listing failed: %s' % e)
    return {'objects': out}


def _other(arm):
    return 'right' if arm == 'left' else 'left'


def _blocked_by_other(st, g, arm, p_left):
    o = _other(arm)
    s = st.d[o]
    if s.get('at_home'):
        return None
    q = g.arm_to_left(o, s['tcp'])
    if abs(q[1] - p_left[1]) < 0.15 and abs(q[0] - p_left[0]) < 0.20:
        return 'the %s arm is in the way; home it first' % PG.OURS_TO_MODEL[o]
    return None


def grasp(scene, st, ex, arm, object, part=None, **extra):
    a = _our_arm(arm)
    if a is None:
        return {'code': 'TOOL_ERROR', 'why': 'arm must be left or right'}
    m = PG.OURS_TO_MODEL[a]
    if part:
        return {m: {'code': 'NOT_IMPLEMENTED', 'why': 'part=%r: only top-down grasps of the whole object are wired on Piper (no handle/rim/end grasps yet)' % part}}
    if st.d[a]['holding']:
        return {m: {'code': 'ALREADY_HOLDING', 'why': 'holding %s' % st.d[a]['holding']}}
    if not scene.fresh():
        return {m: {'code': 'TOOL_ERROR', 'why': 'top camera depth is stale (%s ms)' % scene.age_ms.get(TOP)}}
    seen = LAST_SEEN.get(object)
    if extra.get('xy'):
        try:
            seen = [float(v) for v in scene.g.cm_to_left([float(extra['xy'][0]), float(extra['xy'][1]), 0])[:2]]
        except (TypeError, ValueError, IndexError):
            pass
    loc = locate(scene, [object], prefer_near={object: seen} if seen else None)['objects'][object]
    if not loc['visible']:
        return {m: {'code': 'NOT_SEEN', 'why': loc['why']}}
    xyL = loc['_left_xy']
    if loc['top_z'] > 6.0 and loc.get('_top_xy_left'):
        xyL = loc['_top_xy_left']           # tall object: the side face drags the surface median toward the camera
    if a not in loc['_reach']:
        hint = (' the %s arm can reach it' % PG.OURS_TO_MODEL[loc['_reach'][0]]) if loc['_reach'] else ''
        return {m: {'code': 'UNREACHABLE', 'why': 'outside the %s arm workspace;%s' % (m, hint)}}
    narrow = min(loc['size'][0], loc['size'][1]) / 100.0
    if loc.get('_minor_cm'):                                   # a rotated long object: its box overstates the width
        narrow = min(narrow, loc['_minor_cm'] / 100.0)
    if narrow > PG.GRIP_MAX[a] - 0.008:
        return {m: {'code': 'UNREACHABLE', 'why': 'narrow side %.1f cm is wider than the gripper opening' % (narrow * 100)}}
    blk = _blocked_by_other(st, scene.g, a, xyL)
    if blk:
        return {m: {'code': 'UNREACHABLE', 'why': blk}}
    h_c = loc['top_z'] / 200.0                                  # centre height above table (m)
    pg = scene.g.left_to_arm(a, [xyL[0], xyL[1], scene.g.table_z_left(*xyL) + h_c])
    # tall objects (bottle): grip low, at most 4.5 cm up, so the carry height keeps the bottom clear of plate rims
    z = PG.GRASP_Z[a] + max(0.0, min(h_c, 0.045) - ORANGE_CENTRE_M)  # never below the calibrated height
    refine = None
    try:
        # coarse position from the top camera, then centre on the object with the wrist RGB-D camera
        # (wrist depth needs >= ~23 cm range, so hover high; a second look if the first correction is large)
        hover_z = min(WRIST_HOVER[a] + max(0.0, loc['top_z'] / 100.0 - 0.054), PG.SAFETY[a]['z'][1] - 0.15)
        xy = [float(pg[0]), float(pg[1])]
        for _ in range(0 if loc['top_z'] > 8.0 else 2):    # wrist calibration is for low objects; a tall top reads ~10 cm off
            ex.goto(a, [xy[0], xy[1], hover_z])
            t = ex.wrist_target(a, loc['_prompt'], near=(float(pg[0]), float(pg[1])))
            if t is None:
                break
            d = float(np.hypot(t[0] - pg[0], t[1] - pg[1]))
            if d > WRIST_MAX_CORR:
                return {m: {'code': 'TOOL_ERROR', 'why': 'wrist camera disagrees with the head camera by %.0f mm; '
                            'maybe a different object; try locate with a visual description' % (d * 1000)}}
            moved = float(np.hypot(t[0] - xy[0], t[1] - xy[1]))
            xy = [t[0], t[1]]
            refine = round(d * 1000, 1)
            if moved < 0.015:
                break
    except (ValueError, RuntimeError) as e:
        # hover pose out of reach (high z near the arm's limit): with the ChArUco calibration the head
        # estimate is good to ~3 mm, so grasp from it without the wrist look
        _say('    wrist look skipped: %s' % str(e)[:120])
        xy = [float(pg[0]), float(pg[1])]
        refine = None
    above = [xy[0], xy[1], PG.Z_SAFE]
    grip_pt = [xy[0], xy[1], z]
    try:
        ex.goto(a, above)
        ex.goto(a, above, grip=80)
        ex.goto(a, grip_pt, grip=0)
        r = ex.goto(a, above)
    except (ValueError, RuntimeError) as e:
        return {m: {'code': 'UNREACHABLE', 'why': str(e)[:200]}}
    if not ex.dry and ('motor_overheating: True' in str(r['gripper']) or 'driver_error_status: True' in str(r['gripper'])):
        # the gripper can latch an over-temperature fault and freeze part-way (~47-50 mm), which reads like "held"
        transport.run(transport.side('timeout 40 %s piper_gripper.py %s reset 2>&1 | tail -1' % (transport.py(), a)), timeout=60)
        ex.goto(a, above, grip=80)
        return {m: {'code': 'TOOL_ERROR', 'why': 'gripper fault (overheat latch); it was reset; grasp again'}}
    w = PG.GRIP_MAX[a] * 0.6 if ex.dry else _grip_m(r['gripper'])
    st.d[a].update(tcp=list(above), grip_m=w, at_home=False)
    cm = scene.g.left_to_cm(scene.g.arm_to_left(a, grip_pt))
    if w < HELD_MIN_M:
        return {m: {'code': 'EMPTY_GRASP', 'why': 'gripper closed to %.1f mm' % (w * 1000)}}
    if loc['top_z'] > 6.0 and not ex.dry:
        # tall / leaning objects can jam the fingers open without being lifted (fingers stop part-way, object stays):
        # park out of the head camera's view and check the object is gone from where it was
        try:
            ex.goto(a, PARK[a])
            st.d[a]['tcp'] = list(PARK[a])
            sc2 = Scene(scene.dir.rstrip('/') + '_liftcheck', scene.g)
            l2 = locate(sc2, [object], exclude_near=np.asarray(scene.g.arm_to_left(a, PARK[a])[:2]))['objects'][object]
            if l2['visible'] and np.hypot(*(np.asarray(l2['_left_xy']) - np.asarray(xyL))) < 0.04:
                ex.goto(a, PARK[a], grip=80)
                return {m: {'code': 'EMPTY_GRASP', 'why': '%s is still where it was (fingers stopped at %.0f mm on it, nothing lifted)'
                            % (object, w * 1000)}}
        except (ValueError, RuntimeError) as e:
            _say('    lift check skipped: %s' % str(e)[:120])
    st.d[a]['holding'] = object
    relay_note = None
    if _RELAY.get(object) == a:
        _RELAY.pop(object, None)
    elif _RELAY.get(object):
        relay_note = ('the %s arm cannot reach the goal for %s; the %s arm should take it from the shared area'
                      % (m, object, PG.OURS_TO_MODEL[_RELAY[object]]))
    st.d[a]['held_h'] = (z - PG.GRASP_Z[a]) + ORANGE_CENTRE_M      # grip point height above the object's bottom (m)
    st.d[a]['held_top'] = loc['top_z'] / 100.0
    st.d[a]['wrist_refine_mm'] = refine
    return {m: {'code': 'OK', 'grasp': 'top-down', 'grasp_point_cm': [round(float(v), 1) for v in cm],
                'approach': 'top-down', 'finger_opening': round(w / PG.GRIP_MAX[a], 3), 'lift_test': 'held at 22 cm',
                'attempts': 1, '_simulated': ex.dry, **({'note': relay_note} if relay_note else {})}}


def _target_left(scene, ref_loc, relation, xy, held_size_cm):
    if ref_loc is None:                                          # ref == table
        if xy is None:
            return None, 'ref "table" needs xy'
        return scene.g.cm_to_left([xy[0], xy[1], 0.0])[:2], None
    cx, cy = ref_loc['center'][:2]
    if relation in ('on', 'in'):
        if xy is not None:
            cx, cy = xy
        return scene.g.cm_to_left([cx, cy, 0])[:2], None
    gap = 5.0
    sx, sy = ref_loc['size'][0] / 2 + held_size_cm / 2 + gap, ref_loc['size'][1] / 2 + held_size_cm / 2 + gap
    off = {'left_of': (-sx, 0), 'right_of': (sx, 0), 'front_of': (0, -sy), 'behind': (0, sy)}.get(relation)
    if off is None:
        return None, 'relation %r is not wired on Piper (only on, in, left_of, right_of, front_of, behind)' % relation
    return scene.g.cm_to_left([cx + off[0], cy + off[1], 0])[:2], None


UNSUPPORTED_PLACE_ARGS = ('align', 'turn_deg', 'face', 'face_now', 'held_part', 'low_end', 'refine_orientation')


def place(scene, st, ex, arm, object, ref, relation='on', xy=None, **kw):
    a = _our_arm(arm)
    if a is None:
        return {'code': 'TOOL_ERROR', 'why': 'arm must be left or right'}
    m = PG.OURS_TO_MODEL[a]
    used = [k for k in UNSUPPORTED_PLACE_ARGS if kw.get(k) not in (None, False)]
    if used:
        return {m: {'code': 'NOT_IMPLEMENTED', 'why': '%s not wired on Piper: the wrist keeps a fixed top-down orientation' % ', '.join(used)}}
    if relation in ('against', 'drop', 'over'):
        return {m: {'code': 'NOT_IMPLEMENTED', 'why': 'relation %r not wired on Piper' % relation}}
    if st.d[a]['holding'] != object:
        return {m: {'code': 'NOT_HOLDING', 'why': 'the %s arm holds %s' % (m, st.d[a]['holding'] or 'nothing')}}
    if not scene.fresh():
        return {m: {'code': 'TOOL_ERROR', 'why': 'top camera depth is stale (%s ms)' % scene.age_ms.get(TOP)}}
    ref_loc = None
    held_xy = np.asarray(scene.g.arm_to_left(a, st.d[a]['tcp'])[:2], float) if st.d[a].get('tcp') else None
    if str(ref).lower() != 'table':
        ref_loc = locate(scene, [ref], exclude_near=held_xy)['objects'][ref]
        if not ref_loc['visible'] and not ex.dry:
            # the holding arm often hides the reference from the head camera: park it low on its own side, look again
            try:
                ex.goto(a, PARK[a])
                st.d[a]['tcp'] = list(PARK[a])
                scene = Scene(scene.dir.rstrip('/') + '_park', scene.g)
                held_xy = np.asarray(scene.g.arm_to_left(a, PARK[a])[:2], float)
                ref_loc = locate(scene, [ref], exclude_near=held_xy)['objects'][ref]
                _say('    parked %s arm and looked again: %s visible=%s' % (a, ref, ref_loc['visible']))
            except (ValueError, RuntimeError) as e:
                _say('    park failed: %s' % str(e)[:120])
        if not ref_loc['visible']:
            return {m: {'code': 'NOT_SEEN', 'why': ref_loc['why']}}
    xyL, err = _target_left(scene, ref_loc, relation, xy, st.d[a].get('held_top', 0.05) * 100)
    if err:
        return {m: {'code': 'TOOL_ERROR', 'why': err}}
    if TASK_OBJECTS:
        occ = _occupied(scene, xyL, held_xy, np.asarray(ref_loc['_left_xy']) if (ref_loc and relation in ('on', 'in')) else None)
        if occ:
            return {m: {'code': 'BLOCKED', 'why': 'the target spot is occupied by %s; choose another spot' % occ}}
    support = (ref_loc['top_z'] / 100.0) if (ref_loc and relation in ('on', 'in')) else 0.0
    if ref_loc and support * 100 > TRAVEL_CLEAR_CM:
        return {m: {'code': 'UNREACHABLE', 'why': '%s is %.0f cm tall; travel height is too low to carry over it' % (ref, support * 100)}}
    reach = scene.g.reachable_arms(xyL)
    if a not in reach:
        if reach:
            o = reach[0]
            _RELAY[object] = o
            return {m: {'code': 'UNREACHABLE', 'why': 'the %s arm cannot reach that spot; only the %s arm can. Place %s in the '
                        'shared area first, then grasp it with the %s arm.%s' % (m, PG.OURS_TO_MODEL[o], object,
                                                                         PG.OURS_TO_MODEL[o], shared_hint())}}
        return {m: {'code': 'UNREACHABLE', 'why': 'neither arm can reach that spot'}}
    blk = _blocked_by_other(st, scene.g, a, xyL)
    if blk:
        return {m: {'code': 'UNREACHABLE', 'why': blk}}
    zL = scene.g.table_z_left(*xyL) + support + st.d[a].get('held_h', ORANGE_CENTRE_M) + 0.015
    p = scene.g.left_to_arm(a, [xyL[0], xyL[1], zL])
    # GRASP_Z is the flange height that held the object while it rested on the table, so the
    # release height is that plus the support's top plus a small drop (avoids frame/unit mixing in zL)
    p = [float(p[0]), float(p[1]), float(p[2])]
    if ref_loc is not None and relation in ('on', 'in'):
        # Look at the reference with the wrist camera before releasing (stacking needs ~1 cm).
        # The held object hides the spot right under the fingers, so look from 7 cm behind (-x):
        # the reference then sits in the upper half of the wrist image.
        # best effort: if the look pose is out of reach, keep the head-camera estimate
        for hz, back in ((0.26, 0.06), (0.24, 0.05)):
            try:
                ex.goto(a, [p[0] - back, p[1], hz])
                st.d[a]['tcp'] = [p[0] - back, p[1], hz]
            except (ValueError, RuntimeError):
                try:                                          # a failed look leaves the arm partway, often high
                    if not ex.dry:
                        st.d[a]['tcp'] = list(_cart_dry(a)['end'][:3])
                except RuntimeError:
                    pass
                continue
            t = ex.wrist_target(a, ref_loc['_prompt'], near=(p[0], p[1]))
            if t is not None and np.hypot(t[0] - p[0], t[1] - p[1]) < WRIST_MAX_CORR:
                p[0], p[1] = float(t[0]), float(t[1])
            break
    off = max(0.0, st.d[a].get('held_h', ORANGE_CENTRE_M) - ORANGE_CENTRE_M)   # grip point above the object's bottom, beyond the calibrated 2.7 cm
    drop = 0.005 if st.d[a].get('held_top', 0) > 0.08 else 0.015                # tall things topple when dropped
    rel = [p[0], p[1], PG.GRASP_Z[a] + support + drop + off]
    # carry height: the held object's bottom must clear the support (a stack) by 2.5 cm
    travel = max(PG.Z_SAFE, PG.GRASP_Z[a] + support + 0.025 + off)
    above = [p[0], p[1], travel]
    try:
        cur = st.d[a].get('tcp')
        if cur and abs(cur[2] - travel) > 0.005:
            ex.goto(a, [cur[0], cur[1], travel])          # rise (or come down from a look pose) in place, then move across
        ex.goto(a, above)
        ex.goto(a, rel, grip=80)
        ex.goto(a, above)
    except (ValueError, RuntimeError) as e:
        return {m: {'code': 'UNREACHABLE', 'why': str(e)[:200]}}
    st.d[a].update(tcp=list(above), grip_m=PG.GRIP_MAX[a], holding=None)
    LAST_SEEN.pop(object, None)          # it moved; the next grasp of this name should not aim at the old spot
    cm = scene.g.left_to_cm(scene.g.arm_to_left(a, rel))
    out = {'code': 'OK', 'placed_at_cm': [round(float(v), 1) for v in cm], '_simulated': ex.dry,
           '_note': 'no post-release re-measure yet'}
    o = _RELAY.get(object)
    if o and o != a and o in scene.g.reachable_arms(scene.g.arm_to_left(a, rel)[:2]):
        out['next'] = ('%s is in the shared area; home the %s arm, then grasp it with the %s arm and finish the task '
                       'with the %s arm (the %s arm cannot reach the goal).' % (object, m, PG.OURS_TO_MODEL[o],
                                                                              PG.OURS_TO_MODEL[o], m))
    return {m: out}


def release(scene, st, ex, arm, **kw):
    a = _our_arm(arm)
    if a is None:
        return {'code': 'TOOL_ERROR', 'why': 'arm must be left or right'}
    m = PG.OURS_TO_MODEL[a]
    t = list(st.d[a]['tcp'])
    up = [t[0], t[1], min(max(t[2] + 0.08, PG.Z_SAFE), PG.SAFETY[a]['z'][1])]
    try:
        ex.goto(a, t, grip=80)
        ex.goto(a, up)
    except (ValueError, RuntimeError) as e:
        return {m: {'code': 'TOOL_ERROR', 'why': str(e)[:200]}}
    st.d[a].update(tcp=up, grip_m=PG.GRIP_MAX[a], holding=None)
    return {m: {'code': 'OK'}}


def home(scene, st, ex, arm='both', **kw):
    arms = ['left', 'right'] if str(arm).lower() == 'both' else [_our_arm(arm)]
    out = {}
    for a in arms:
        if a is None:
            return {'code': 'TOOL_ERROR', 'why': 'arm must be left, right or both'}
        ok = ex.home(a)
        if ok:
            st.d[a].update(tcp=list(HOME_TCP[a]), at_home=True)
        out[PG.OURS_TO_MODEL[a]] = {'code': 'OK' if ok else 'UNREACHABLE'}
    return out


RELAY_SPOTS_CM = [(0, -20), (0, -16), (0, -24), (-3, -20), (3, -20), (0, -28)]


def relay_handover(scene, st, ex, object, to):
    """handover through the table: the giver puts the object on a free spot both arms reach, goes home, and the
    receiver grasps it. The Piper wrist range (joint 5) does not let two top-down grippers meet in mid-air."""
    giver = next((a for a in ('left', 'right') if st.d[a]['holding'] == object), None)
    mt = PG.OURS_TO_MODEL[to]
    if giver is None:
        return {'code': 'NOT_HOLDING', 'why': 'no arm holds %s; grasp it first' % object}
    if giver == to:
        return {'code': 'TOOL_ERROR', 'why': 'the %s arm already holds %s' % (mt, object)}
    steps = []
    spot = None
    for X, Y in RELAY_SPOTS_CM:
        xyL = scene.g.cm_to_left([X, Y, 0])[:2]
        if set(scene.g.reachable_arms(xyL)) >= {'left', 'right'}:
            spot = [X, Y]
            r = place(scene, st, ex, PG.OURS_TO_MODEL[giver], object, 'table', 'on', spot)
            rr = list(r.values())[0] if r and 'code' not in r else r
            steps.append({'place_on_table': spot, 'code': rr.get('code')})
            if rr.get('code') == 'OK':
                break
            if rr.get('code') != 'BLOCKED':
                return {'code': rr.get('code'), 'why': 'handover: giver could not put %s down: %s' % (object, rr.get('why')), 'steps': steps}
            spot = None
    if spot is None:
        return {'code': 'BLOCKED', 'why': 'handover: no free spot in the shared area', 'steps': steps}
    _RELAY.pop(object, None)
    h = home(scene, st, ex, PG.OURS_TO_MODEL[giver])
    steps.append({'home': PG.OURS_TO_MODEL[giver], 'code': list(h.values())[0].get('code')})
    scene2 = Scene(scene.dir.rstrip('/') + '_handover', scene.g) if not ex.dry else scene
    g = grasp(scene2, st, ex, mt, object)
    gr = list(g.values())[0] if g and 'code' not in g else g
    steps.append({'receiver_grasp': mt, 'code': gr.get('code')})
    if gr.get('code') != 'OK':
        return {'code': gr.get('code'), 'why': 'handover: %s was put down at %s cm but the %s arm could not grasp it: %s'
                % (object, spot, mt, gr.get('why')), 'steps': steps}
    return {mt: {'code': 'OK', 'handover': 'through the table', 'via_cm': spot, 'now_holding': object,
                 'from': PG.OURS_TO_MODEL[giver]}, 'steps': steps}


NEAR_CM = 12.0            # near(a, b): centres closer than this in table xy
ON_TABLE_BOTTOM_CM = 2.5  # on_table(a): lowest visible points of a at most this high above the table


def _all_boxes(scene, name, min_points=40):
    """every visible instance of name as {center, size, top_z, bottom_z} (table cm); same gates as locate()."""
    prompt = getattr(scene, 'desc', {}).get(name) or sam3.to_prompt(name)
    hs = scene.seg([prompt]).get(prompt) or []
    top = max([float(h['score']) for h in hs] or [0.0])
    out = []
    for h in hs:
        if float(h['score']) < 0.6 * top:
            continue
        P = scene.points_left(h['mask'])
        if len(P) < min_points:
            continue
        C = scene.g.left_to_cm(P)
        lo, hi = np.percentile(C, 1, 0), np.percentile(C, 99, 0)
        out.append({'center': [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2], 'size': [hi[0] - lo[0], hi[1] - lo[1]],
                    'top_z': float(hi[2]), 'bottom_z': float(lo[2])})
    return out


def _on_xy(A, Bs):
    """footprint test only: A's centre over any B (plates: inside 80% of the radius)."""
    for B in Bs:
        d = np.abs(np.subtract(A['center'], B['center']))
        if min(B['size']) > 2 * max(A['size']):
            if (d[0] / (B['size'][0] / 2)) ** 2 + (d[1] / (B['size'][1] / 2)) ** 2 <= 0.8 ** 2:
                return True
        elif d[0] <= max(B['size'][0] / 2, 2.5) and d[1] <= max(B['size'][1] / 2, 2.5):
            return True
    return False


def _on_table(scene, name, A):
    if A['bottom_z'] > ON_TABLE_BOTTOM_CM:
        return False, 'bottom of %s is %.1f cm above the table' % (name, A['bottom_z'])
    for n in TASK_OBJECTS:
        if n == name:
            continue
        for B in _all_boxes(scene, n):
            if B['top_z'] >= A['top_z']:
                continue                                    # only something lower than a can be under it
            d = np.abs(np.subtract(A['center'], B['center']))
            if d[0] < B['size'][0] / 2 and d[1] < B['size'][1] / 2:
                return False, '%s sits over %s' % (name, n)
    return True, 'bottom %.1f cm above the table, nothing under it' % A['bottom_z']


def _check(scene, st, pred, args):
    """True / False / None (cannot judge); may return (ok, why). With several instances of a name, the check
    passes if any instance satisfies it (the placed one need not be the top SAM3 match)."""
    if pred == 'on_table' and len(args) == 1:
        As = _all_boxes(scene, args[0])
        if not As:
            return None, '%s not visible' % args[0]
        rs = [_on_table(scene, args[0], A) for A in As]
        return next((r for r in rs if r[0]), rs[0])
    if pred == 'near' and len(args) == 2:
        As, Bs = _all_boxes(scene, args[0]), _all_boxes(scene, args[1])
        if not (As and Bs):
            return None, 'not visible: %s' % ', '.join(n for n, X in zip(args, (As, Bs)) if not X)
        d = min(float(np.hypot(A['center'][0] - B['center'][0], A['center'][1] - B['center'][1])) for A in As for B in Bs)
        return d < NEAR_CM, 'centres %.1f cm apart (near means < %.0f cm)' % (d, NEAR_CM)
    if pred in ('on', 'in') and len(args) == 2:
        As, Bs = _all_boxes(scene, args[0]), _all_boxes(scene, args[1])
        if not (As and Bs):
            return None, 'not visible: %s' % ', '.join(n for n, X in zip(args, (As, Bs)) if not X)
        best = None
        for A in As:
            for B in Bs:
                d = np.abs(np.subtract(A['center'], B['center']))
                # a stacked object hides most of its support from the top camera, so allow at least 2.5 cm
                tol = [max(B['size'][0] / 2, 2.5), max(B['size'][1] / 2, 2.5)]
                above = A['bottom_z'] >= B['top_z'] - 1.5 if pred == 'on' else True
                ok = d[0] <= tol[0] and d[1] <= tol[1] and above
                if not ok and min(B['size']) > 2 * max(A['size']):
                    # wide flat support (plate / tray): its top_z is the rim, and a block on it hides the
                    # plate surface. On = centre well inside the round footprint
                    e = (d[0] / (B['size'][0] / 2)) ** 2 + (d[1] / (B['size'][1] / 2)) ** 2
                    ok = e <= 0.8 ** 2
                    if ok:
                        why = 'centre of %s inside %s (%.0f%% of its radius)' % (args[0], args[1], 100 * e ** 0.5)
                        left = [A2 for A2 in As if A2 is not A and not _on_xy(A2, Bs)]
                        if left:
                            why += '; NOTE: %d other %s %s NOT on %s yet' % (len(left), args[0], 'is' if len(left) == 1 else 'are', args[1])
                        return True, why
                why = 'xy offset %.1f, %.1f cm; bottom of %s %.1f cm, top of %s %.1f cm' % (
                    d[0], d[1], args[0], A['bottom_z'], args[1], B['top_z'])
                if ok:
                    # several objects share the name: say how many are elsewhere, so done is not called early
                    left = [A2 for A2 in As if A2 is not A and not _on_xy(A2, Bs)]
                    if left:
                        why += '; NOTE: %d other %s %s NOT on %s yet' % (len(left), args[0], 'is' if len(left) == 1 else 'are', args[1])
                    return True, why
                best = best or (False, why)
        return best
    if pred in ('holding',):
        a = _our_arm(args[0])
        return a is not None and st.d[a]['holding'] == args[1]
    if pred == 'released':
        a = _our_arm(args[0])
        return a is not None and st.d[a]['holding'] is None
    return None


def done(scene, st, checks=None, terminal=True):
    res = []
    for c in checks or []:
        if not c:
            continue
        ok = _check(scene, st, c[0], c[1:])
        r = {'check': c}
        if isinstance(ok, tuple):
            ok, r['why'] = ok
        r['ok'] = ok
        res.append(r)
    passed = all(r['ok'] is not False for r in res)
    return {'checks': res, 'code': 'OK' if passed else 'NOT_DONE', '_terminal': terminal and passed}


def dispatch(call, scene, st, ex):
    name = str(call.get('name') or '')
    A = dict(call.get('arguments') or {})
    if name == 'locate':
        return locate(scene, A.get('objects') or [], A.get('descriptions'))
    if name == 'grasp':
        return grasp(scene, st, ex, A.get('arm'), A.get('object'), A.get('part'), xy=A.get('xy'))
    if name == 'place':
        rest = {k: v for k, v in A.items() if k not in ('arm', 'object', 'ref', 'relation', 'xy')}
        return place(scene, st, ex, A.get('arm'), A.get('object'), A.get('ref'), A.get('relation') or 'on', A.get('xy'), **rest)
    if name == 'release':
        return release(scene, st, ex, A.get('arm'))
    if name == 'home':
        return home(scene, st, ex, A.get('arm', 'both'))
    if name in ('done', 'verify'):
        if A.get('checks') and not ex.dry:
            # an empty arm left above the table hides objects from the head camera:
            # send idle arms home and take a fresh look before judging
            idle = [x for x in ('left', 'right') if not st.d[x].get('at_home') and not st.d[x].get('holding')]
            if idle:
                home(scene, st, ex, idle[0] if len(idle) == 1 else 'both')
                scene = Scene(scene.dir.rstrip('/') + '_verify', scene.g)
        return done(scene, st, A.get('checks'), terminal=(name == 'done'))
    if name == 'give_up':
        return {'_terminal': True, 'reason': A.get('reason')}
    if name == 'handover' and _our_arm(A.get('to_arm')) and A.get('object'):
        return relay_handover(scene, st, ex, A['object'], _our_arm(A.get('to_arm')))
    if name in NOT_IMPL:
        return {'code': 'NOT_IMPLEMENTED', 'why': '%s: %s%s' % (name, NOT_IMPL[name], shared_hint() if name in ('handover', 'move') else '')}
    return {'code': 'UNKNOWN_TOOL', 'why': 'unknown tool %r' % name}


def public(r):
    if isinstance(r, dict):
        return {k: public(v) for k, v in r.items() if not str(k).startswith('_')}
    if isinstance(r, list):
        return [public(v) for v in r]
    return r
