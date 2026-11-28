"""Hand-eye + head calibration from the printed ChArUco board (8x5, 30/22 mm, DICT_5X5_100) lying flat on the table.

prep ARM    : move the arm from joint zero to the high pose (top-down wrist above the table).
collect ARM : the arm looks at the board with its wrist camera from N poses (positions and tilts around top-down).
              Each sample stores the flange pose (cart --dry) and the board pose seen by the wrist and head cameras.
              Aiming uses an existing T_top2ARM.json if there is one, else --centre (board centre, arm frame, m).
solve ARM   : cv2.calibrateHandEye -> T_flange_wrist (6-DoF);
              board in base = T_base_flange @ T_flange_wrist @ T_wrist_board (averaged);
              T_base_head = T_base_board @ inv(T_head_board).   Writes $PIPER_CALIB_DIR/he_ARM.json.

    python3 handeye.py prep right
    python3 handeye.py collect right [--n 16] [--centre 0.20,0.30]
    python3 handeye.py solve right
"""
import argparse, json, os
import numpy as np
import cv2

import calib_common as K

TOP, WR = K.C.cameras()
BASE_RPY = {a: tuple(float(v) for v in s.split(',')) for a, s in K.C.load()['grasp_rpy'].items()}
D, BOARD = K.board()
DET = cv2.aruco.CharucoDetector(BOARD)
BOARD_CENTRE = np.array([0.12, 0.075, 0.0])


def board_pose(snap, serial, min_corners=8):
    im = cv2.imread(os.path.join(snap, serial + '.jpg'))
    p = json.load(open(os.path.join(snap, serial + '.param.json')))['rgb']
    Km = np.array([[p['fx'], 0, p['cx']], [0, p['fy'], p['cy']], [0, 0, 1]])
    dist = np.array([p['k'][0], p['k'][1], p['p'][0], p['p'][1], p['k'][2]])
    cc, ci, _, _ = DET.detectBoard(im)
    if ci is None or len(ci) < min_corners:
        return None
    obj = BOARD.getChessboardCorners()[ci.ravel()]
    ok, rv, tv = cv2.solvePnP(obj, cc, Km, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rv, tv, Km, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - cc.reshape(-1, 2), axis=1).mean())
    R, _ = cv2.Rodrigues(rv)
    return {'R': R.tolist(), 't': tv.ravel().tolist(), 'n': int(len(ci)), 'reproj_px': round(err, 2)}


def to_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def prep(a):
    import piper_tools as T
    print(T.Exec(dry=False).jmove(a.arm, T.HIGH_Q[a.arm]))


def collect(a):
    out = K.cal('he_%s.jsonl' % a.arm)
    snap = a.head_snap or K.snapshot('he_%s_head' % a.arm)
    hb = board_pose(snap, TOP)
    if hb is None:
        raise SystemExit('head camera does not see the board')
    if a.centre:
        ctr = np.array([float(v) for v in a.centre.split(',')] + [0.0])[:3]
    else:
        import piper_geom as PG
        c = to_T(np.array(hb['R']), hb['t']) @ np.r_[BOARD_CENTRE, 1]
        ctr = PG.Geom().cam_to_arm(a.arm, c[:3])           # board centre in the arm frame (previous calibration; aiming only)
    print('board centre (arm frame, approx)', np.round(ctr, 3).tolist(), flush=True)
    rng = np.random.default_rng(1)
    base = np.array(BASE_RPY[a.arm])
    poses = []
    for k in range(a.n):
        if k == 0:
            d, rp = np.zeros(3), np.zeros(3)
        else:
            d = np.r_[rng.uniform(-0.05, 0.05, 2), rng.uniform(0.0, 0.05)]
            rp = np.r_[rng.uniform(-12, 12), rng.uniform(-14, 14), rng.uniform(-25, 25)]
        poses.append((d, rp))
    n = 0
    for d, rp in poses:
        # the wrist camera sits ~6 cm behind the fingers (-x side in the image); aim the flange slightly toward the robot
        p = [float(ctr[0]) - 0.06 + d[0], float(ctr[1]) + d[1], a.z0 + d[2]]
        rpy = base + rp
        rpy = (rpy + 180.0) % 360.0 - 180.0
        rpy[0] = 180.0 if abs(rpy[0] + 180.0) < 1e-6 else rpy[0]
        r = K.goto(a.arm, p[0], p[1], p[2], rpy='%.1f,%.1f,%.1f' % tuple(rpy), check=False)
        if r is None:
            print('skip', np.round(p, 3).tolist(), np.round(rpy, 1).tolist(), flush=True)
            continue
        st = K.cart_dry(a.arm)
        tag = 'he_%s_%02d' % (a.arm[0], n)
        sd = K.snapshot(tag)
        wb = board_pose(sd, WR[a.arm])
        hb2 = board_pose(sd, TOP)
        rec = {'end': st['end'], 'joints': st.get('joints_deg'), 'wrist_board': wb, 'head_board': hb2, 'tag': tag}
        open(out, 'a').write(json.dumps(rec) + '\n')
        print(json.dumps({'end': [round(v, 4) for v in st['end']], 'wrist_n': wb and wb['n'],
                          'wrist_px': wb and wb['reproj_px'], 'head_n': hb2 and hb2['n']}), flush=True)
        n += 1
    print('done', n, flush=True)


def euler(rx, ry, rz, conv):
    from scipy.spatial.transform import Rotation as Ro
    return Ro.from_euler(conv, [rx, ry, rz], degrees=True).as_matrix()


def solve(a):
    S = [json.loads(l) for l in open(K.cal('he_%s.jsonl' % a.arm))]
    S = [r for r in S if r['wrist_board'] and r['wrist_board']['reproj_px'] < 1.5]
    heads = [board_pose(a.head_snap, TOP)] if a.head_snap else [r['head_board'] for r in S if r['head_board']]
    heads = [h for h in heads if h]
    if not heads:
        raise SystemExit('no head-camera view of the board: pass --head-snap DIR (a snapshot with the arms out of view)')
    best = None
    for conv in ('xyz', 'XYZ', 'zyx', 'ZYX'):
        Rg = [euler(*r['end'][3:], conv) for r in S]
        tg = [np.array(r['end'][:3]) for r in S]
        Rc = [np.array(r['wrist_board']['R']) for r in S]
        tc = [np.array(r['wrist_board']['t']) for r in S]
        for meth in (cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_DANIILIDIS):
            R, t = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=meth)
            X = to_T(R, t.ravel())
            Bs = [to_T(Rg[i], tg[i]) @ X @ to_T(Rc[i], tc[i]) for i in range(len(S))]
            P = np.array([B @ np.r_[BOARD_CENTRE, 1] for B in Bs])[:, :3]
            spread = np.linalg.norm(P - np.median(P, 0), axis=1) * 1000
            score = float(np.median(spread))
            if best is None or score < best[0]:
                best = (score, conv, meth, X, Bs, spread)
    score, conv, meth, X, Bs, spread = best
    print('n %d  euler %s  method %d  board-centre spread mm: median %.1f max %.1f' % (len(S), conv, meth, score, spread.max()))
    keep = spread < max(5.0, 3 * score)
    # average board pose in base
    from scipy.spatial.transform import Rotation as Ro
    Rb = Ro.from_matrix(np.array([B[:3, :3] for B, k in zip(Bs, keep) if k])).mean().as_matrix()
    tb = np.mean([B[:3, 3] for B, k in zip(Bs, keep) if k], 0)
    T_base_board = to_T(Rb, tb)
    Rh = Ro.from_matrix(np.array([h['R'] for h in heads])).mean().as_matrix()
    th = np.mean([h['t'] for h in heads], 0)
    T_head_board = to_T(Rh, th)
    T_base_head = T_base_board @ np.linalg.inv(T_head_board)
    print('flange->wrist cam t (m)', np.round(X[:3, 3], 4).tolist(), ' cam z-axis in flange', np.round(X[:3, 2], 3).tolist())
    print('head n views %d, head board reproj px %s' % (len(heads), [h['reproj_px'] for h in heads[:5]]))
    print('board normal in base', np.round(Rb[:, 2], 3).tolist(), ' board origin', np.round(tb, 4).tolist())
    json.dump({'arm': a.arm, 'euler': conv, 'method': int(meth), 'n': int(keep.sum()),
               'T_flange_wrist': X.tolist(), 'T_base_board': T_base_board.tolist(), 'T_head_board': T_head_board.tolist(),
               'T_base_head': T_base_head.tolist(), 'board_spread_median_mm': round(score, 2),
               'board_spread_max_mm': round(float(spread[keep].max()), 2)},
              open(K.cal('he_%s.json' % a.arm), 'w'), indent=1)


ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=('prep', 'collect', 'solve')); ap.add_argument('arm', choices=('left', 'right'))
ap.add_argument('--n', type=int, default=16); ap.add_argument('--head-snap'); ap.add_argument('--z0', type=float, default=0.24)
ap.add_argument('--centre', help='board centre in the arm frame "x,y" (m), when there is no previous calibration')
a = ap.parse_args()
{'prep': prep, 'collect': collect, 'solve': solve}[a.cmd](a)
