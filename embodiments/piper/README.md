# TinyAstral on the AgileX Piper dual-arm

This directory runs TinyAstral-4B on a real **AgileX Piper dual-arm** setup with three RGB-D cameras (one head
camera behind the robot, one on each wrist) and SAM3 for segmentation. The planner is the released student with the
bimanual harness <i>H</i>\* system prompt, byte for byte; there is no training or fine-tuning on data from this
robot. Everything that is specific to the robot sits outside the model:

* **calibration** of the three cameras against the two arms, from a printed ChArUco board and a few grasps;
* a **tool layer** that turns each tool call of the planner (`locate`, `grasp`, `place`, `handover`, `verify`,
  `done`, ...) into Piper motions and returns results in the format the planner was trained on.

The planner was served on **Huawei Ascend Atlas A2** (SGLang, [serving/](../../serving/)); any OpenAI-compatible
endpoint works. Each example episode in [examples/episodes/](examples/episodes/) ships its camera snapshots and a
recorded video; the videos are also on the
<a href="https://garfield-kh.github.io/TinyAstral/#real">project homepage</a>.

```
embodiments/piper/
  README.md
  requirements.txt         host-side Python packages
  piper_config.py          config / calibration / work-directory lookup (host and robot side)
  config/
    piper.example.json     machine-specific settings: cameras, CAN channels, safety boxes, grasp heights, poses
  adapter/                 host side: episode loop, tool layer, perception, motion
    run_episode.py         episode loop: snapshot -> planner -> one tool call -> execute -> result
    piper_tools.py         tool layer (locate, grasp, place, release, home, handover, verify, done, give_up)
    piper_geom.py          head camera -> arm frames -> TinyAstral table frame; reach and shared area
    astral_client.py       planner requests in the H* format; SYSTEM read from harness/bimanual/planner.py
    sam3_client.py         client of perception/sam3_srv.py (/seg)
    rgbd_locate.py         SAM3 mask + aligned depth -> 3-D object centre
    wrist_locate.py        grasp target from the wrist camera at a hover pose
    goto.py                Cartesian move in <= 5 cm chunks at a fixed top-down orientation
    cart.py, transport.py  one robot-side call; local or ssh execution on the robot host
    sam_log.py             runtime log of every SAM3 call (masks, candidates, the one used)
  calibration/             ChArUco board, hand-eye, head camera, wrist top-down, table plane
  robot_side/              runs on the robot host (pyAgxArm over socketcan, Orbbec SDK)
    piper_io.py            connect / feedback / fault check / enable / disable
    piper_cart.py          one Cartesian step + gripper, inside the safety box
    piper_jmove.py         joint-space move with a forward-kinematics height check
    piper_gripper.py       gripper status / reset
    snapshot.sh            latest colour + depth frame of the three cameras, as a tar stream
    ob_depth_dump.c        Orbbec SDK v1 depth streamer (atomic per-camera files)
    depth_loop.sh, depth_watchdog.sh, record_frames.py
  examples/
    calibration/           the calibration of the robot the runs were recorded on
    episodes/              four recorded episodes: text logs, camera snapshots, video
```

## How it works

<details>
<summary><b>Episode loop</b></summary>

<br>

`adapter/run_episode.py` runs one episode. At every step it takes a snapshot of the three cameras (colour JPEG,
depth frame and the robot clock), sends the head, left-wrist and right-wrist images (320×240) and the text turn to the
planner, parses one tool call from the reply, executes it and sends the result back in the next turn:

```
Result of grasp: {"right": {"code": "OK", "grasp": "top-down", "grasp_point_cm": [40.3, -7.8, 4.1], "approach": "top-down", "finger_opening": 0.338, "lift_test": "held at 22 cm", "attempts": 1}}
Arms: left: gripper at [-30.3, -36.8, 7.1] cm, opening 98%, holding nothing; right: gripper at [40.1, -7.8, 9.3] cm, opening 34%, holding pink block.
Calls used: 1/20.
```

The request format is that of the bimanual harness: no `tools` field (the tool list is the system prompt), reasoning
stripped from earlier assistant turns, images only in the latest two user turns. Positions are in the TinyAstral
table frame (cm; +x to the robot's right, +y away from the robot, z above the table), built so that the two arm bases
sit where they are in the simulator (base line at y = -42 cm, midpoint at x = 0). `--resume` continues an interrupted
run from its `log.json`; `--calls` replays hand-written calls without a planner; `--replay` takes the snapshots of an
archived run instead of the robot.

</details>

<details>
<summary><b>Tool layer</b></summary>

<br>

| tool | on the Piper |
|---|---|
| `locate` | SAM3 on the head image, lifted to 3-D with the aligned depth; centre, size and top height in table cm, and which arm can reach the object (`reachable_by`). Several instances of one name are listed with their positions and supports. |
| `grasp` | Top-down only. Coarse position from the head camera, then up to two looks with the wrist camera from a hover pose (a correction larger than 6 cm is rejected as a different object); tall objects are grasped at their top-face centre. Refused when the object is wider than the gripper, out of reach, or the other arm is in the way. Empty grasps are detected from the finger opening and, for tall objects, by checking with the head camera that the object has left its place. |
| `place` | `on` / `in` / `left_of` / `right_of` / `front_of` / `behind` a reference, or `table` at `xy`. The target spot is checked for other task objects; before releasing on a reference the wrist camera looks at it again. When the holding arm cannot reach the spot, the result says which arm can and where the shared area is. |
| `handover` | Through the table: the holding arm puts the object down on a free spot that both arms reach, goes home, a new snapshot is taken and the other arm grasps the object. |
| `verify`, `done` | `on`, `in`, `near`, `on_table`, `holding`, `released`, judged from head-camera depth after moving idle arms out of the head camera's view. |
| `home`, `release`, `give_up` | High pose, then joint zero (out of the head camera's view); open in place and rise; end the episode. |

Tools and arguments that need motions not wired on the Piper (`push`, `pour`, `articulate`, `move`, part grasps,
re-orienting placements, ...) return `NOT_IMPLEMENTED` with the reason; nothing is reported as done that was not done.

Each arm reaches only part of the table; with the example calibration the area both arms reach is about table
x -5..6 cm, y -40..-2 cm, and the results of `place` and `handover` state it.

</details>

<details>
<summary><b>Motion and safety</b></summary>

<br>

* Every Cartesian target is checked against a per-arm safety box (config `safety`) on the host and again on the robot
  (`robot_side/piper_cart.py`); one robot-side step is at most 6 cm.
* `goto.py` moves in chunks of at most 5 cm, sideways only at the travel height `z_safe`, and stops if a chunk is
  not reached, a target exceeds a joint limit, or any joint changes by more than 30° within one chunk.
* Joint moves (`robot_side/piper_jmove.py`) check the forward-kinematics height of the whole interpolated path before
  moving; the motors are enabled first.
* A step stops when the head depth frame is older than 2 s; the wrist look refuses depth older than 2 s.
* Every Cartesian step has a 25 s limit on the robot and a 45 s limit around the call; joint moves have 90 s.
* A latched gripper fault (the fingers freeze part-way, which reads like a held object) is detected after a grasp,
  reset, and reported so that the planner grasps again.

</details>

## Setup

<details>
<summary><b>Robot host</b></summary>

<br>

1. Copy `embodiments/piper/` to the robot host (default location over ssh: `~/tinyastral_piper`).
2. Install AgileX [`pyAgxArm`](https://github.com/agilexrobotics/pyAgxArm) and `python-can`, and bring up one CAN
   interface per arm, e.g. `sudo ip link set can0 up type can bitrate 1000000`. Write the channel of each arm
   into the config (`arms.left.can`, `arms.right.can`); `python3 robot_side/piper_io.py status left` checks it.
3. Colour frames: an HTTP service on the robot host that returns the latest JPEG of a camera by serial number
   (config `robot.frame_url`, default `http://127.0.0.1:8080/frame/{serial}.jpg`).
4. Depth: build the streamer against Orbbec SDK v1 (tested with v1.10.37) and keep it running:

   ```bash
   cd robot_side
   gcc -O2 -o ob_depth_dump ob_depth_dump.c -I$ORBBEC_SDK/include -L$ORBBEC_SDK/lib -lOrbbecSDK -Wl,-rpath,$ORBBEC_SDK/lib
   setsid nohup ./depth_loop.sh &          # restarts the streamer when it exits; writes robot_side/depth_live/
   setsid nohup ./depth_watchdog.sh 15 &   # restarts it when a camera's depth stops updating for 15 s
   ```

</details>

<details>
<summary><b>Host</b></summary>

<br>

```bash
pip install -r embodiments/piper/requirements.txt
cp embodiments/piper/config/piper.example.json embodiments/piper/config/piper.json   # then edit: camera serials, CAN, ...
export PIPER_SSH_HOST=user@robot-host            # leave unset to run everything on the robot host (PIPER_TRANSPORT=local)
export PIPER_CALIB_DIR=embodiments/piper/calib   # written by the calibration below
export TINYASTRAL_URL=http://127.0.0.1:8000/v1   # planner (serving/), served as "qwen"
export SAM3_URL=http://127.0.0.1:8134            # perception/sam3_srv.py
```

| variable | meaning | default |
|---|---|---|
| `PIPER_CONFIG` | config file | `config/piper.json`, else `config/piper.example.json` |
| `PIPER_TRANSPORT` | `local` or `ssh` | `ssh` if `PIPER_SSH_HOST` is set |
| `PIPER_SSH_HOST`, `PIPER_SSH_OPTS` | ssh destination of the robot host, extra ssh options | |
| `PIPER_ROBOT_DIR` | `embodiments/piper` on the robot host | this checkout (local), `~/tinyastral_piper` (ssh) |
| `PIPER_ROBOT_PYTHON` | Python with `pyAgxArm` on the robot host | config `robot.python` |
| `PIPER_CALIB_DIR`, `PIPER_WORK_DIR` | calibration results; scratch snapshots | `calib/`, `work/` |
| `TINYASTRAL_URL`, `SAM3_URL` | planner and SAM3 endpoints | `:8000/v1`, `:8134` |

</details>

## Calibration

<details>
<summary><b>Steps</b></summary>

<br>

The config holds the quantities measured by hand: the safety box of each arm, the gripper reading when fully open
(`grip_max`), the high pose and joint zero (`high_q`, `home_q`), the parking pose, and the top-down grasp
orientation and height (`grasp_rpy`, `grasp_z`, measured on an orange-sized object). The scripts below compute the
rest into `$PIPER_CALIB_DIR`; run them from `calibration/`.

1. **Board.** `python3 make_board.py` renders the ChArUco board (8×5 squares of 30 mm, 22 mm markers,
   `DICT_5X5_100`); print it at 100% and lay it flat on the table where both wrist cameras can see it and both arms
   reach. `python3 check_board.py SNAPDIR` lists the corners each camera sees.
2. **Hand-eye and head camera, per arm.** `python3 handeye.py prep ARM`, then `python3 handeye.py collect ARM`: the
   arm views the board with its wrist camera from 16 poses around top-down; each sample stores the flange pose and the
   board pose in the wrist and head cameras. `python3 handeye.py solve ARM` gives the flange-to-wrist-camera transform
   (`cv2.calibrateHandEye`) and, through the board, the head-camera-to-base transform (`he_ARM.json`).
   `python3 arm_to_arm.py` prints the transform between the two bases.
3. **Grasp offset, per arm.** `python3 grasp_samples.py ARM X1,Y1 X2,Y2 ...` puts a held object down at 3-8 points,
   measures it with the head camera from a parking pose and grasps it again. `python3 write_head_targets.py` writes
   `T_top2ARM.json`: head camera -> flange target for a top-down grasp (hand-eye transform plus the median grasp
   offset; `xy_res_mm` lists the residual of each sample).
4. **Wrist camera for top-down grasps, per arm.** With the object at a known flange target,
   `python3 wrist_topdown.py collect ARM TX TY` hovers over it at 12 positions and measures it with the wrist
   camera; `python3 wrist_topdown.py solve ARM` fits the affine map from wrist measurement to grasp target
   (`T_wrist_ARM.json`, with its leave-one-out error).
5. **Table plane.** `python3 fit_table.py SNAPDIR --write` refits the plane from the head depth (both arms at joint
   zero, clear table).

`examples/calibration/` holds the results of the robot the example runs were recorded on (camera serials replaced by
placeholders); they show the format and the order of magnitude and apply to that robot only.

</details>

## Running an episode

```bash
cd embodiments/piper/adapter
python3 run_episode.py --task "Move both blocks onto the purple plate." \
    --objects "pink block,green block,black plate,purple plate" --steps 20            # dry
python3 run_episode.py ... --live                                                     # moves the arms
```

Dry mode takes real snapshots and runs the real perception, but only prints the arm commands and simulates the
results of motions. Runs are written to `runs/piper/<date_time>/` (or `--out`; `$TINYASTRAL_OUT` moves `runs/`).

`--objects` lists the task objects (shown to the planner, and used by `place` to check that a target spot is free).
Each run directory holds `log.json` (per step: the call, the raw planner reply, the result shown to the planner, the
robot commands, the arm states and depth ages), the snapshots `snapNN/`, `state.json`, and `sam_calls.jsonl` with the
SAM3 masks in `sam/`.

## Example runs

`examples/episodes/` holds four recorded episodes. Each directory has `episode.out` (console output with the
planner's reasoning, each call, the robot commands and each result), `log.json`, `task.json` (task, objects and
command line), `snapshots/` with the colour images of every snapshot the episode took (`snapNN/` per step,
`head.jpg`, `left_wrist.jpg`, `right_wrist.jpg` at 640×480; `snapNN_handover/`, `snapNN_park/` and `snapNN_verify/`
are the extra snapshots taken inside a tool call), and `video.mp4`, the recorded video of the episode with the
planner's reasoning, the calls and the SAM3 detections overlaid. Depth frames and SAM3 masks are not included. The
videos are also on the <a href="https://garfield-kh.github.io/TinyAstral/#real">project homepage</a>.

| episode | task | tool calls | |
|---|---|---|---|
| `orange_on_black_plate` | "Put the orange on the black plate." | 3 | one arm |
| `pink_block_to_table` | "Take a pink block off the purple plate and put it on the table next to the orange." | 6 | one arm, head-camera estimate refined by the wrist camera |
| `both_blocks_to_purple_plate` | "Move both blocks onto the purple plate." | 10 | one relay through the table (`place` in the shared area, `home`, `grasp` with the other arm) |
| `cross_sort_two_plates` | "Put the green block on the black plate and the pink block on the purple plate." | 20 | three `handover` calls through the table |

Over the four episodes the planner made 39 tool calls: `place` 14, `grasp` 9, `done` 5, `home` 3, `handover` 3,
`locate` 2, `verify` 2, `move` 1 (answered `NOT_IMPLEMENTED`).

In `cross_sort_two_plates` the connection to the robot host dropped during the third call (step 2), so that `place`
returned `goto failed`. The episode was continued with `--resume` on the same history (the `resumed after 3 logged
steps` line in `episode.out`); the gap of about 14 minutes is cut from the video and marked "Pause removed".

## Checks without the robot

```bash
python tests/equiv_piper.py                      # SYSTEM length / md5 and the request format
PIPER_CONFIG=... PIPER_CALIB_DIR=... python tests/equiv_piper.py --run-dir RUN     # offline replay of a recorded run
```

The replay serves the run's recorded planner replies and SAM3 masks from a local stub and re-runs the episode in dry
mode from its archived snapshots; see the docstring of [tests/equiv_piper.py](../../tests/equiv_piper.py).
