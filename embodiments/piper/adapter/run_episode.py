#!/usr/bin/env python3
"""TinyAstral-4B episode loop on the Piper dual arm.

    python3 run_episode.py --task "Put the orange on the purple plate." \
        --objects "orange,purple plate,black plate" --steps 20           # dry (default)
    python3 run_episode.py ... --calls calls.json                         # hand-written calls, no model
    python3 run_episode.py ... --replay RUN_DIR                           # offline: snapshots of an archived run
    python3 run_episode.py ... --live                                     # REALLY moves the arms

Each step: snapshot of the three cameras -> three images + text -> planner -> parse one tool call -> execute ->
the result goes back to the planner. The planner is any OpenAI-compatible endpoint ($TINYASTRAL_URL) serving a
TinyAstral student; the request format and system prompt are those of the bimanual harness H* (astral_client.py).

Dry mode: snapshots and perception are real (read-only), arm commands are only
printed, grasp/place results are simulated as OK so the model can keep going.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import astral_client as AP  # noqa: E402  (request format, parse)
import piper_config as C    # noqa: E402
import piper_geom as PG     # noqa: E402
import piper_tools as T     # noqa: E402


def result_body(name, res, arms, k, cap):
    res = T.public(res)
    s = json.dumps(res, ensure_ascii=False, separators=(', ', ': '))
    return 'Result of %s: %s\n%s\nCalls used: %d/%d.' % (name, s, arms, k, cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True)
    ap.add_argument('--objects', required=True)
    ap.add_argument('--steps', type=int, default=20, help='tool-call budget; the model sees it as Calls used k/steps')
    ap.add_argument('--live', action='store_true', help='really move the arms')
    ap.add_argument('--calls', help='JSON list of tool calls to use instead of the model')
    ap.add_argument('--url', default=os.environ.get('TINYASTRAL_URL', 'http://127.0.0.1:8000/v1'))
    ap.add_argument('--model', default='qwen')
    ap.add_argument('--grip-force', default='1.0')
    ap.add_argument('--resume', action='store_true', help='continue the run in --out: replay its log.json into the chat, keep state.json')
    ap.add_argument('--replay', help='archived run directory: take snapshot snapNN of step NN from it instead of the robot (dry only)')
    ap.add_argument('--out', default=os.path.join(os.environ.get('TINYASTRAL_OUT') or os.path.join(C.REPO, 'runs'), 'piper',
                                                  time.strftime('%Y%m%d_%H%M%S')))
    a = ap.parse_args()
    if a.replay:
        if a.live:
            raise SystemExit('--replay is dry only')
        T.REPLAY_DIR = os.path.abspath(a.replay)
    os.makedirs(a.out, exist_ok=True)
    os.environ['SAM_LOG_DIR'] = os.path.abspath(a.out)     # every SAM3 call -> <out>/sam_calls.jsonl + sam/
    g = PG.Geom()
    st = T.State(os.path.join(a.out, 'state.json'))
    ex = T.Exec(dry=not a.live, grip_force=a.grip_force)
    if a.live:
        st.read_live()
    objects = [s.strip() for s in a.objects.split(',') if s.strip()]
    T.TASK_OBJECTS[:] = objects
    print('mode %s | right arm frame from %s | model %s' % ('LIVE' if a.live else 'DRY', g.right_source,
                                                            'hand-written' if a.calls else a.url), flush=True)
    script = json.load(open(a.calls)) if a.calls else None
    msgs = [{'role': 'system', 'content': AP.load_system()}]
    log = []
    body = None
    k0 = 0
    if a.resume:
        # continue an interrupted run; the model gets the same history it had (images from the old snapshots)
        log = json.load(open(os.path.join(a.out, 'log.json')))
        for j, L in enumerate(log):
            jj = j
            while jj > 0 and not os.path.isdir(os.path.join(a.out, 'snap%02d' % jj)):
                jj -= 1                                    # a step logged by hand has no snapshot: reuse the last one
            sc = T.Scene(os.path.join(a.out, 'snap%02d' % jj), g, take=False)
            if j == 0:
                body = AP.body_first_turn(a.task, objects, L['arms'], cap=a.steps)
            msgs.append(AP.user_turn(body, [AP.to_jpeg_b64(im) for im in sc.images()]))
            AP.append_assistant(msgs, L['raw'] if L['raw'] is not None else '<tool_call>%s</tool_call>' % json.dumps(L['call']))
            body = result_body(L['call']['name'], L['result'], st.arms_line(g), j + 1, a.steps)
        k0 = len(log)
        for arm in ('left', 'right'):
            ex.stowed[arm] = bool(st.d[arm].get('at_home'))
        print('resumed after %d logged steps; state %s' % (k0, {x: st.d[x].get('holding') for x in st.d}), flush=True)
    for k in range(k0, a.steps):
        scene = T.Scene(os.path.join(a.out, 'snap%02d' % k), g)
        print('\n=== step %d  top depth age %s ms (fresh=%s), wrist ages %s' % (
            k, scene.age_ms.get(T.TOP), scene.fresh(), {x: scene.age_ms.get(s) for x, s in T.WRIST.items()}), flush=True)
        if not scene.fresh():
            print('STOP: top depth frame older than %d ms' % T.FRESH_MS)
            break
        arms = st.arms_line(g)
        if k == 0:
            body = AP.body_first_turn(a.task, objects, arms, cap=a.steps)
        imgs = [AP.to_jpeg_b64(im) for im in scene.images()]
        msgs.append(AP.user_turn(body, imgs))
        if script is not None:
            if k >= len(script):
                break
            call, raw, think = script[k], None, '(hand-written)'
        else:
            t0 = time.time()
            raw, r = AP.chat(msgs, url=a.url, model=a.model)
            try:
                think, name, cargs = AP.parse(raw, r['choices'][0]['message'])
            except Exception as e:                      # a reply without a tool call: ask again (at most 3 times)
                print('unparseable reply, asking again: %s' % str(e)[:160], flush=True)
                for _try in range(3):
                    AP.append_assistant(msgs, raw)
                    msgs.append({'role': 'user', 'content': 'Your last reply had no tool call. Keep your reasoning short and '
                                 'end with exactly one tool call: <tool_call>{"name": ..., "arguments": {...}}</tool_call>.'})
                    raw2, r2 = AP.chat(msgs, url=a.url, model=a.model)
                    msgs.pop(); msgs.pop()
                    try:
                        think, name, cargs = AP.parse(raw2, r2['choices'][0]['message'])
                        raw, r = raw2, r2
                        break
                    except Exception as e2:
                        print('  still unparseable (%d): %s' % (_try + 1, str(e2)[:120]), flush=True)
                else:
                    think, name, cargs = 'model gave no tool call 4 times', 'locate', {'objects': objects}
            call = {'name': name, 'arguments': cargs}
            print('model %.1fs  think: %s' % (time.time() - t0, think[:300].replace('\n', ' ')))
        print('CALL %s' % json.dumps(call, ensure_ascii=False))
        AP.append_assistant(msgs, raw if raw is not None else '<tool_call>%s</tool_call>' % json.dumps(call))
        res = T.dispatch(call, scene, st, ex)
        st.save()
        shown = T.public(res)
        print('RESULT %s' % json.dumps(shown, ensure_ascii=False)[:600])
        if call['name'] == 'locate':
            for n, v in res.get('objects', {}).items():
                if v.get('visible'):
                    print('   %-14s left-frame xy %s  reachable by %s  (%d pts, score %s)' % (
                        n, v['_left_xy'], v['_reach'], v['_n'], v['_score']))
        log.append({'step': k, 'call': call, 'raw': raw, 'think': think, 'result': shown,
                    'commands': ex.log[:], 'arms': arms,
                    'depth_age_ms': {'head': scene.age_ms.get(T.TOP), 'left_wrist': scene.age_ms.get(T.WRIST['left']),
                                     'right_wrist': scene.age_ms.get(T.WRIST['right'])}})
        ex.log.clear()
        json.dump(log, open(os.path.join(a.out, 'log.json'), 'w'), ensure_ascii=False, indent=1, default=str)
        if isinstance(res, dict) and res.get('_terminal'):
            print('\nterminal: %s' % call['name'])
            break
        body = result_body(call['name'], res, st.arms_line(g), k + 1, a.steps)
    print('\nlog -> %s' % os.path.join(a.out, 'log.json'))


if __name__ == '__main__':
    main()
