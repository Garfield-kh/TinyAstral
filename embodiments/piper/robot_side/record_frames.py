"""Record the colour JPEG frames of the three cameras from the frame service at ~10 fps (optional, for videos).

    python3 record_frames.py OUT [--fps 10] [--max-s 3600]

Writes OUT/<serial>/<epoch_ms>.jpg until OUT/STOP exists or --max-s passes. Cameras and the frame URL template
come from the Piper config (`cameras`, `robot.frame_url`).
"""
import argparse, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import piper_config as C  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--fps', type=float, default=10); ap.add_argument('--max-s', type=float, default=3600)
a = ap.parse_args()
head, wrist = C.cameras()
cams = [head, wrist['left'], wrist['right']]
url = C.load().get('robot', {}).get('frame_url', 'http://127.0.0.1:8080/frame/{serial}.jpg')
for c in cams: os.makedirs(os.path.join(a.out, c), exist_ok=True)
t0 = time.time()
while not os.path.exists(os.path.join(a.out, 'STOP')) and time.time() - t0 < a.max_s:
    t = time.time()
    for c in cams:
        try:
            d = urllib.request.urlopen(url.format(serial=c), timeout=1).read()
            open(os.path.join(a.out, c, '%d.jpg' % int(time.time() * 1000)), 'wb').write(d)
        except Exception:
            pass
    time.sleep(max(0, 1 / a.fps - (time.time() - t)))
