"""Self-check for the detector scheduling logic: python test_detector.py"""
import os
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np

import rtsp_grid_viewer as r

r.EMPTY_LANE_DIR = Path(tempfile.mkdtemp())      # never touch the real pictures
HIT = np.eye(16, dtype=np.float32)[:1]          # embedding equal to the first container prompt
MISS = np.eye(16, dtype=np.float32)[5:6]
TEXT = np.eye(16, dtype=np.float32)


def setup(emb):
    cam = r.Camera("t", "x")
    w = r.StreamWorker(cam, 15)
    w.fps = 25.0
    det = r.ClipDetector()
    det.set_workers({cam.id: w})
    calls, scores = [], []
    det.signals.scored.connect(lambda _, s, lane: scores.append(s))

    def infer(batch):
        calls.append(len(batch))
        return np.repeat(emb, len(batch), axis=0)
    return cam, w, det, calls, scores, infer


def feed(w, det, infer, value):
    w.last_frame = np.full((90, 160, 3), value, np.uint8)
    w._frame_seq += 1
    chk = det._next_check()
    det._check(chk, infer, TEXT)
    return chk


# still scene: model runs once; a change runs it again
cam, w, det, calls, scores, infer = setup(MISS)
for v in (50, 50, 50, 120):
    feed(w, det, infer, v)
assert len(calls) == 2, calls

# mask edit: rechecked at once, even with no new camera frame
w.cam = r.Camera("t", "x", id=cam.id, detect_areas=[[{"x": 0, "y": 0}, {"x": 1, "y": 0}, {"x": 1, "y": .5}, {"x": 0, "y": .5}]])
chk = det._next_check()
assert chk is not None and chk.cam is w.cam
det._check(chk, infer, TEXT)
assert len(calls) == 3
assert det._next_check() is None

# edit while the model is running: the outdated score is dropped
cam, w, det, calls, scores, infer = setup(HIT)


def editing_infer(batch):
    w.cam = r.Camera("t", "x", id=cam.id)
    return infer(batch)


feed(w, det, editing_infer, 50)
assert scores == []

# a hit needs two real model runs, then saves once within the cooldown
with tempfile.TemporaryDirectory() as d:
    r.DETECTIONS_DIR = Path(d)
    cam, w, det, calls, scores, infer = setup(HIT)
    feed(w, det, infer, 50)
    assert not os.listdir(d)
    for _ in range(3):
        feed(w, det, infer, 50)
    assert len(calls) == 2 and len(os.listdir(d)) == 1

# every column of a wide zone is inside the centre square of some crop
strip = np.tile(np.arange(1900, dtype=np.int32), (550, 1))
seen = set()
for c in r._clip_crops(strip):
    h, cw = c.shape
    s = min(h, cw)
    seen.update(c[0, (cw - s) // 2:(cw - s) // 2 + s].tolist())
assert len(seen) >= 1895, len(seen)

# new masking gives the same pixels as the plain definition
f = np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8)
out = r.apply_detection_masks(f, [], w.cam.detect_areas or [[{"x": .1, "y": .1}, {"x": .9, "y": .1}, {"x": .5, "y": .8}]])
keep = np.zeros((90, 160), np.uint8)
r.cv2.fillPoly(keep, [r._poly_points([{"x": .1, "y": .1}, {"x": .9, "y": .1}, {"x": .5, "y": .8}], 160, 90)], 1)
ys, xs = np.where(keep)
assert np.array_equal(out, (f * keep[..., None])[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

# empty-lane pictures: other light stays empty, a covered lane is occupied, the model is not used
rng = np.random.default_rng(1)
lane = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), np.uint8), (0, 0), 3)
lane = cv2.normalize(lane, None, 40, 200, cv2.NORM_MINMAX)
truck = lane.copy()
truck[80:300, 200:440] = cv2.resize(rng.integers(40, 200, (22, 6, 3), np.uint8), (240, 220))
cam, w, det, calls, scores, infer = setup(HIT)
r.save_empty_lane(cam.id, lane)
for img in (lane, cv2.convertScaleAbs(lane, alpha=.6, beta=5), truck):
    w.last_frame = img
    w._frame_seq += 1
    det._check(det._next_check(), infer, TEXT)
assert max(scores[:2]) < .3 and scores[2] > .6 and not calls, scores

# only the newest MAX_EMPTY_LANES pictures are kept
for _ in range(r.MAX_EMPTY_LANES + 2):
    r.save_empty_lane(cam.id, lane)
assert len(r.empty_lane_files(cam.id)) == r.MAX_EMPTY_LANES

# at or below the minimum rate nothing is checked, and an earlier hit is forgotten
cam, w, det, calls, scores, infer = setup(HIT)
det.min_fps = 5
chk = feed(w, det, infer, 50)
assert chk.streak == 1
w._frame_seq += 1
chk.next_check = 0
w.fps = 5.0
assert det._next_check() is None and chk.streak == 0
w.fps = 5.1
assert det._next_check() is chk
print("ok")
