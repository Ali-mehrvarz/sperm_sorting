"""Trained P2Net detector -> patched tracker -> patched classifier, per GT sperm.

usage: eval_e2e_detector.py <checkpoint> <vid> [<vid> ...] [-- -s override ...]
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, FPS, TO_GT, cfg, gt_flow_px_s, gt_tracks, load_video

from sperm_sorting.detection.factory import build_detector
from sperm_sorting.motion.classifier import ProgressiveMotilityClassifier
from sperm_sorting.motion.flow import build_flow_estimator
from sperm_sorting.schemas.enums import SourceKind, TimestampSource
from sperm_sorting.schemas.frame import FramePacket
from sperm_sorting.tracking.factory import build_tracker

args = sys.argv[1:]
extra = []
if "--" in args:
    i = args.index("--"); extra = [a for a in args[i + 1:] if a != "-s"]; args = args[:i]
ckpt, vids = args[0], args[1:]
C = cfg(["detection.architecture=p2net", f"detection.weights={ckpt}"] + extra)
det = build_detector(C.detection)
clf = ProgressiveMotilityClassifier(C.motion, C.calibration.optical)
conf = Counter(); tp = fp = fn = 0
for vid in vids:
    meta, frames = load_video(vid)
    gts = gt_tracks(meta)
    tracker = build_tracker(C.tracking)
    flow_est = build_flow_estimator(C.motion.flow_correction)
    cap = cv2.VideoCapture(str(DATA / "videos" / f"{vid}.mp4"))
    cover = defaultdict(Counter)
    last_flow = None
    for f in frames:
        ok, img = cap.read()
        pk = FramePacket(frame_id=f["frame_id"], image=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                         capture_time_s=f["frame_id"] / FPS,
                         timestamp_source=TimestampSource.HOST_MONOTONIC, source_kind=SourceKind.VIDEO)
        dets = det.detect(pk)
        for d in dets:
            d.capture_time_s = pk.capture_time_s
        active = tracker.update(dets, pk)
        fl = flow_est.estimate(active, pk)
        last_flow = fl if fl is not None else last_flow
        # match detections to visible GT heads by centre distance (<= 5 px)
        gtc = [(o["track_id"], o["head_center_px"]) for o in f["objects"] if o.get("visible", True)]
        used = set()
        for d in dets:
            cx, cy = (d.box.x1 + d.box.x2) / 2, (d.box.y1 + d.box.y2) / 2
            best = min(((np.hypot(cx - c[0], cy - c[1]), g) for g, c in gtc if g not in used), default=None)
            if best and best[0] <= 5.0:
                used.add(best[1]); tp += 1
                if d.track_id is not None:
                    cover[best[1]][d.track_id] += 1
            else:
                fp += 1
        fn += len(gtc) - len(used)
    recs = {t.track_id: t for t in tracker.all_tracks()}
    for gid, g in gts.items():
        if g["obs"] is None:
            continue
        if not cover[gid]:
            conf[(g["obs"], "MISSED")] += 1; continue
        pid = cover[gid].most_common(1)[0][0]
        grade = clf.classify(recs[pid], flow_vector=last_flow, recompute=True)
        conf[(g["obs"], TO_GT[grade])] += 1

LAB = ["PR_FAST", "PR_SLOW", "NP", "IM", "UNDET", "MISSED"]
print(f"videos {vids} | detection (centre<=5px): precision {tp/(tp+fp):.3f} recall {tp/(tp+fn):.3f}")
tot = sum(conf.values()); ok = sum(v for (g, p), v in conf.items() if g == p)
prog = lambda c: c in ("PR_FAST", "PR_SLOW")
t = sum(v for (g, p), v in conf.items() if prog(g) and prog(p)); n = sum(v for (g, p), v in conf.items() if prog(g))
print(f"per-sperm 4-class acc {ok}/{tot}; progressive sensitivity {t}/{n}")
print("        " + "".join(f"{c:>8}" for c in LAB))
for gl in LAB[:4]:
    print(f"{gl:>8}" + "".join(f"{conf[(gl, p)]:>8}" for p in LAB))
