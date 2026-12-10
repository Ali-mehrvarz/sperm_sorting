"""Variant sweep: tracker settings x grading rule, scored per GT sperm.

usage: eval2.py <variant-name> [--pad PX] [--rule lin|str] [--flow gt|robust] [-s override ...]

Per-GT-sperm scoring: each GT track takes the grade of the predicted track that
covers most of its frames (what a lab would read off as "that sperm's grade").
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import FPS, TO_GT, VIDEOS, cfg, frame_dets, gt_flow_px_s, gt_tracks, load_video

from sperm_sorting.motion import classifier as clsmod
from sperm_sorting.motion.classifier import ProgressiveMotilityClassifier
from sperm_sorting.motion.flow import RobustFlowEstimator
from sperm_sorting.schemas.detection import BoundingBox
from sperm_sorting.schemas.enums import MotilityClass, SourceKind, TimestampSource
from sperm_sorting.schemas.frame import FramePacket
from sperm_sorting.tracking.factory import build_tracker

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--pad", type=float, default=0.0, help="min association box side, px")
ap.add_argument("--rule", default="lin", choices=["lin", "str"])
ap.add_argument("--str-min", type=float, default=0.5)
ap.add_argument("--flow", default="gt", choices=["gt", "robust"])
ap.add_argument("-s", action="append", default=[])
a = ap.parse_args()
C = cfg(a.s)

if a.rule == "str":
    # Proposed fix: progression judged on STR (VSL/VAP), not LIN (VSL/VCL).
    _orig = clsmod.classify_motility

    def classify_str(features, thresholds):
        grade, reason = _orig(features, thresholds.model_copy(update={"min_lin_for_progressive": 0.0}))
        if grade in (MotilityClass.RAPID_PROGRESSIVE, MotilityClass.SLOW_PROGRESSIVE):
            s = features.str_ if hasattr(features, "str_") else features.straightness
            if s is None or s < a.str_min:
                return MotilityClass.NON_PROGRESSIVE, f"non-progressive: STR {s} < {a.str_min}"
        return grade, reason

    clsmod.classify_motility = classify_str

clf = ProgressiveMotilityClassifier(C.motion, C.calibration.optical)


def packet(fid):
    return FramePacket(frame_id=fid, image=np.zeros((4, 4), np.uint8), capture_time_s=fid / FPS,
                       timestamp_source=TimestampSource.HOST_MONOTONIC, source_kind=SourceKind.VIDEO)


def padded(dets, side):
    if side <= 0:
        return dets
    for d in dets:
        b = d.box
        cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
        w, h = max(b.x2 - b.x1, side), max(b.y2 - b.y1, side)
        d.box = BoundingBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    return dets


conf = Counter()
frag, n_pred, n_gt, idsw = [], 0, 0, 0
for vid in VIDEOS:
    meta, frames = load_video(vid)
    gts = gt_tracks(meta)
    tracker = build_tracker(C.tracking)
    robust = RobustFlowEstimator(C.motion.flow_correction.robust_quantile,
                                 C.motion.flow_correction.robust_min_tracks,
                                 C.motion.flow_correction.robust_smoothing)
    cover = defaultdict(Counter)  # gt id -> Counter(pred id)
    last_pred_of = {}
    last_flow = None
    for f in frames:
        dets = padded(frame_dets(f), a.pad)
        active = tracker.update(dets, packet(f["frame_id"]))
        for d in dets:
            g = d.meta["gt_track_id"]
            if d.track_id is not None:
                cover[g][d.track_id] += 1
                if g in last_pred_of and last_pred_of[g] != d.track_id:
                    idsw += 1
                last_pred_of[g] = d.track_id
        fl = robust.estimate(active, packet(f["frame_id"]))
        last_flow = fl if fl is not None else last_flow
    recs = {t.track_id: t for t in tracker.all_tracks()}
    n_pred += len(recs)
    n_gt += len(gts)
    flow = gt_flow_px_s(meta) if a.flow == "gt" else last_flow
    for gid, g in gts.items():
        frag.append(len(cover[gid]))
        if g["obs"] is None:
            continue
        if not cover[gid]:
            conf[(g["obs"], "MISSED")] += 1
            continue
        pid = cover[gid].most_common(1)[0][0]
        grade = clf.classify(recs[pid], flow_vector=flow, recompute=True)
        conf[(g["obs"], TO_GT[grade])] += 1

LAB = ["PR_FAST", "PR_SLOW", "NP", "IM", "UNDET", "MISSED"]
tot = sum(conf.values())
acc = sum(v for (g, p), v in conf.items() if g == p) / tot
prog = lambda c: c in ("PR_FAST", "PR_SLOW")
tp = sum(v for (g, p), v in conf.items() if prog(g) and prog(p))
fn = sum(v for (g, p), v in conf.items() if prog(g) and not prog(p))
fp = sum(v for (g, p), v in conf.items() if not prog(g) and prog(p))
print(f"[{a.name}] pred tracks {n_pred} for {n_gt} GT | GT split >1: {sum(f > 1 for f in frag)} | "
      f"ID switches {idsw} | 4-class acc {acc:.2f} | progressive TP {tp} FN {fn} FP {fp} "
      f"(sens {tp/(tp+fn):.2f})")
if "-v" in a.s or True:
    print("        " + "".join(f"{c:>8}" for c in LAB))
    for gl in LAB[:4]:
        print(f"{gl:>8}" + "".join(f"{conf[(gl, p)]:>8}" for p in LAB))
