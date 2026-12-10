"""B1: repo motility classifier on PERFECT ground-truth trajectories.
B2: repo tracker (ByteTrack) on ground-truth boxes, then the classifier.

Isolates kinematics + grading (B1) and tracking (B2) from the detector.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import (FPS, TO_GT, VIDEOS, cfg, frame_dets, gt_flow_px_s, gt_tracks,
                    load_video)

from sperm_sorting.motion.classifier import ProgressiveMotilityClassifier
from sperm_sorting.motion.flow import RobustFlowEstimator
from sperm_sorting.schemas.detection import BoundingBox
from sperm_sorting.schemas.enums import SourceKind, TimestampSource
from sperm_sorting.schemas.frame import FramePacket
from sperm_sorting.schemas.track import TrackPoint, TrackRecord
from sperm_sorting.tracking.factory import build_tracker

FLOW_MODE = sys.argv[1] if len(sys.argv) > 1 else "gt"      # gt | robust | none
EXTRA = sys.argv[2:]                                          # extra -s overrides

C = cfg(EXTRA)
clf = ProgressiveMotilityClassifier(C.motion, C.calibration.optical)
LABELS = ["PR_FAST", "PR_SLOW", "NP", "IM", "UNDET"]


def packet(fid):
    return FramePacket(frame_id=fid, image=np.zeros((4, 4), np.uint8),
                       capture_time_s=fid / FPS,
                       timestamp_source=TimestampSource.HOST_MONOTONIC,
                       source_kind=SourceKind.VIDEO)


def gt_record(tid, frames):
    rec = TrackRecord(track_id=tid)
    for f in frames:
        for o in f["objects"]:
            if o["track_id"] == tid and o.get("visible", True):
                x1, y1, x2, y2 = o["head_bbox_xyxy_px"]
                rec.points.append(TrackPoint(frame_id=f["frame_id"],
                                             capture_time_s=f["frame_id"] / FPS,
                                             box=BoundingBox(x1, y1, x2, y2),
                                             score=0.9))
    return rec


def r(d, k, n=1):
    v = (d or {}).get(k)
    return None if v is None else round(v, n)


def flow_for(meta, robust_value):
    if FLOW_MODE == "gt":
        return gt_flow_px_s(meta)
    if FLOW_MODE == "robust":
        return robust_value
    return (0.0, 0.0)


conf_b1, conf_b2 = Counter(), Counter()
rows = []
track_stats = defaultdict(list)
for vid in VIDEOS:
    meta, frames = load_video(vid)
    gts = gt_tracks(meta)

    # ---- B2: tracker over GT boxes, robust flow estimated per frame ----
    tracker = build_tracker(C.tracking)
    robust = RobustFlowEstimator(C.motion.flow_correction.robust_quantile,
                                 C.motion.flow_correction.robust_min_tracks,
                                 C.motion.flow_correction.robust_smoothing)
    assoc = defaultdict(Counter)      # pred track -> Counter(gt id)
    last_flow, n_none = None, 0
    for f in frames:
        dets = frame_dets(f)
        active = tracker.update(dets, packet(f["frame_id"]))
        for d in dets:
            if d.track_id is not None:
                assoc[d.track_id][d.meta["gt_track_id"]] += 1
        fl = robust.estimate(active, packet(f["frame_id"]))
        if fl is None:
            n_none += 1
        else:
            last_flow = fl
    track_stats["robust_none_frames"].append(n_none)
    track_stats["robust_last"].append((vid, last_flow, gt_flow_px_s(meta)))

    # ---- B1: perfect GT trajectories ----
    for tid, g in gts.items():
        rec = gt_record(tid, frames)
        grade = clf.classify(rec, flow_vector=flow_for(meta, last_flow))
        pred = TO_GT[grade]
        m = rec.motion
        if g["obs"] is not None:
            conf_b1[(g["obs"], pred)] += 1
        rows.append({
            "vid": vid, "tid": tid, "gt_obs": g["obs"], "gt_lat": g["lat"], "pred": pred,
            "vsl": None if m.vsl_um_s is None else round(m.vsl_um_s, 1),
            "gt_vsl": r(g["casa"], "VSL", 1),
            "lin": None if m.lin is None else round(m.lin, 2),
            "gt_lin": r(g["casa"], "LIN", 2),
            "gt_str": r(g["casa"], "STR", 2),
            "vcl": None if m.vcl_um_s is None else round(m.vcl_um_s, 1),
            "gt_vcl": r(g["casa"], "VCL", 1),
            "reason": m.motility_reason[:110],
        })

    # tracking metrics
    all_tracks = tracker.all_tracks()
    gt_to_pred = defaultdict(list)
    for pt, cnt in assoc.items():
        gid, n = cnt.most_common(1)[0]
        purity = n / sum(cnt.values())
        track_stats["purity"].append(purity)
        gt_to_pred[gid].append(pt)
    frag = [len(gt_to_pred.get(t, [])) for t in gts]
    track_stats["frag"].extend(frag)
    track_stats["n_pred"].append(len(all_tracks))
    track_stats["n_gt"].append(len(gts))

    for pt_rec in all_tracks:
        cnt = assoc.get(pt_rec.track_id)
        if not cnt:
            continue
        gid = cnt.most_common(1)[0][0]
        g = gts[gid]
        grade = clf.classify(pt_rec, flow_vector=flow_for(meta, last_flow), recompute=True)
        if g["obs"] is not None:
            conf_b2[(g["obs"], TO_GT[grade])] += 1


def show(conf, title):
    print(f"\n== {title} (rows = GT observed class, cols = repo prediction) ==")
    print("        " + "".join(f"{c:>8}" for c in LABELS))
    tot = ok = 0
    for g in LABELS[:4]:
        print(f"{g:>8}" + "".join(f"{conf[(g, p)]:>8}" for p in LABELS))
        for p in LABELS:
            tot += conf[(g, p)]
            ok += conf[(g, p)] * (g == p)
    # progressive yes/no (what the eligibility rule consumes)
    prog = lambda c: c in ("PR_FAST", "PR_SLOW")
    tp = sum(v for (g, p), v in conf.items() if prog(g) and prog(p))
    fn = sum(v for (g, p), v in conf.items() if prog(g) and not prog(p))
    fp = sum(v for (g, p), v in conf.items() if not prog(g) and prog(p))
    tn = sum(v for (g, p), v in conf.items() if not prog(g) and not prog(p))
    print(f"4-class accuracy {ok}/{tot} = {ok/tot:.2f};  progressive gate: TP {tp} FN {fn} FP {fp} TN {tn}")


print(f"flow mode = {FLOW_MODE}; extra overrides = {EXTRA}")
show(conf_b1, "B1 classifier on perfect GT tracks")
show(conf_b2, "B2 ByteTrack on GT boxes + classifier (per predicted track)")
print("\ntracking: GT tracks", sum(track_stats["n_gt"]), " predicted tracks", sum(track_stats["n_pred"]),
      " mean purity %.3f" % np.mean(track_stats["purity"]),
      " GT tracks split into >1 pred:", sum(1 for f in track_stats["frag"] if f > 1),
      " GT tracks never tracked:", sum(1 for f in track_stats["frag"] if f == 0))
print("robust flow: frames with None per video", track_stats["robust_none_frames"])
for vid, est, gt in track_stats["robust_last"]:
    e = "None" if est is None else f"({est[0]:.1f},{est[1]:.1f})"
    print(f"  {vid}: robust est px/s {e}   GT ({gt[0]:.1f},{gt[1]:.1f})")
out = __import__("pathlib").Path(__file__).parent / f"b1_rows_{FLOW_MODE}.json"
out.write_text(json.dumps(rows, indent=1))
print("rows ->", out)
