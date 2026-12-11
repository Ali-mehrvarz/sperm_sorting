"""A: the real Application/Pipeline end to end, with the detector swapped for
ground-truth head boxes (everything else is the repo's code path).

usage: eval_pipeline.py <name> [--fix-gate] [--pad PX] [-s override ...]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, TO_GT, VIDEOS, AnnotationDetector, cfg, gt_tracks, load_video

from sperm_sorting.app import Application
from sperm_sorting.shots.gate import CountingGate

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--fix-gate", action="store_true")
ap.add_argument("--pad", type=float, default=0.0)
ap.add_argument("-s", action="append", default=[])
a = ap.parse_args()

SCRATCH = Path(__file__).parent / "audit"
tot = Counter()
per_vid = []
for vid in VIDEOS:
    meta, frames = load_video(vid)
    C = cfg([
        "acquisition.kind=video", f"acquisition.video.path={DATA / 'videos' / (vid + '.mp4')}",
        "run.mode=replay", "runtime.backpressure=block", f"monitoring.audit_dir={SCRATCH}",
        "monitoring.log_level=ERROR",
    ] + a.s)
    app = Application(C)
    app.setup()
    det = AnnotationDetector(frames)
    if a.pad:
        from sperm_sorting.schemas.detection import BoundingBox
        _raw = det.detect

        def _padded(frame, _raw=_raw):
            out = _raw(frame)
            for d in out:
                b = d.box
                cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
                w, h = max(b.x2 - b.x1, a.pad), max(b.y2 - b.y1, a.pad)
                d.box = BoundingBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            return out
        det.detect = _padded
    app.pipeline.detector = det
    p = app.pipeline
    if a.fix_gate:
        h, w = frames[0] and (512, 512)
        p.gate = CountingGate(C.shots.gate, w, h)
    app.run()
    s = p.summary()
    grades = Counter(TO_GT[t.motion.motility_class] for t in p.tracks_by_id.values()
                     if t.shot_id is not None and t.motion is not None)
    reasons = Counter(t.motion.motility_reason.split(":")[0] + ":" + t.motion.motility_reason.split(":")[1][:40]
                      for t in p.tracks_by_id.values()
                      if t.shot_id is not None and t.motion is not None and TO_GT[t.motion.motility_class] == "UNDET")
    print(f"{vid}: gate@x={p.gate.position:.0f}px tracks={s['tracks_created']} gated={s['tracks_gated']} "
          f"shots={s['shots']} A/R/I={s['accept']}/{s['reject']}/{s['indeterminate']} grades={dict(grades)}")
    for r, n in reasons.most_common(2):
        print(f"      UNDET x{n}: {r}")
    tot.update({"gated": s["tracks_gated"], "shots": s["shots"], "gt": len(gt_tracks(meta))})
    tot.update(grades)
    app.close()
print(f"[{a.name}] TOTAL", dict(tot))
