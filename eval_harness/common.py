"""Shared helpers: load stage4_preview annotations and wrap them for the repo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sperm_sorting.config import load_config
from sperm_sorting.detection.base import Detector
from sperm_sorting.schemas.detection import BoundingBox, Detection
from sperm_sorting.schemas.enums import MotilityClass

DATA = Path("/home/hannan/Downloads/morphology_class_grid/outputs/stage4_preview/video")
import os
REPO = Path(os.environ.get("SS_REPO", "/home/hannan/Documents/worklogs/sperm_sorting"))
VIDEOS = [f"vid-{i:06d}" for i in range(8)]
UM_PER_PX = 0.5
FPS = 60.0

TO_GT = {
    MotilityClass.RAPID_PROGRESSIVE: "PR_FAST",
    MotilityClass.SLOW_PROGRESSIVE: "PR_SLOW",
    MotilityClass.NON_PROGRESSIVE: "NP",
    MotilityClass.IMMOTILE: "IM",
    MotilityClass.UNDETERMINED: "UNDET",
}

# um/px = pixel_pitch / (objective * coupler) = 3.45 / (10 * 0.69) = 0.5
CALIB_OVERRIDES = [
    "calibration.optical.calibrated=true",
    f"calibration.optical.um_per_px={UM_PER_PX}",
    "calibration.optical.optics.objective_magnification=10",
    "calibration.optical.optics.coupler_magnification=0.69",
]


def cfg(extra=None, base="configs/replay.yaml"):
    return load_config(REPO / base, list(CALIB_OVERRIDES) + list(extra or []))


def load_video(vid):
    meta = json.loads((DATA / "annotations" / f"{vid}.json").read_text())
    frames = [json.loads(l) for l in (DATA / "annotations" / f"{vid}_frames.jsonl").open()]
    return meta, frames


def gt_tracks(meta):
    """track_id -> dict(observed class, latent class, gt flow-corrected casa)."""
    out = {}
    for t in meta["tracks"]:
        mo = t["motility"]
        out[t["track_id"]] = {
            "obs": mo["observed"]["class"] if mo.get("observed") else None,
            "lat": mo["latent"]["class"],
            "casa": (mo.get("observed") or {}).get("casa_flow_corrected_estimated"),
            "seg": (mo.get("observed") or {}).get("segment"),
            "tags": t.get("scenario_tags"),
            "flow_relation": t.get("flow_relation"),
        }
    return out


def gt_flow_px_s(meta):
    u = meta["flow"]["ground_truth"]["u0_um_s"]
    return (u[0] / UM_PER_PX, u[1] / UM_PER_PX)


def frame_dets(frame_rec, score=0.9, rng=None, jitter_px=0.0, miss=0.0):
    dets = []
    for o in frame_rec["objects"]:
        if not o.get("visible", True):
            continue
        if rng is not None and miss > 0 and rng.random() < miss:
            continue
        x1, y1, x2, y2 = o["head_bbox_xyxy_px"]
        if jitter_px > 0 and rng is not None:
            dx, dy = rng.normal(0, jitter_px, 2)
            x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
        dets.append(
            Detection(
                frame_id=frame_rec["frame_id"],
                box=BoundingBox(float(x1), float(y1), float(x2), float(y2)),
                score=score,
                capture_time_s=frame_rec["frame_id"] / FPS,
                meta={"gt_track_id": o["track_id"]},
            )
        )
    return dets


class AnnotationDetector(Detector):
    """Returns the stage4 ground-truth head boxes for the frame being processed."""

    name = "annotation_oracle"

    def __init__(self, frames, **noise):
        self.by_id = {f["frame_id"]: f for f in frames}
        self.noise = noise
        self.rng = np.random.default_rng(0)

    def detect(self, frame):
        rec = self.by_id.get(frame.frame_id)
        if rec is None:
            return []
        return frame_dets(rec, rng=self.rng, **self.noise)
