"""Tail strip extraction for the separate tail morphology model.

The head crop is centred on the head and shows at most the first few
micrometres of a ~50 um tail, so the main model cannot judge tail defects
(short, coiled, bent, broken, multiple, irregular thickness). This module cuts
a strip along the tail instead:

1. **Direction.** Rays are cast from the head centre at ``n_directions``
   angles and sampled over ``[search_min_um, search_max_um]`` -- past the head,
   over the midpiece and the start of the tail. The ray whose mean intensity
   differs most from the background (polarity-free, so brightfield and phase
   contrast both work) is the tail direction. The head's own body is excluded
   by ``search_min_um``.
2. **Strip.** A ``length_um x width_um`` window, rotated so the tail points to
   +x, starting ``back_um`` behind the head centre. Sampled with an affine warp
   after an anti-alias blur; out-of-frame pixels take the frame median and are
   reported as ``in_frame_fraction``.

Training (``datasets/adapters/spermfactory.py``) and the pipeline call the same
:meth:`TailCropper.crop`, so the two can never disagree on geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..config import TailCropConfig
from ..errors import CalibrationError
from ..preprocessing.preprocessor import ensure_mono2d, to_unit_float

__all__ = ["TailCrop", "TailCropper", "tail_crop_signature"]


def tail_crop_signature(cfg: TailCropConfig) -> dict[str, Any]:
    """Settings that change what the tail model sees; stored with the model."""
    return {
        "kind": "tail",
        "length_um": float(cfg.length_um),
        "width_um": float(cfg.width_um),
        "back_um": float(cfg.back_um),
        "output_size": [int(v) for v in cfg.output_size],
        "search_min_um": float(cfg.search_min_um),
        "search_max_um": float(cfg.search_max_um),
        "n_directions": int(cfg.n_directions),
    }


@dataclass(frozen=True)
class TailCrop:
    image: np.ndarray
    """``float32`` in ``[0, 1]``, shape ``output_size``; tail points to +x."""
    direction_deg: float
    """Estimated tail direction, degrees from +x towards +y (image y down)."""
    direction_contrast: float
    """Best ray's deviation from background, in background standard deviations."""
    in_frame_fraction: float

    @property
    def usable(self) -> bool:  # convenience for callers that hold the config
        return self.image.size > 0


class TailCropper:
    def __init__(self, cfg: TailCropConfig, um_per_px: float | None = None) -> None:
        self.cfg = cfg
        self.um_per_px = um_per_px

    def _scale(self, um_per_px: float | None) -> float:
        scale = um_per_px if um_per_px is not None else self.um_per_px
        if scale is None or scale <= 0:
            raise CalibrationError(
                "the tail crop needs optical calibration (um_per_px) to convert "
                "its micrometre geometry to pixels"
            )
        return float(scale)

    def estimate_direction(
        self, image: np.ndarray, center_xy: tuple[float, float], um_per_px: float | None = None
    ) -> tuple[float, float]:
        """``(direction_rad, contrast)`` of the tail leaving the head at ``center_xy``."""
        upp = self._scale(um_per_px)
        unit = to_unit_float(ensure_mono2d(image), clip=True)
        n = int(self.cfg.n_directions)
        angles = np.arange(n) * (2.0 * math.pi / n)
        r_px = np.arange(self.cfg.search_min_um, self.cfg.search_max_um, upp) / upp
        if r_px.size == 0:
            r_px = np.array([self.cfg.search_min_um / upp])
        cx, cy = center_xy
        map_x = (cx + np.cos(angles)[:, None] * r_px[None, :]).astype(np.float32)
        map_y = (cy + np.sin(angles)[:, None] * r_px[None, :]).astype(np.float32)
        samples = cv2.remap(
            unit, map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"),
        )
        valid = np.isfinite(samples)
        if not valid.any():
            return 0.0, 0.0
        background = float(np.nanmedian(samples))
        spread = float(np.nanstd(samples)) or 1e-6
        deviation = np.where(valid, np.abs(samples - background), 0.0)
        counts = valid.sum(axis=1)
        per_ray = np.divide(
            deviation.sum(axis=1), counts, out=np.zeros(n), where=counts > 0
        )
        per_ray = np.nan_to_num(per_ray, nan=0.0)
        # Circular smoothing over three neighbouring directions.
        smooth = (np.roll(per_ray, 1) + per_ray + np.roll(per_ray, -1)) / 3.0
        best = int(np.argmax(smooth))
        return float(angles[best]), float(smooth[best] / spread)

    def crop(
        self,
        image: np.ndarray,
        center_xy: tuple[float, float],
        um_per_px: float | None = None,
        direction_rad: float | None = None,
    ) -> TailCrop:
        upp = self._scale(um_per_px)
        mono = ensure_mono2d(image)
        unit = to_unit_float(mono, clip=True).astype(np.float32, copy=False)
        if direction_rad is None:
            direction_rad, contrast = self.estimate_direction(unit, center_xy, upp)
        else:
            contrast = float("nan")
        out_h, out_w = (int(v) for v in self.cfg.output_size)
        step_um = self.cfg.length_um / out_w  # == width_um / out_h
        step_px = step_um / upp
        source: np.ndarray = unit
        if step_px > 1.0:  # anti-alias before downsampling
            sigma = 0.5 * step_px
            source = cv2.GaussianBlur(unit, (0, 0), sigmaX=sigma, sigmaY=sigma)
        c, s = math.cos(direction_rad), math.sin(direction_rad)
        x0 = (-self.cfg.back_um + 0.5 * step_um) / upp
        y0 = (-0.5 * self.cfg.width_um + 0.5 * step_um) / upp
        cx, cy = center_xy
        # dst (u, v) -> src (x, y); used with WARP_INVERSE_MAP.
        matrix = np.array(
            [
                [step_px * c, -step_px * s, cx + x0 * c - y0 * s],
                [step_px * s, step_px * c, cy + x0 * s + y0 * c],
            ],
            dtype=np.float64,
        )
        fill = float(np.median(unit))
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        strip = cv2.warpAffine(
            source, matrix, (out_w, out_h), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
        )
        inside = cv2.warpAffine(
            np.ones_like(unit), matrix, (out_w, out_h), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
        )
        in_frame = float((inside > 0.5).mean())
        region = strip[inside > 0.5]
        lo, hi = (float(region.min()), float(region.max())) if region.size else (0.0, 0.0)
        if hi - lo <= 1e-12:
            out = np.zeros_like(strip)
        else:
            out = np.clip((strip - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        return TailCrop(
            image=out,
            direction_deg=math.degrees(direction_rad),
            direction_contrast=contrast,
            in_frame_fraction=in_frame,
        )
