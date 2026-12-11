"""Morphology stills from the local synthetic dataset factory (``spermfactory``).

Layout read (one factory output directory)::

    <root>/morphology/annotations/morphology-NNNNNN.json
    <root>/morphology/images/morphology-NNNNNN.png

Each annotation carries ``observed`` labels per aspect in the MHSMA convention
(0 = normal, 1 = abnormal) or ``null`` when the aspect is not observable in
the image (e.g. tail outside the frame). ``null`` becomes ``-1``
(``LABEL_UNKNOWN``), which the harness masks out of the loss and metrics per
aspect; it is never read as either class. A still is dropped only when no
aspect is observed (counted in ``skipped``).

Crops are cut around ``geometry.head_bbox`` with the runtime
:class:`~sperm_sorting.cropping.extractor.CropExtractor` and the run's crop
config (with ``crop.window_um`` set, a fixed physical window using each still's
own ``calibration.um_per_pixel``), then stored as ``uint8``.

Splits are assigned by a stable hash of ``scene_family_id`` (70/15/15), so a
still never moves between splits when more stills are generated. These are
synthetic, procedurally rendered images with no clinical validity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sperm_sorting.config import CropConfig
from sperm_sorting.constants import MORPHOLOGY_ASPECTS
from sperm_sorting.cropping.extractor import CropExtractor
from sperm_sorting.cropping.tail import TailCropper
from sperm_sorting.schemas.detection import BoundingBox

__all__ = ["SpermFactoryMorphologyAdapter"]

_FRACTIONS = (("train", 0.70), ("valid", 0.15), ("test", 0.15))
#: Same value as ``training.common.morphology_data.LABEL_UNKNOWN``.
_UNKNOWN = -1


def _split_of(key: str) -> str:
    """Deterministic 70/15/15 split from a string key."""
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    edge = 0.0
    for name, fraction in _FRACTIONS:
        edge += fraction
        if h < edge:
            return name
    return _FRACTIONS[-1][0]


class SpermFactoryMorphologyAdapter:
    """``MorphologyDatasetAdapter`` for spermfactory morphology stills."""

    name = "spermfactory synthetic morphology stills"
    licence = "generated locally by the user's dataset factory; synthetic, no third-party terms"

    def __init__(
        self, root: Path | str, crop: CropConfig | None = None, kind: str = "head"
    ) -> None:
        """``kind="head"``: head-centred crop (``crop.*``). ``kind="tail"``: a
        rotated strip along the tail (``crop.tail``), for the tail model."""
        if kind not in ("head", "tail"):
            raise ValueError(f"kind must be 'head' or 'tail', got {kind!r}")
        self.kind = kind
        self.root = Path(root)
        ann_dir = self.root / "morphology" / "annotations"
        if not ann_dir.is_dir():
            raise FileNotFoundError(f"no morphology/annotations under {self.root}")
        self.annotations = sorted(ann_dir.glob("*.json"))
        if not self.annotations:
            raise FileNotFoundError(f"no annotation files in {ann_dir}")
        crop = crop or CropConfig()
        self.extractor = CropExtractor(crop)
        self.tail_cropper = TailCropper(crop.tail)
        self.skipped: dict[str, int] = {}
        self.unknown_by_aspect: dict[str, dict[str, int]] = {}

    def split_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in _FRACTIONS)

    def load_split(self, name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        images: list[np.ndarray] = []
        labels: dict[str, list[int]] = {a: [] for a in MORPHOLOGY_ASPECTS}
        skipped = 0
        unknown = dict.fromkeys(MORPHOLOGY_ASPECTS, 0)
        for path in self.annotations:
            record: dict[str, Any] = json.loads(path.read_text())
            key = str(record.get("scene_family_id") or record.get("synthetic_sample_id") or path.stem)
            if _split_of(key) != name:
                continue
            observed = record.get("observed") or {}
            values = {}
            for aspect in MORPHOLOGY_ASPECTS:
                entry = observed.get(aspect)
                value = entry.get("label") if isinstance(entry, dict) else entry
                if value not in (0, 1):
                    unknown[aspect] += 1
                values[aspect] = value
            if all(v not in (0, 1) for v in values.values()):
                skipped += 1
                continue
            image_path = self.root / record["image"]["file"]
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"cannot read {image_path}")
            x1, y1, x2, y2 = record["geometry"]["head_bbox"]["xyxy"]
            um_per_px = float((record.get("calibration") or {}).get("um_per_pixel") or 0) or None
            if self.kind == "tail":
                center = (0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2)))
                crop = self.tail_cropper.crop(image, center, um_per_px).image
            else:
                crop = self.extractor.crop_box(
                    image, BoundingBox(float(x1), float(y1), float(x2), float(y2)), um_per_px
                )
            if crop.dtype != np.uint8:
                crop = np.clip(np.rint(crop * 255.0), 0, 255).astype(np.uint8)
            images.append(crop)
            for aspect in MORPHOLOGY_ASPECTS:
                value = values[aspect]
                labels[aspect].append(int(value) if value in (0, 1) else _UNKNOWN)
        self.skipped[name] = skipped
        self.unknown_by_aspect[name] = unknown
        if not images:
            raise ValueError(f"split '{name}' has no labelled stills under {self.root}")
        return np.stack(images), {a: np.asarray(v, dtype=np.int64) for a, v in labels.items()}
