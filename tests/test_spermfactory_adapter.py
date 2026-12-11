"""The spermfactory morphology adapter: labels, unknowns, crops, splits."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from datasets.adapters.spermfactory import SpermFactoryMorphologyAdapter, _split_of

from sperm_sorting.config import CropConfig
from sperm_sorting.cropping.extractor import CropExtractor
from sperm_sorting.errors import CalibrationError
from sperm_sorting.schemas.detection import BoundingBox


def _write_still(root, index, observed, family):
    stem = f"morphology-{index:06d}"
    (root / "morphology" / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "morphology" / "images").mkdir(parents=True, exist_ok=True)
    image = np.full((96, 96), 200, np.uint8)
    cv2.ellipse(image, (48, 48), (12, 7), 0, 0, 360, 60, -1)
    cv2.imwrite(str(root / "morphology" / "images" / f"{stem}.png"), image)
    record = {
        "scene_family_id": family,
        "image": {"file": f"morphology/images/{stem}.png"},
        "geometry": {"head_bbox": {"xyxy": [36.0, 41.0, 60.0, 55.0]}},
        "observed": {a: ({"label": v} if v is not None else None) for a, v in observed.items()},
    }
    (root / "morphology" / "annotations" / f"{stem}.json").write_text(json.dumps(record))


def _family_in(split):
    return next(f"fam-{i}" for i in range(10_000) if _split_of(f"fam-{i}") == split)


def test_split_assignment_is_stable_and_covers_all_splits():
    keys = [f"video-{i:06d}" for i in range(2000)]
    first = [_split_of(k) for k in keys]
    assert first == [_split_of(k) for k in keys]
    counts = {s: first.count(s) for s in ("train", "valid", "test")}
    assert 0.65 < counts["train"] / 2000 < 0.75
    assert counts["valid"] > 0 and counts["test"] > 0


def test_unknown_labels_become_minus_one_never_a_class(tmp_path):
    family = _family_in("train")
    full = {"head": 0, "acrosome": 1, "vacuole": 0, "tail": 1}
    _write_still(tmp_path, 0, full, family)
    _write_still(tmp_path, 1, {**full, "tail": None}, family)
    _write_still(tmp_path, 2, dict.fromkeys(full), family)  # nothing observed
    adapter = SpermFactoryMorphologyAdapter(tmp_path)
    images, labels = adapter.load_split("train")
    assert images.shape == (2, 128, 128) and images.dtype == np.uint8
    assert {a: v.tolist() for a, v in labels.items()} == {
        "head": [0, 0], "acrosome": [1, 1], "vacuole": [0, 0], "tail": [1, -1]
    }
    assert adapter.skipped["train"] == 1
    assert adapter.unknown_by_aspect["train"]["tail"] == 2


def test_unknown_labels_are_masked_out_of_the_loss():
    import torch

    from sperm_sorting.morphology.model import MorphologyLoss

    loss = MorphologyLoss()
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0], [0.0, 0.0, 0.0, -50.0]], requires_grad=True)
    known = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
    with_unknown = torch.tensor([[1.0, 0.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]])
    total = float(loss(logits, with_unknown).detach())
    assert total == pytest.approx(float(loss(logits[:1], known).detach()))
    loss(logits, with_unknown).backward()
    assert torch.all(logits.grad[1] == 0)


def test_known_per_aspect_and_fully_known_filters():
    from training.common.morphology_data import fully_known, known_per_aspect

    values = {"head": np.array([0.1, 0.2, 0.3]), "tail": np.array([0.4, 0.5, 0.6])}
    labels = {"head": np.array([0, -1, 1]), "tail": np.array([1, 0, -1])}
    v, lab = known_per_aspect(values, labels)
    assert v["head"].tolist() == [0.1, 0.3] and lab["tail"].tolist() == [1, 0]
    v, lab = fully_known(values, labels)
    assert v["head"].tolist() == [0.1] and lab["tail"].tolist() == [1]


def test_fixed_window_crop_keeps_physical_size():
    image = np.full((200, 200), 200, np.uint8)
    cv2.ellipse(image, (60, 100), (6, 4), 0, 0, 360, 60, -1)   # small head
    cv2.ellipse(image, (140, 100), (12, 8), 0, 0, 360, 60, -1)  # head twice as big
    ex = CropExtractor(CropConfig(window_um=9.0), um_per_px=0.12)
    small = ex.crop_box(image, BoundingBox(54, 96, 66, 104))
    large = ex.crop_box(image, BoundingBox(128, 92, 152, 108))

    def dark(c: np.ndarray) -> int:
        return int((c < 0.5).sum())

    assert 3.0 < dark(large) / dark(small) < 5.0  # area ratio ~4 survives
    with pytest.raises(CalibrationError):
        CropExtractor(CropConfig(window_um=9.0)).crop_box(image, BoundingBox(54, 96, 66, 104))


def test_crop_box_matches_runtime_crop_settings():
    image = np.full((96, 96), 200, np.uint8)
    cv2.ellipse(image, (48, 48), (12, 7), 0, 0, 360, 60, -1)
    crop = CropExtractor(CropConfig()).crop_box(image, BoundingBox(36, 41, 60, 55))
    assert crop.shape == (128, 128)
    assert crop.dtype == np.float32
    assert crop.min() == pytest.approx(0.0) and crop.max() == pytest.approx(1.0)


def test_calibration_bundle_round_trips_crop(tmp_path):
    from sperm_sorting.cropping.extractor import crop_signature
    from sperm_sorting.morphology.calibration import CalibrationBundle

    sig = crop_signature(CropConfig(window_um=9.0))
    bundle = CalibrationBundle(
        temperatures=dict.fromkeys(("head", "acrosome", "vacuole", "tail"), 1.0),
        thresholds=dict.fromkeys(("head", "acrosome", "vacuole", "tail"), 0.5),
        crop=sig,
    )
    path = bundle.save_json(tmp_path / "calibration.json")
    assert CalibrationBundle.load_json(path).crop == sig


def test_pipeline_refuses_model_trained_on_other_crop():
    from types import SimpleNamespace

    from sperm_sorting.cropping.extractor import crop_signature
    from sperm_sorting.errors import ConfigurationError
    from sperm_sorting.runtime.pipeline import Pipeline

    trained = SimpleNamespace(calibration=SimpleNamespace(crop=crop_signature(CropConfig())))
    same = SimpleNamespace(cfg=SimpleNamespace(crop=CropConfig()))
    Pipeline._check_crop_matches_model(same, trained)  # no error
    other = SimpleNamespace(cfg=SimpleNamespace(crop=CropConfig(window_um=9.0)))
    with pytest.raises(ConfigurationError, match="window_um"):
        Pipeline._check_crop_matches_model(other, trained)
    legacy = SimpleNamespace(calibration=SimpleNamespace(crop={}))
    Pipeline._check_crop_matches_model(other, legacy)  # nothing recorded: no check
