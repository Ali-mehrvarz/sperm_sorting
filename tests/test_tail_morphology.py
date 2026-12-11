"""Tail strip: direction estimate, geometry, and the pipeline's tail model."""

from __future__ import annotations

import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from sperm_sorting.config import TailCropConfig
from sperm_sorting.cropping.tail import TailCropper, tail_crop_signature
from sperm_sorting.errors import CalibrationError
from sperm_sorting.morphology.inference import RandomMorphologyEngine
from sperm_sorting.schemas.detection import BoundingBox
from sperm_sorting.schemas.enums import MorphologyStatus

UPP = 0.12  # um per pixel


def _sperm(direction_deg: float, size: int = 640) -> tuple[np.ndarray, tuple[float, float]]:
    """Bright background, dark head at the centre, dark 50 um tail at ``direction_deg``."""
    image = np.full((size, size), 210, np.uint8)
    cx = cy = size / 2
    cv2.ellipse(image, (int(cx), int(cy)), (17, 10), direction_deg, 0, 360, 60, -1)
    end = (
        int(cx + math.cos(math.radians(direction_deg)) * 50 / UPP),
        int(cy + math.sin(math.radians(direction_deg)) * 50 / UPP),
    )
    cv2.line(image, (int(cx), int(cy)), end, 90, 4)
    return image, (cx, cy)


@pytest.mark.parametrize("direction", [0.0, 37.0, 135.0, 200.0, 290.0])
def test_direction_estimate_finds_the_tail(direction):
    image, center = _sperm(direction)
    angle, contrast = TailCropper(TailCropConfig()).estimate_direction(image, center, UPP)
    error = abs((math.degrees(angle) - direction + 180) % 360 - 180)
    assert error <= 5.0 and contrast > 1.0


def test_strip_puts_the_tail_along_plus_x():
    image, center = _sperm(135.0, size=1200)
    cfg = TailCropConfig()
    strip = TailCropper(cfg).crop(image, center, UPP)
    h, w = cfg.output_size
    assert strip.image.shape == (h, w) and strip.image.dtype == np.float32
    assert strip.in_frame_fraction > 0.99
    dark = strip.image < 0.6
    tail_cols = slice(int(10 / 0.25), int(50 / 0.25))  # 6..46 um past the head centre
    on_axis = dark[h // 2 - 4 : h // 2 + 4, tail_cols].any(axis=0).mean()
    off_axis = dark[: h // 4, tail_cols].mean() + dark[-h // 4 :, tail_cols].mean()
    assert on_axis > 0.95 and off_axis < 0.01


def test_strip_reports_out_of_frame_and_needs_calibration():
    image, _ = _sperm(0.0)
    strip = TailCropper(TailCropConfig()).crop(image, (600.0, 320.0), UPP, direction_rad=0.0)
    assert strip.in_frame_fraction < 0.2
    with pytest.raises(CalibrationError):
        TailCropper(TailCropConfig()).crop(image, (320.0, 320.0))


def test_tail_config_requires_square_pixels():
    with pytest.raises(ValueError):
        TailCropConfig(length_um=64.0, width_um=20.0, output_size=(128, 256))


def _main_result(track_id: int):
    engine = RandomMorphologyEngine(seed=1, p_normal_rate=1.0)
    track = SimpleNamespace(track_id=track_id, crop=None)
    return engine.evaluate_track(track, np.zeros((128, 128), np.float32))


def _pipeline_stub(tail_engine, min_in_frame=0.7):
    from sperm_sorting.runtime.pipeline import Pipeline

    cfg = TailCropConfig(min_in_frame_fraction=min_in_frame)
    stub = SimpleNamespace(
        cfg=SimpleNamespace(crop=SimpleNamespace(tail=cfg)),
        tail_cropper=TailCropper(cfg, um_per_px=UPP),
        tail_morphology=tail_engine,
    )
    return stub, Pipeline._evaluate_tail


def test_tail_model_result_replaces_main_tail():
    image, (cx, cy) = _sperm(30.0)
    tail_engine = RandomMorphologyEngine(seed=2, p_normal_rate=0.0, model_id="tail-model")
    stub, evaluate = _pipeline_stub(tail_engine)
    track = SimpleNamespace(track_id=5, crop=None, best_frame=None)
    box = BoundingBox(cx - 17, cy - 10, cx + 17, cy + 10)
    out = evaluate(stub, track, SimpleNamespace(image=image), box, None, _main_result(5))
    assert out.status is MorphologyStatus.COMPLETE
    assert out.head.normal and not out.tail.normal and not out.all_four_normal
    assert out.meta["tail_model_id"] == "tail-model"
    assert abs(out.meta["tail_direction_deg"] - 30.0) < 5.0


def test_tail_out_of_frame_fails_closed():
    image, (cx, cy) = _sperm(0.0)  # 77 um frame: a 50 um tail from the centre runs out
    tail_engine = RandomMorphologyEngine(seed=2, p_normal_rate=1.0)
    stub, evaluate = _pipeline_stub(tail_engine)
    track = SimpleNamespace(track_id=5, crop=None, best_frame=None)
    box = BoundingBox(cx - 17, cy - 10, cx + 17, cy + 10)
    out = evaluate(stub, track, SimpleNamespace(image=image), box, None, _main_result(5))
    assert out.status is MorphologyStatus.NO_VALID_CROP
    assert not out.all_four_normal
    assert "tail" in out.failure_reason
    assert set(out.meta["main_model_p_normal"]) == {"head", "acrosome", "vacuole", "tail"}


def test_tail_signature_differs_from_head_signature():
    from sperm_sorting.config import CropConfig
    from sperm_sorting.cropping.extractor import crop_signature

    assert tail_crop_signature(TailCropConfig())["output_size"] != crop_signature(
        CropConfig()
    )["output_size"]


def test_adapter_tail_kind_cuts_strips(tmp_path):
    import json

    from datasets.adapters.spermfactory import SpermFactoryMorphologyAdapter, _split_of

    family = next(f"fam-{i}" for i in range(10_000) if _split_of(f"fam-{i}") == "train")
    (tmp_path / "morphology" / "annotations").mkdir(parents=True)
    (tmp_path / "morphology" / "images").mkdir(parents=True)
    image, (cx, cy) = _sperm(80.0)
    cv2.imwrite(str(tmp_path / "morphology" / "images" / "m.png"), image)
    record = {
        "scene_family_id": family,
        "image": {"file": "morphology/images/m.png"},
        "geometry": {"head_bbox": {"xyxy": [cx - 17, cy - 10, cx + 17, cy + 10]}},
        "calibration": {"um_per_pixel": UPP},
        "observed": {a: {"label": 0} for a in ("head", "acrosome", "vacuole", "tail")},
    }
    (tmp_path / "morphology" / "annotations" / "m.json").write_text(json.dumps(record))
    images, _labels = SpermFactoryMorphologyAdapter(tmp_path, kind="tail").load_split("train")
    assert images.shape == (1, 128, 256) and images.dtype == np.uint8


@pytest.mark.slow
def test_application_runs_the_tail_model_end_to_end():
    from tests.test_pipeline_integration import synthetic_config

    from sperm_sorting.app import Application

    # The 640x400 synthetic field at 0.0345 um/px is 22 um wide, far smaller
    # than the 64 um strip, so the in-frame gate is relaxed to reach the model.
    cfg = synthetic_config(**{"crop.tail.min_in_frame_fraction": "0.0"})
    app = Application(cfg)
    try:
        app.setup()
        pipeline = app.pipeline
        pipeline.tail_morphology = RandomMorphologyEngine(
            seed=3, p_normal_rate=0.0, model_id="tail-model"
        )
        pipeline.tail_cropper = TailCropper(
            cfg.crop.tail, um_per_px=cfg.calibration.optical.um_per_px
        )
        app.run()
    finally:
        app.close()
    results = [t.morphology for t in pipeline.tracks_by_id.values() if t.morphology]
    complete = [m for m in results if m.status is MorphologyStatus.COMPLETE]
    assert complete, "no track reached morphology"
    for m in complete:
        assert m.meta["tail_model_id"] == "tail-model"
        assert not m.tail.normal and not m.all_four_normal
