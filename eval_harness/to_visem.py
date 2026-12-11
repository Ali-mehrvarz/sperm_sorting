"""Convert stage4_preview videos+annotations to VISEM-Tracking layout (Train/<vid>/images, labels, labels_ftid)."""
import json, sys
from pathlib import Path
import cv2
DATA = Path("/home/hannan/Downloads/morphology_class_grid/outputs/stage4_preview/video")
OUT = Path(sys.argv[1]) / "Train"
for i in range(8):
    vid = f"vid-{i:06d}"
    d = OUT / vid
    for sub in ("images", "labels", "labels_ftid"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(DATA / "videos" / f"{vid}.mp4"))
    frames = [json.loads(l) for l in (DATA / "annotations" / f"{vid}_frames.jsonl").open()]
    for f in frames:
        ok, img = cap.read()
        assert ok, (vid, f["frame_id"])
        H, W = img.shape[:2]
        stem = f"{vid}_frame_{f['frame_id']}"
        cv2.imwrite(str(d / "images" / f"{stem}.png"), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        a, b = [], []
        for o in f["objects"]:
            if not o.get("visible", True):
                continue
            x1, y1, x2, y2 = o["head_bbox_xyxy_px"]
            xc, yc, w, h = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H
            a.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
            b.append(f"{o['track_id']} 0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        (d / "labels" / f"{stem}.txt").write_text("\n".join(a) + ("\n" if a else ""))
        (d / "labels_ftid" / f"{stem}.txt").write_text("\n".join(b) + ("\n" if b else ""))
    print(vid, len(frames))
