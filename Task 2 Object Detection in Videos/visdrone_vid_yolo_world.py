"""YOLO-World: окно + FPS + запись MP4. --video или --sequence."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

WEIGHTS = "yolov8s-worldv2.pt"
OUT_SUB = "_detect"
CLASSES = ["person", "car", "truck", "motorcycle or bicycle", "bus"]
_PAL = [(60, 76, 231), (43, 43, 240), (240, 180, 100), (209, 206, 0), (32, 165, 218)]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SEQ_FPS = 12.0


def draw(frame: np.ndarray, boxes, names: dict[int, str]) -> np.ndarray:
    out = np.ascontiguousarray(frame, dtype=np.uint8).copy()
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    cf = boxes.conf.cpu().numpy()
    cl = boxes.cls.cpu().numpy().astype(int)
    for i in range(len(xyxy)):
        x1, y1 = int(xyxy[i][0]), int(xyxy[i][1])
        x2, y2 = int(xyxy[i][2]), int(xyxy[i][3])
        cid = cl[i]
        lab = f"{names.get(cid, str(cid))} {cf[i]:.2f}"
        col = _PAL[cid % len(_PAL)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, lab, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return np.ascontiguousarray(out, dtype=np.uint8)


def run_loop(model, names, imgsz, conf, device, writer, frames, max_n: int):
    cv2.namedWindow("detect", cv2.WINDOW_AUTOSIZE)
    t0 = time.perf_counter()
    n = 0
    for img in frames:
        if max_n > 0 and n >= max_n:
            break
        t1 = time.perf_counter()
        fps_txt = 1.0 / max(t1 - t0, 1e-9)
        t0 = t1
        r = model.predict(source=img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        vis = draw(img, r.boxes, names)
        cv2.putText(vis, f"FPS {fps_txt:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        writer.write(vis)
        cv2.imshow("detect", vis)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        n += 1
    cv2.destroyWindow("detect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=None)
    ap.add_argument("--sequence", type=Path, default=None)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(WEIGHTS)
    model.set_classes(CLASSES)
    names = {int(k): str(v) for k, v in model.names.items()}

    if a.video:
        vp = a.video.resolve()
        cap = cv2.VideoCapture(str(vp))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        outp = (vp.parent / OUT_SUB / f"{vp.stem}_detect.mp4").resolve()
        outp.parent.mkdir(parents=True, exist_ok=True)
        wr = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        def gen_cap():
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                yield fr

        run_loop(model, names, a.imgsz, a.conf, device, wr, gen_cap(), a.max_frames)
        wr.release()
        cap.release()
        print(outp)
        return

    if not a.sequence:
        raise SystemExit("--video или --sequence")
    sd = a.sequence.resolve()
    paths = sorted(
        [p for p in sd.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT],
        key=lambda p: (int(p.stem), "") if p.stem.isdigit() else (10**15, p.name.lower()),
    )
    if a.max_frames > 0:
        paths = paths[: a.max_frames]
    h, w = cv2.imread(str(paths[0])).shape[:2]
    outp = (sd.parent / OUT_SUB / f"{sd.name}_detect.mp4").resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), SEQ_FPS, (w, h))

    def gen_seq():
        for p in paths:
            im = cv2.imread(str(p))
            if im.shape[0] != h or im.shape[1] != w:
                im = cv2.resize(im, (w, h))
            yield im

    run_loop(model, names, a.imgsz, a.conf, device, wr, gen_seq(), 0)
    wr.release()
    print(outp)


if __name__ == "__main__":
    main()
