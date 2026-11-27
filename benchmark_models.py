"""Score every survivor model on the SAME test split with ONE metric implementation.

YOLO (.pt, pose .pt, NCNN) and torchvision SSDLite are all run as plain box predictors, then scored here,
so the numbers are directly comparable.

    python benchmark_models.py            -> results/benchmark.csv (+ printed table)
Metrics: P, R, F1 at conf 0.25 (IoU 0.5), mAP50, mAP50-95 (all-point AP), CPU ms/img on this laptop.
"""
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TEST = HERE / 'data' / 'merged' / 'images' / 'test'
LABELS = HERE / 'data' / 'merged' / 'labels' / 'test'
MODELS = HERE.parent / 'Models'
GENERAL = Path(r'C:\Users\quant\Downloads\runs_general-20261121T011346Z-1-001\runs_general\yolo26n_general\weights\best.pt')
OUT = HERE / 'results' / 'benchmark.csv'
CONF = 0.25


def iou(a, b):
    """a: (4,), b: (N,4) xyxy."""
    lt, rb = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 1)
    area = lambda x: np.prod(x[..., 2:] - x[..., :2], -1)
    return inter / (area(a) + area(b) - inter + 1e-9)


def match(preds, gts, thr):
    """preds: list of (img, conf, box); gts: {img: (N,4)}. Returns conf array, tp array (sorted by conf desc)."""
    preds = sorted(preds, key=lambda p: -p[1])
    used = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    tp = np.zeros(len(preds))
    for i, (img, _, box) in enumerate(preds):
        g = gts[img]
        if len(g):
            o = iou(box, g)
            j = int(o.argmax())
            if o[j] >= thr and not used[img][j]:
                used[img][j], tp[i] = True, 1
    return np.array([p[1] for p in preds]), tp


def ap(tp, n_gt):
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    c = np.cumsum(tp)
    rec, prec = c / n_gt, c / np.arange(1, len(tp) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]  # precision envelope
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def score(preds, gts):
    n_gt = sum(len(g) for g in gts.values())
    conf, tp50 = match(preds, gts, 0.5)
    k = conf >= CONF
    p = tp50[k].sum() / max(k.sum(), 1)
    r = tp50[k].sum() / max(n_gt, 1)
    maps = [ap(match(preds, gts, t)[1], n_gt) for t in np.arange(0.5, 0.96, 0.05)]
    return dict(P=p, R=r, F1=2 * p * r / max(p + r, 1e-9), mAP50=maps[0], **{'mAP50-95': float(np.mean(maps))})


def load_gts(imgs):
    gts = {}
    for f in imgs:
        w, h = Image.open(f).size
        lab = LABELS / (f.stem + '.txt')
        rows = [list(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        b = np.array(rows).reshape(-1, 4)
        gts[f.name] = np.c_[(b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h,
                            (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h]
    return gts


def yolo_predictor(path, imgsz, task=None):
    from ultralytics import YOLO
    m = YOLO(str(path), task=task)

    def run(f):
        r = m.predict(str(f), conf=0.001, imgsz=imgsz, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    return run


def ssd_predictor(path):
    import torch
    import torchvision
    from torchvision.transforms.functional import to_tensor
    m = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2,
                                                                  score_thresh=0.001, detections_per_img=100)
    m.load_state_dict(torch.load(path, map_location='cpu'))
    m.eval()

    def run(f):
        with torch.no_grad():
            o = m([to_tensor(Image.open(f).convert('RGB'))])[0]
        return o['boxes'].numpy(), o['scores'].numpy()
    return run


def main():
    imgs = sorted(TEST.glob('*.*'))
    gts = load_gts(imgs)
    models = [
        ('yolo26n_general (best.pt)', 'YOLO26n', 'PyTorch', 640, lambda: yolo_predictor(GENERAL, 640)),
        ('yolo26n_general FP16 NCNN', 'YOLO26n', 'NCNN FP16', 416,
         lambda: yolo_predictor(MODELS / 'yolo26n_general_416_fp16_ncnn_model', 416, 'detect')),
        ('yolo26n_general INT8 NCNN', 'YOLO26n', 'NCNN INT8', 416,
         lambda: yolo_predictor(MODELS / 'yolo26n_general_416_int8_ncnn_model', 416, 'detect')),
        ('YOLOv26n_100epoch', 'YOLO26n', 'PyTorch', 640, lambda: yolo_predictor(MODELS / 'YOLO' / 'YOLOv26n_100epoch.pt', 640)),
        ('Yolov26n_01', 'YOLO26n', 'PyTorch', 640, lambda: yolo_predictor(MODELS / 'YOLO' / 'Yolov26n_01.pt', 640)),
        ('YOLO26n_pose_01', 'YOLO26n-pose', 'PyTorch', 640, lambda: yolo_predictor(MODELS / 'YOLO' / 'YOLO26n_pose_01.pt', 640)),
    ] + [(f'SSD_0{i}', 'SSDLite320 MobileNetV3', 'PyTorch', 320,
          lambda i=i: ssd_predictor(MODELS / 'SSD' / f'SSD_0{i}.pt')) for i in range(1, 5)]

    rows = []
    for name, arch, fmt, imgsz, make in models:
        run = make()
        run(imgs[0])  # warm-up
        preds, t = [], time.perf_counter()
        for f in imgs:
            boxes, confs = run(f)
            preds += [(f.name, float(c), b) for b, c in zip(boxes, confs)]
        ms = (time.perf_counter() - t) / len(imgs) * 1000
        s = score(preds, gts)
        rows.append({'model': name, 'architecture': arch, 'format': fmt, 'imgsz': imgsz,
                     **{k: round(v, 3) for k, v in s.items()}, 'laptop_cpu_ms': round(ms, 1)})
        print(rows[-1], flush=True)

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f'\n{len(imgs)} test images, {sum(len(g) for g in gts.values())} survivors -> {OUT}')


if __name__ == '__main__':
    # self-check of the metric code: a perfect predictor scores 1.0, an empty one 0.0
    g = {'a': np.array([[0, 0, 10, 10.]]), 'b': np.array([[5, 5, 20, 20.]])}
    assert abs(score([('a', .9, g['a'][0]), ('b', .8, g['b'][0])], g)['mAP50-95'] - 1) < 1e-6
    assert score([], g)['mAP50'] == 0
    main()
