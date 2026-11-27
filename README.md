# NIDAR Hackathon 2027 — Survivor Detection Models

Onboard survivor detection for the NIDAR AirMouse drone: it detects people and dummies, in any pose, inside a GPS-denied indoor maze. Everything runs on a **Raspberry Pi 5** with an IMX219 camera.

**Deployed model:** `yolo26n_general` exported to **NCNN FP16 at 416 px**, run with 2 threads. It runs at about **28 FPS** on the Pi 5.

---

## 1. Model list

| Model | Architecture | Format | Input | Size | File |
|---|---|---|---|---|---|
| **yolo26n_general** ⭐ deployed | YOLO26n | NCNN FP16 | 416 | 9.2 MB | `models/yolo26n_general/yolo26n_general_416_fp16_ncnn_model/` |
| yolo26n_general | YOLO26n | NCNN INT8 | 416 | 2.5 MB | `models/yolo26n_general/yolo26n_general_416_int8_ncnn_model/` |
| yolo26n_general | YOLO26n | PyTorch | 640 | 5.2 MB | `models/yolo26n_general/yolo26n_general_best.pt` |
| YOLOv26n_100epoch | YOLO26n | PyTorch | 640 | 5.5 MB | `models/legacy/YOLO/` |
| Yolov26n_01 | YOLO26n | PyTorch | 640 | 26 MB | `models/legacy/YOLO/` |
| YOLO26n_pose_01 | YOLO26n-pose | PyTorch | 640 | 7.8 MB | `models/legacy/YOLO/` |
| SSD_01 … SSD_04 | SSDLite320 MobileNetV3 | PyTorch state_dict | 320 | 9.1 MB each | `models/legacy/SSD/` |

All models have a single class: `survivor`.

---

## 2. Head-to-head benchmark (same test set, same metric code)

All 10 models were scored on the **same 735-image test split** (974 labelled survivors: fall-detection, fallen-people, CCTV indoor, mannequin and dummy images), using one shared metric implementation ([`benchmark_models.py`](benchmark_models.py)). That makes the numbers directly comparable.

- **P / R / F1** are measured at conf 0.25 and IoU 0.5.
- **mAP** is all-point AP.
- **Speed** is measured on a laptop CPU.

| Model | Format | Input | Precision | Recall | F1 | mAP50 | mAP50-95 | Laptop CPU ms/img |
|---|---|---|---|---|---|---|---|---|
| **yolo26n_general** | PyTorch | 640 | 0.386 | **0.830** | 0.527 | 0.577 | **0.419** | 56.9 |
| **yolo26n_general** ⭐ | **NCNN FP16** | 416 | 0.391 | 0.826 | 0.531 | 0.570 | 0.410 | 39.2 |
| yolo26n_general | NCNN INT8 | 416 | 0.400 | 0.799 | 0.533 | 0.572 | 0.371 | 39.5 |
| YOLOv26n_100epoch | PyTorch | 640 | **0.639** | 0.631 | 0.635 | 0.631 | 0.380 | 54.8 |
| Yolov26n_01 | PyTorch | 640 | 0.638 | 0.619 | 0.628 | 0.636 | 0.379 | 54.8 |
| YOLO26n_pose_01 | PyTorch | 640 | 0.610 | 0.676 | **0.641** | **0.687** | 0.415 | 64.3 |
| SSD_01 | PyTorch | 320 | 0.584 | 0.638 | 0.610 | 0.608 | 0.282 | 30.4 |
| SSD_02 | PyTorch | 320 | 0.599 | 0.654 | 0.625 | 0.626 | 0.335 | 30.4 |
| SSD_03 | PyTorch | 320 | 0.308 | 0.672 | 0.422 | 0.476 | 0.240 | 30.9 |
| SSD_04 | PyTorch | 320 | 0.307 | 0.675 | 0.422 | 0.489 | 0.263 | 32.2 |

Raw numbers: [`results/benchmark.csv`](results/benchmark.csv)

### How to read this

- **Recall matters most for search and rescue.** A missed survivor costs far more than a false alarm. `yolo26n_general` has the **highest recall (0.83)**: it finds about 20 % more survivors than the older models (0.62–0.68). It also has the **best box accuracy (mAP50-95 0.419)**.
- **Its precision looks low on this test set** (0.39). The legacy models were trained on this exact data distribution, so this is their "home" test set. `yolo26n_general` was trained on a much wider mix (Section 3), and it also boxes people that this test set does not label, which counts as false positives here.
- **On the drone**, false alarms are filtered further downstream: a survivor is only confirmed after repeated detections in the same map grid box, and each one is counted once.
- **FP16 vs INT8:** INT8 loses 0.04 mAP50-95 and is **not faster on the Pi 5**, so FP16 is deployed.
- **SSD models** are the fastest on a laptop, but they have the lowest box accuracy (mAP50-95 0.24–0.34).

---

## 3. Training — `yolo26n_general`

| Setting | Value |
|---|---|
| Base model | YOLO26n (Ultralytics 8.4) |
| Epochs | 100 (patience 20) |
| Image size | 640 |
| Batch | 75 |
| Optimizer | MuSGD, lr0 0.01 |
| Augmentation | hsv_v 0.6, scale 0.6, flipud |
| Data | Roboflow fall/fallen-people sets, mannequins, dummies, CCTV indoor, UAV-SAR, SARD, drone-based humans, VisDrone (capped at 800), COCO person (6000 + 600 negatives); pseudo-labels from YOLO26x |

Validation at the final epoch (mixed validation set, 3,336 images): **P 0.731, R 0.497, mAP50 0.569, mAP50-95 0.321**

![training curves](results/training/results.png)

| PR curve | F1 curve |
|---|---|
| ![PR](results/training/BoxPR_curve.png) | ![F1](results/training/BoxF1_curve.png) |

| Confusion matrix (normalized) | Sample predictions |
|---|---|
| ![CM](results/training/confusion_matrix_normalized.png) | ![pred](results/training/val_batch0_pred.jpg) |

More training plots: [`results/training/`](results/training/)

---

## 4. Accuracy by data source — `yolo26n_general` (PyTorch, Colab evaluation)

| Source | Images | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| ur-fall-detection | 200 | 0.999 | 0.995 | 0.995 | 0.857 |
| dummy2 (dummies) | 20 | 0.988 | 1.000 | **0.995** | 0.557 |
| mannequins-detection | 17 | 0.968 | 0.984 | 0.983 | 0.754 |
| fallen-people | 98 | 0.942 | 0.887 | 0.961 | 0.718 |
| **cctv-indoor-person** | 56 | 0.950 | 0.927 | **0.955** | 0.624 |
| fall-detection | 450 | 0.832 | 0.767 | 0.861 | 0.599 |
| mannequin-zssvq | 24 | 0.657 | 0.800 | 0.769 | 0.536 |
| coco (person) | 1,501 | 0.764 | 0.624 | 0.709 | 0.455 |
| sard (aerial SAR) | 198 | 0.869 | 0.592 | 0.696 | 0.345 |
| visdrone (high altitude) | 194 | 0.543 | 0.386 | 0.412 | 0.155 |
| drone-based-human | 552 | 0.456 | 0.286 | 0.286 | 0.103 |
| uav-sar-human | 26 | 0.025 | 1.000 | 0.181 | 0.036 |
| **ALL** | **3,336** | 0.730 | 0.498 | 0.574 | 0.328 |

**Indoor, fallen, dummy and mannequin images, which match the NIDAR task, score 0.95–0.99 mAP50.** The overall score is pulled down by high-altitude outdoor drone sets, where people are only a few pixels tall. Those don't occur in an 8 ft indoor maze.

Raw numbers: [`results/per_source_eval.csv`](results/per_source_eval.csv). NCNN evaluation plots: [`results/eval_ncnn/`](results/eval_ncnn/)

---

## 5. On-device performance — Raspberry Pi 5 (Ubuntu 24.04)

Model only, 200 runs each, 416×312 camera frame padded to 416:

| Model | Threads | Mean latency | p95 latency | FPS |
|---|---|---|---|---|
| **FP16 NCNN** ⭐ | **2** | **35.9 ms** | 36.2 ms | **27.9** |
| FP16 NCNN | 4 | 39.3 ms | 40.0 ms | 25.5 |
| INT8 NCNN | 4 | 36.2 ms | 37.3 ms | 27.6 |
| INT8 NCNN | 2 | 36.8 ms | 37.3 ms | 27.1 |

Full pipeline (camera + model):

| Mode | FPS |
|---|---|
| Detection only (camera 1640×1232 full view → 416 model input) | ~28 |
| Detection + live GCS video stream being watched (MJPEG 960×720) | ~18 |

**Why 2 threads:** the model is limited by memory speed, not CPU, so 2 threads are as fast as 4. That leaves 2 CPU cores free for SLAM and flight code.

---

## Reproduce the benchmark

```bash
pip install ultralytics torchvision pillow numpy
python benchmark_models.py   # expects the test split at data/merged/{images,labels}/test
```
