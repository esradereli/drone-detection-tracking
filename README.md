# Drone Object Detection, Tracking & Counting

Detects, tracks and counts vehicles and people in drone (UAV) footage.
A **YOLO26s** model was fine-tuned on the **VisDrone2019-DET** dataset, and **ByteTrack** assigns a persistent ID to every object across video frames.

![Demo](assets/demo.gif)

---

## Highlights

- **Fine-tuning:** COCO-pretrained YOLO26s adapted to aerial imagery (10 VisDrone classes).
- **Tracking:** ByteTrack keeps a stable ID for each object between frames.
- **Counting:** unique objects are counted per class, with a minimum-track-length filter that removes flickering detections.
- **Real-time capable:** ~0.9 ms model inference per image on an Apple M4 Pro (MPS).

---

## Results

### Validation set (VisDrone2019-DET val, 548 images, 38,759 objects)

| Metric | Value |
|---|---|
| Precision | 0.515 |
| Recall | 0.404 |
| **mAP50** | **0.403** |
| mAP50-95 | 0.234 |

For comparison, a 1-epoch trial run on 10% of the data reached only **0.086 mAP50**.

### Per-class mAP50

| Class | mAP50 | | Class | mAP50 |
|---|---|---|---|---|
| car | **0.789** | | truck | 0.371 |
| bus | 0.555 | | people | 0.353 |
| motor | 0.471 | | tricycle | 0.294 |
| pedestrian | 0.448 | | awning-tricycle | 0.160 |
| van | 0.435 | | bicycle | 0.150 |

Large or frequent classes (car, bus) perform best. Bicycles and awning-tricycles are only a few pixels wide in aerial views and have few training examples, so they are the hardest.

### Training curves

![Training curves](assets/results.png)

Training and validation losses decrease steadily and the validation loss does not rise, so there is no sign of overfitting. mAP plateaus after ~35 epochs. The sharp drop in training loss at epoch 40 comes from mosaic augmentation being switched off for the last 10 epochs (Ultralytics default).

### Improving count accuracy

The first version counted every new track ID immediately. Small, distant objects whose confidence oscillated around the threshold were repeatedly lost and re-detected, receiving a new ID each time (ID switches). This inflated the counts.

Fix: raise the confidence threshold (0.3 → 0.4) and count an object only if it is tracked for at least 15 frames (0.5 s at 30 fps).

| Class (at t = 13 s) | Before | After | Ground truth |
|---|---|---|---|
| van | 22 | **1** | 1 |
| pedestrian | 78 | 12 | — |
| car | 170 | 79 | — |

---

## How it works

```
video frame ──► YOLO26s (fine-tuned) ──► detections (box, class, confidence)
                                              │
                                              ▼
                                   ByteTrack (ID assignment)
                                              │
                                              ▼
                     per-ID frame counter ──► count IDs seen ≥ 15 frames
                                              │
                                              ▼
                         annotated video with live per-class counts
```

---

## Training setup

| | |
|---|---|
| Base model | YOLO26s (COCO-pretrained) |
| Dataset | VisDrone2019-DET (train ≈ 6,500 images, val 548 images) |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 16 |
| Hardware | Apple M4 Pro, PyTorch MPS backend |
| Training time | 7.3 hours |

---

## Usage

```bash
# 1. Environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download VisDrone (~2.3 GB) and convert labels to YOLO format
python download_data.py

# 3. Train (optional – trained weights are included in weights/best.pt)
python train.py

# 4. Track and count objects in a video
#    (put your video at videos/drone.mp4, set MODEL in track.py)
python track.py

# 5. Create a demo GIF from the output video
python make_gif.py
```

---

## Project structure

```
drone-detection/
├── assets/              # demo GIF and training plots for this README
├── weights/best.pt      # fine-tuned YOLO26s model
├── download_data.py     # downloads VisDrone and converts labels
├── train.py             # fine-tuning script
├── track.py             # detection + tracking + counting on video
├── make_gif.py          # creates the demo GIF
└── requirements.txt
```

---

## Limitations

- **ID switches for distant objects:** small cars far from the camera can still receive new IDs, so car counts may be slightly higher than reality.
- **False positives:** thin vertical objects such as traffic lights are sometimes detected as `people`.
- **Missed detections in shadow:** pedestrians in shaded areas are often not detected.
- **Domain gap:** VisDrone images come mostly from Chinese cities; performance may drop on footage with very different camera angles, altitudes or environments.

## Possible improvements

- Higher input resolution (`imgsz=1024`) or a larger model (YOLO26m) for small objects.
- Tiled inference (SAHI) for very small objects in high-resolution frames.
- Line-crossing or region-based counting instead of counting unique IDs.
- Data augmentation or re-sampling for under-represented classes (bicycle, awning-tricycle).

---

## Acknowledgements

- **Dataset:** [VisDrone](https://github.com/VisDrone/VisDrone-Dataset), AISKYEYE team, Tianjin University.
- **Framework:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Tracker:** ByteTrack (Zhang et al., 2022).
- **Demo video:** Miguel Martinez on [Pexels](https://www.pexels.com/video/8564838/).

## License

AGPL-3.0, following the Ultralytics license.
