# Drone Object Detection, Tracking, Counting & Restricted-Zone Alerts

Detects, tracks and counts vehicles and people in drone (UAV) footage, and raises an alert when an object enters a user-defined restricted zone.
A **YOLO26s** model was fine-tuned on the **VisDrone2019-DET** dataset (first at 640 px, then at 1024 px), and **ByteTrack** assigns a persistent ID to every object across video frames.

![Tracking and counting demo](assets/demo.gif)

![Restricted-zone alert demo](assets/zone_demo.gif)

---

## Highlights

- **Fine-tuning:** COCO-pretrained YOLO26s adapted to aerial imagery (10 VisDrone classes), then re-trained at higher resolution for small objects: **0.40 → 0.50 mAP50**.
- **Tracking:** ByteTrack keeps a stable ID for each object between frames.
- **Counting:** unique objects are counted per class, with a minimum-track-length filter that removes flickering detections.
- **Restricted-zone alerts:** a polygon zone is drawn once; objects whose ground point stays inside it are logged as violations (CSV + snapshot).
- **Camera-motion compensation:** the zone stays fixed to the ground even when the drone drifts (optical flow + RANSAC homography).

---

## Results

### Validation set (VisDrone2019-DET val, 548 images, 38,759 objects)

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO26s @ 640 (50 epochs) | 0.515 | 0.404 | 0.403 | 0.234 |
| **YOLO26s @ 1024 (+30 epochs)** | **0.587** | **0.492** | **0.504** | **0.306** |

### Per-class mAP50

| Class | @ 640 | **@ 1024** |
|---|---|---|
| car | 0.789 | **0.858** |
| bus | 0.555 | **0.667** |
| pedestrian | 0.448 | **0.614** |
| motor | 0.471 | **0.597** |
| van | 0.435 | **0.524** |
| truck | 0.371 | **0.466** |
| people | 0.353 | **0.457** |
| tricycle | 0.294 | **0.383** |
| bicycle | 0.150 | **0.270** |
| awning-tricycle | 0.160 | **0.208** |

Every class improved at 1024 px. The largest gains are on small objects (pedestrian +0.17, bicycle +80% relative), which confirms that the 640 px input was too small for aerial views where objects are only a few pixels wide.

### Training curves (640 px run)

![Training curves](assets/results.png)

Training and validation losses decrease steadily and the validation loss does not rise, so there is no sign of overfitting. The sharp drop in training loss at epoch 40 comes from mosaic augmentation being switched off for the last 10 epochs (Ultralytics default).

### Improving count accuracy

The first version counted every new track ID immediately. Small, distant objects whose confidence oscillated around the threshold were repeatedly lost and re-detected, receiving a new ID each time (ID switches).

Fix: raise the confidence threshold (0.3 → 0.4) and count an object only if it is tracked for at least 15 frames (0.5 s at 30 fps).

| Class (at t = 13 s) | Before | After | Ground truth |
|---|---|---|---|
| van | 22 | **1** | 1 |
| pedestrian | 78 | 12 | — |
| car | 170 | 79 | — |

---

## Restricted-zone alerts

1. `select_zone.py` opens the first video frame; the zone corners are clicked with the mouse and saved to `zone.json`.
2. `zone_alert.py` checks, for every tracked object, whether the **bottom-centre of its box** (where it touches the ground) is inside the zone.
3. An object becomes a **violation** after staying inside for **10 consecutive frames** (≈0.33 s), so boundary flicker does not cause false alarms. Each track ID is counted once.
4. The zone turns red, an alert banner appears, and each violation is saved to `violations/violations.csv` (ID, class, entry time, last seen, duration) with a snapshot image.

**Camera-motion compensation.** The zone is drawn in pixel coordinates, so a drifting drone would make it slide off the crosswalk. Every frame, corner points on the static background (detected objects masked out) are tracked with Lucas–Kanade optical flow, a frame-to-frame homography is estimated with RANSAC, and the zone is warped onto the current frame. Comparing each frame with the *first* frame failed on 70% of frames as the view changed; frame-to-frame tracking failed on **0 of 1,381** frames.

The only allowed classes are configurable (`ALERT_CLASSES`); bicycles and tricycles are not monitored.

---

## How it works

```
video frame ──► YOLO26s (fine-tuned) ──► detections (box, class, confidence)
                                              │
                                              ▼
                                   ByteTrack (ID assignment)
                                     │                     │
                                     ▼                     ▼
              per-ID frame counter              zone check (ground point in polygon,
              count IDs seen ≥ 15 frames         zone warped by camera motion)
                                     │                     │
                                     ▼                     ▼
                       live per-class counts      violations: CSV + snapshots + alert
```

---

## Training setup

| | 640 px run | 1024 px run |
|---|---|---|
| Starting weights | YOLO26s (COCO-pretrained) | best model of the 640 px run |
| Dataset | VisDrone2019-DET (≈6,500 train / 548 val images) | same |
| Epochs | 50 | 30 |
| Image size | 640 | 1024 |
| Batch size | 16 | 8 |
| Hardware | Apple M4 Pro, PyTorch MPS | same |
| Training time | 7.3 h | 10.6 h |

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
python train.py          # 640 px
python train_1024.py     # continue at 1024 px

# 4. Track and count objects (video at videos/drone.mp4)
python track.py

# 5. Restricted-zone alerts (video at videos/drone_static.mp4)
python select_zone.py    # click the zone corners, press Enter
python zone_alert.py

# 6. Create a demo GIF from an output video
python make_gif.py
```

In `track.py` and `zone_alert.py`, set `MODEL` to the weights you want to use and keep `imgsz=1024` for the 1024 px model.

---

## Project structure

```
drone-detection/
├── assets/              # demo GIFs and training plots for this README
├── weights/best.pt      # fine-tuned YOLO26s model (1024 px)
├── download_data.py     # downloads VisDrone and converts labels
├── train.py             # fine-tuning at 640 px
├── train_1024.py        # continued fine-tuning at 1024 px
├── track.py             # detection + tracking + counting on video
├── select_zone.py       # draw the restricted zone on the first frame
├── zone.json            # saved zone corners
├── zone_alert.py        # restricted-zone violation detection
├── make_gif.py          # creates demo GIFs
└── requirements.txt
```

---

## Limitations

- **Traffic lights seen from above** are sometimes detected as `people`, `bicycle` or `tricycle`. VisDrone has no labelled top-down traffic lights, so the model maps them to the most similar class.
- **ID switches for distant objects:** small cars far from the camera can still receive new IDs, so car counts may be slightly higher than reality.
- **Crowded pedestrians:** people standing close together are often merged or missed.
- **Pixel-based zone:** camera-motion compensation assumes a mostly flat scene and small motion between frames; small errors can accumulate over long videos (drift). A real UAV system would define the zone with GPS coordinates (geofence) and project it using the drone's position and camera pose.
- **Domain gap:** VisDrone images come mostly from Chinese cities; performance may drop on footage with very different camera angles, altitudes or environments.

## Possible improvements

- Add hard-negative examples (top-down traffic lights, poles) to remove the most common false positives.
- A larger model (YOLO26m) or tiled inference (SAHI) for very small objects.
- Line-crossing counting instead of counting unique IDs.
- Data augmentation or re-sampling for under-represented classes (bicycle, awning-tricycle).

---

## Acknowledgements

- **Dataset:** [VisDrone](https://github.com/VisDrone/VisDrone-Dataset), AISKYEYE team, Tianjin University.
- **Framework:** [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Tracker:** ByteTrack (Zhang et al., 2022).
- **Demo videos:** Miguel Martinez on [Pexels](https://www.pexels.com/video/8564838/) (tracking), Gabriel Ferreira on [Pexels](https://www.pexels.com/video/14608705/) (zone alerts).

## License

AGPL-3.0, following the Ultralytics license.
