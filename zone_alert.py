import csv
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = "runs/detect/visdrone_s1024/weights/best.pt"
VIDEO = "videos/drone_static.mp4"
ZONE_FILE = "zone.json"
OUTPUT = "videos/drone_static_zone.mp4"
LOG_FILE = "violations/violations.csv"
SNAP_DIR = "violations/snapshots"

CONF = 0.4
MIN_FRAMES_IN_ZONE = 10
ALERT_CLASSES = {"pedestrian", "people", "car", "van", "truck", "bus", "motor"}
MATCH_SCALE = 0.5  # kamera hareketi hesabı yarı boyutta yapılır (hız için)

RED, GREEN, YELLOW, WHITE = (0, 0, 255), (0, 200, 0), (0, 255, 255), (255, 255, 255)

with open(ZONE_FILE) as f:
    zone_ref = np.array(json.load(f), dtype=np.float32)  # ilk karede çizilen bölge

os.makedirs(SNAP_DIR, exist_ok=True)
model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

# Kamera hareketi telafisi
prev_gray = None      # bir önceki kare (gri, küçük)
prev_pts = None       # bir önceki karedeki köşe noktaları
H_total = np.eye(3)   # ilk kareden şimdiki kareye toplam dönüşüm
lost_frames = 0

streak = defaultdict(int)
enter_frame = {}
violations = {}
frame_no = 0


def small_gray(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=MATCH_SCALE, fy=MATCH_SCALE)


def find_points(gray, boxes):
    """Sabit zemindeki köşe noktalarını bul; araç ve insan kutularını hariç tut."""
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (int(x1 * MATCH_SCALE), int(y1 * MATCH_SCALE)),
                      (int(x2 * MATCH_SCALE), int(y2 * MATCH_SCALE)), 0, -1)
    return cv2.goodFeaturesToTrack(gray, maxCorners=800, qualityLevel=0.01,
                                   minDistance=8, mask=mask)


def step_homography(prev_gray, gray, prev_pts):
    """Bir önceki kareden bu kareye olan küçük kamera hareketi; başarısızsa None."""
    if prev_pts is None or len(prev_pts) < 15:
        return None
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
    good = status.reshape(-1) == 1          # takip edilebilen noktalar
    if good.sum() < 15:
        return None
    H, inliers = cv2.findHomography(prev_pts[good], next_pts[good], cv2.RANSAC, 3.0)
    if H is None or inliers.sum() < 15:
        return None
    return H


def current_zone(H):
    """İlk karedeki bölgeyi şimdiki kareye taşı."""
    pts = (zone_ref * MATCH_SCALE).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, H) / MATCH_SCALE
    return warped.reshape(-1, 2).astype(np.int32)


def in_zone(zone, x, y):
    return cv2.pointPolygonTest(zone, (float(x), float(y)), False) >= 0


while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_no += 1

    results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          conf=CONF, imgsz=1024, device="mps", verbose=False)
    r = results[0]
    all_boxes = r.boxes.xyxy.int().tolist()

    # --- Kamera hareketi: önceki kareyle karşılaştır, toplam dönüşümü güncelle ---
    gray = small_gray(frame)
    if prev_gray is not None:
        H_step = step_homography(prev_gray, gray, prev_pts)
        if H_step is None:
            lost_frames += 1                 # bu karede hareket hesaplanamadı
        else:
            H_total = H_step @ H_total       # küçük adımı toplama ekle
    zone = current_zone(H_total)
    prev_gray = gray
    prev_pts = find_points(gray, all_boxes)  # sonraki kare için yeni noktalar

    # --- İhlal kontrolü ---
    objects = []
    new_violations = []

    if r.boxes.id is not None:
        classes = r.boxes.cls.int().tolist()
        ids = r.boxes.id.int().tolist()

        for (x1, y1, x2, y2), cls, tid in zip(all_boxes, classes, ids):
            name = r.names[cls]
            px, py = (x1 + x2) // 2, y2
            inside = name in ALERT_CLASSES and in_zone(zone, px, py)

            if inside:
                if streak[tid] == 0:
                    enter_frame[tid] = frame_no
                streak[tid] += 1
            else:
                streak[tid] = 0

            if inside and streak[tid] >= MIN_FRAMES_IN_ZONE and tid not in violations:
                violations[tid] = {
                    "ihlal_no": len(violations) + 1,
                    "track_id": tid,
                    "sinif": name,
                    "giris_sn": round(enter_frame[tid] / fps, 2),
                    "son_gorulme_sn": round(frame_no / fps, 2),
                }
                new_violations.append(tid)

            if inside and tid in violations:
                violations[tid]["son_gorulme_sn"] = round(frame_no / fps, 2)

            violating = inside and tid in violations
            objects.append((tid, name, (x1, y1, x2, y2), (px, py), violating))

    active = sum(1 for o in objects if o[4])

    # --- Çizim ---
    zone_color = RED if active else GREEN
    overlay = frame.copy()
    cv2.fillPoly(overlay, [zone], zone_color)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
    cv2.polylines(frame, [zone], True, zone_color, 2)

    for tid, name, (x1, y1, x2, y2), (px, py), violating in objects:
        color = RED if violating else WHITE
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if violating else 1)
        cv2.circle(frame, (px, py), 3, color, -1)
        label = f"id:{tid} {name}" + (" IHLAL" if violating else "")
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.rectangle(frame, (5, 5), (300, 75), (0, 0, 0), -1)
    cv2.putText(frame, f"Ihlal sayisi: {len(violations)}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)
    cv2.putText(frame, f"Bolgede su an: {active}", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2)

    if active:
        cv2.rectangle(frame, (width // 2 - 230, 10), (width // 2 + 230, 60), RED, -1)
        cv2.putText(frame, "UYARI: BOLGE IHLALI", (width // 2 - 200, 47),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, WHITE, 3)

    for tid in new_violations:
        v = violations[tid]
        cv2.imwrite(f"{SNAP_DIR}/ihlal_{v['ihlal_no']:03d}_id{tid}_{v['sinif']}.jpg", frame)

    writer.write(frame)

cap.release()
writer.release()

with open(LOG_FILE, "w", newline="") as f:
    fields = ["ihlal_no", "track_id", "sinif", "giris_sn", "son_gorulme_sn", "sure_sn"]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for v in sorted(violations.values(), key=lambda v: v["ihlal_no"]):
        v["sure_sn"] = round(v["son_gorulme_sn"] - v["giris_sn"], 2)
        w.writerow(v)

print(f"Toplam ihlal: {len(violations)}")
print(f"Kamera takibi başarısız kare: {lost_frames} / {frame_no}")
print(f"Video: {OUTPUT}")