import json

import cv2
import numpy as np

VIDEO = "videos/drone_static.mp4"
ZONE_FILE = "zone.json"
SCALE = 0.5  # 1080p kare ekrana sığsın diye yarı boyutta gösterilir

# Videonun ilk karesini al
cap = cv2.VideoCapture(VIDEO)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit("Video okunamadı: " + VIDEO)

small = cv2.resize(frame, None, fx=SCALE, fy=SCALE)
points = []  # gerçek (tam boyut) koordinatlar


def on_click(event, x, y, flags, param):
    # Sol tıklama: tıklanan noktayı tam boyut koordinata çevirip ekle
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([int(x / SCALE), int(y / SCALE)])


cv2.namedWindow("Bolge sec")
cv2.setMouseCallback("Bolge sec", on_click)

while True:
    show = small.copy()
    pts = (np.array(points) * SCALE).astype(np.int32)
    for p in pts:
        cv2.circle(show, tuple(int(v) for v in p), 5, (0, 0, 255), -1)
    if len(pts) > 1:
        cv2.polylines(show, [pts], len(pts) > 2, (0, 0, 255), 2)
    cv2.putText(show, "Sol tik: nokta | u: geri al | Enter: kaydet | q: cik",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("Bolge sec", show)

    key = cv2.waitKey(20) & 0xFF
    if key == ord("u") and points:      # son noktayı geri al
        points.pop()
    elif key == 13 and len(points) >= 3:  # Enter: kaydet
        with open(ZONE_FILE, "w") as f:
            json.dump(points, f)
        print(f"Bölge kaydedildi: {ZONE_FILE} ({len(points)} köşe)")
        break
    elif key == ord("q"):               # kaydetmeden çık
        print("Kaydedilmedi.")
        break

cv2.destroyAllWindows()