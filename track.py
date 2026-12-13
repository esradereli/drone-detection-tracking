from collections import defaultdict

import cv2
from ultralytics import YOLO

MODEL = "runs/detect/visdrone_s1024/weights/best.pt"
VIDEO = "videos/drone.mp4"
OUTPUT = "videos/drone_tracked.mp4"
CONF = 0.4         # güven eşiği: bunun altındaki tespitler atılır
MIN_FRAMES = 15    # bir nesne en az bu kadar karede görülmeli (30 fps'de 0.5 sn)

model = YOLO(MODEL)

cap = cv2.VideoCapture(VIDEO)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

track_frames = defaultdict(int)  # ID -> kaç karede görüldü
track_class = {}                 # ID -> sınıf adı


def get_counts():
    """Yalnızca yeterince uzun takip edilen ID'leri sınıflarına göre say."""
    counts = defaultdict(int)
    for track_id, n_frames in track_frames.items():
        if n_frames >= MIN_FRAMES:
            counts[track_class[track_id]] += 1
    return counts


while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=CONF,
        imgsz=1024,
        device="mps",
        verbose=False,
    )
    r = results[0]

    if r.boxes.id is not None:
        classes = r.boxes.cls.int().tolist()
        ids = r.boxes.id.int().tolist()
        for cls, track_id in zip(classes, ids):
            track_frames[track_id] += 1
            track_class[track_id] = r.names[cls]

    frame_out = r.plot(line_width=1)

    counts = get_counts()
    cv2.rectangle(frame_out, (5, 5), (260, 15 + 30 * max(len(counts), 1)), (0, 0, 0), -1)
    y = 35
    for name in sorted(counts):
        cv2.putText(frame_out, f"{name}: {counts[name]}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 30

    writer.write(frame_out)

cap.release()
writer.release()

print("Toplam sayım:", dict(get_counts()))
print("Video kaydedildi:", OUTPUT)