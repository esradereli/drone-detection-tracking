import cv2
from PIL import Image

VIDEO = "videos/drone_static_zone.mp4"
OUTPUT = "assets/zone_demo.gif"
START_SEC = 12
DURATION_SEC = 5
GIF_FPS = 8
WIDTH = 640

cap = cv2.VideoCapture(VIDEO)
video_fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(START_SEC * video_fps))

step = max(1, round(video_fps / GIF_FPS))
frames = []
i = 0
while len(frames) < DURATION_SEC * GIF_FPS:
    ok, frame = cap.read()
    if not ok:
        break
    if i % step == 0:
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (WIDTH, int(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))
    i += 1
cap.release()

frames[0].save(
    OUTPUT,
    save_all=True,
    append_images=frames[1:],
    duration=int(1000 / GIF_FPS),
    loop=0,
    optimize=True,
)
print(f"GIF kaydedildi: {OUTPUT} ({len(frames)} kare)")