from ultralytics import YOLO

model = YOLO("runs/detect/visdrone_s640/weights/best.pt")

model.train(
    data="VisDrone.yaml",
    epochs=30,
    imgsz=1024,
    batch=8,
    patience=10,
    device="mps",
    name="visdrone_s1024",
)