from ultralytics import YOLO

model = YOLO("yolo26s.pt")

model.train(
    data="VisDrone.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device="mps",
    name="visdrone_s640",
)