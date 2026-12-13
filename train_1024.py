from ultralytics import YOLO

model = YOLO("runs/detect/visdrone_s640/weights/best.pt")

model.train(
    data="VisDrone.yaml",
    epochs=30,             # 30 tur
    imgsz=1024,
    batch=8,
    patience=10,           # 10 tur boyunca gelişme olmazsa erken durur
    device="mps",
    name="visdrone_s1024",
)