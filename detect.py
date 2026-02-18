from ultralytics import YOLO

model = YOLO("runs/detect/train10/weights/best.pt")

model.predict(
    source=0,   # change to video path if needed
    conf=0.5,
    show=True
)
