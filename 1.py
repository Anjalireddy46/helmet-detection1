from ultralytics import YOLO

# Load YOLOv8 nano model
model = YOLO("yolov8n.pt")

# Train model
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    device="cpu"  # change to 0 if you have GPU
)

print("Training completed ✅")
