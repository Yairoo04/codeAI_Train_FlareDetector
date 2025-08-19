from ultralytics import YOLO

model = YOLO("yolov8s.pt")

results = model.train(
    data="fire_person.yaml",
    epochs=10,
    imgsz=640,
    batch=16,
    device="cpu"
)
