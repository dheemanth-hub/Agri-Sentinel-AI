from ultralytics import YOLO

model = YOLO("Plant_disease.pt")
model = YOLO("insects.pt")

model.predict(source = "0",show=True,conf=0.6)
