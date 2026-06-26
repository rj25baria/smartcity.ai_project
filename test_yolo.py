from ultralytics import YOLO
import cv2

model = YOLO("yolov8l.pt")

img = cv2.imread("testest.png")

results = model(img)

print(results[0].boxes)