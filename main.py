import cv2 as cv
import numpy as np
from ultralytics import YOLO
import torch

video_path = "Videos/DJI_0407_W.MP4"
cap = cv.VideoCapture(video_path)

# Load YOLOv8 model and move to GPU
model = YOLO('yolov8l.pt')
model.to('cuda')  # Use GPU

classlist = model.names
vehicle_classes = {"car", "truck", "bus"}

# Define polygon points manually (adjust for your video resolution)
road_polygon = np.array([
    [400, 1080],   # Bottom-left
    [430, 563],    # Top-left
    [500, 563],   # Top-right
    [1000, 1080]   # Bottom-right
], dtype=np.int32)


# Get FPS and frame delay
fps = cap.get(cv.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 33

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video stream")
        break

    # Run detection
    results = model.predict(source=frame, conf=0.05, imgsz=960, verbose=False)

    # Draw road polygon on frame
    cv.polylines(frame, [road_polygon], isClosed=True, color=(0, 0, 255), thickness=3)

    if results[0].boxes is not None and results[0].boxes.data is not None:
        boxes = results[0].boxes.xyxy  # GPU tensor
        class_indices = results[0].boxes.cls
        confidences = results[0].boxes.conf

        for box, class_index, confidence in zip(boxes, class_indices, confidences):
            label_name = classlist[int(class_index)]
            if label_name not in vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box.tolist())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # center of the box

            # Check if center is inside polygon
            inside = cv.pointPolygonTest(road_polygon, (cx, cy), measureDist=False)
            if inside < 0:
                continue  # Skip boxes outside the road polygon

            # Draw bounding box and label
            color = (0, 255, 0)
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            cv.putText(frame, f"{label_name} conf:{confidence:.2f}",
                       (x1, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Show result
    cv.imshow("Frame", frame)

    if cv.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
