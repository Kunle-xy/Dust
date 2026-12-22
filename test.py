import cv2 as cv
import numpy as np
from ultralytics import YOLO
import os
import torch

# Check if GPU is available and if not, use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Specify video paths
path = ["DJi Dust Videos/Buchanan/Trailer_vid.mp4", "DJi Dust Videos/Buchanan/red_truck_high.mp4", "DJi Dust Videos/Buchanan/red_truck_25mph.mp4",\
        "DJi Dust Videos/First Pass/50mph_video_rgb.MP4", \
              "DJi Dust Videos/First Pass/30mph_video_rgb.MP4", "DJi Dust Videos/First Pass/25mph_video_rgb.MP4", "DJi Dust Videos/First Pass/0mph_video_rgb.MP4", "DJi Dust Videos/First Pass/35mph_video_rgb.MP4", \
                "DJi Dust Videos/Second Pass/40mph_video_rgb.MP4", "DJi Dust Videos/Second Pass/Extra_50mph_video_rgb.MP4", "DJi Dust Videos/Second Pass/Extra_2_50mph_video_rgb.MP4",\
               ]

index = 5
video_path = path[index]
print(f"Processing video: {video_path}")
thermal_path = "DJi Dust Videos/First Pass/0mph_video_ir.MP4"  # Replace with your actual thermal video path


cap = cv.VideoCapture(video_path)
thermal_cap = cv.VideoCapture(thermal_path)

# Load YOLOv8 model and move to GPU
model = YOLO('yolov8l.pt')
model.to(device)

classlist = model.names
vehicle_classes = {"car", "truck", "bus", "drone"}

# Store polygon points
polygon_points = []

click_instructions = [
    "Click TOP-LEFT corner of the road",
    "Click TOP-RIGHT corner of the road",
    "Click BOTTOM-RIGHT corner of the road",
    "Click BOTTOM-LEFT corner of the road"
]

def draw_polygon(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN and len(polygon_points) < 4:
        polygon_points.append((x, y))
        print(f"✅ {click_instructions[len(polygon_points)-1]} selected at {x}, {y}")

ret, frame = cap.read()
if not ret:
    print("❌ Couldn't read video.")
    exit()

clone = frame.copy()
cv.namedWindow("Select Road Area")
cv.setMouseCallback("Select Road Area", draw_polygon)

print("🖱 Click exactly 4 corners of the road polygon.")
print("✅ Press ENTER or SPACE when done, ESC to cancel.")



# Create output folders if they don't exist
os.makedirs("rgb_crops", exist_ok=True)
os.makedirs("thermal_crops", exist_ok=True)

crop_counter = 1  # Initialize counter


while True:
    temp_frame = clone.copy()

    for pt in polygon_points:
        cv.circle(temp_frame, pt, 5, (0, 255, 0), -1)
    if len(polygon_points) == 4:
        cv.polylines(temp_frame, [np.array(polygon_points)], isClosed=True, color=(255, 0, 0), thickness=2)

    if len(polygon_points) < 4:
        cv.putText(temp_frame, click_instructions[len(polygon_points)], (30, 40),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv.imshow("Select Road Area", temp_frame)
    key = cv.waitKey(1) & 0xFF

    if key in [13, 32]:  # ENTER or SPACE
        if len(polygon_points) == 4:
            break
        else:
            print("⚠️ You must select exactly 4 points.")
    elif key == 27:  # ESC
        print("❌ Selection cancelled.")
        cap.release()
        cv.destroyAllWindows()
        exit()

cv.destroyWindow("Select Road Area")
road_polygon = np.array(polygon_points, dtype=np.int32)

# Get dynamic resolution of RGB and thermal
rgb_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
rgb_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
ret, thermal_sample = thermal_cap.read()
if not ret:
    print("❌ Couldn't read thermal video.")
    exit()
thermal_height, thermal_width = thermal_sample.shape[:2]

# print(f"RGB Video Resolution: {rgb_width}x{rgb_height}")
# print(f"Thermal Video Resolution: {thermal_width}x{thermal_height}")

x_scale = thermal_width / rgb_width
y_scale = thermal_height / rgb_height

cap.set(cv.CAP_PROP_POS_FRAMES, 0)
fps = cap.get(cv.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 33

while cap.isOpened() and thermal_cap.isOpened():
    ret, frame = cap.read()
    ret_thermal, thermal_frame = thermal_cap.read()
    if not ret or not ret_thermal:
        print("End of video stream")
        break

    results = model.predict(source=frame, conf=0.05, imgsz=960, verbose=False)
    cv.polylines(frame, [road_polygon], isClosed=True, color=(0, 0, 255), thickness=3)

    if results[0].boxes is not None and results[0].boxes.data is not None:
        boxes = results[0].boxes.xyxy
        class_indices = results[0].boxes.cls
        confidences = results[0].boxes.conf

        for box, class_index, confidence in zip(boxes, class_indices, confidences):
            label_name = classlist[int(class_index)]
            if label_name not in vehicle_classes:
                continue

            x1, y1, x2, y2 = map(int, box.tolist())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            inside = cv.pointPolygonTest(road_polygon, (cx, cy), False)
            if inside < 0:
                continue

            color = (255, 255, 0)
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            cv.putText(frame, f"{label_name} conf:{confidence:.2f}",
                       (x1, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 1, color, 1)

            # Compute enlarged box center and size (in RGB space)
            w = x2 - x1
            h = y2 - y1
            nw = int(w * 5)
            nh = int(h * 5)
            cx_rgb, cy_rgb = (x1 + x2) // 2, (y1 + y2) // 2

            # RGB box coordinates (clipped)
            nx1 = max(cx_rgb - nw // 2, 0)
            ny1 = max(cy_rgb - nh // 2, 0)
            nx2 = min(cx_rgb + nw // 2, rgb_width - 1)
            ny2 = min(cy_rgb + nh // 2, rgb_height - 1)

            # Crop RGB region
            rgb_crop = frame[ny1:ny2, nx1:nx2]

            # ---- Now do the same in thermal space using center and size ----
            # Convert center and size to thermal space
            cx_thermal = int(cx_rgb * x_scale)
            cy_thermal = int(cy_rgb * y_scale)
            tw = int(nw * x_scale)
            th = int(nh * y_scale)

            # Thermal box coordinates (clipped)
            tx1 = max(cx_thermal - tw // 2, 0)
            ty1 = max(cy_thermal - th // 2, 0)
            tx2 = min(cx_thermal + tw // 2, thermal_width - 1)
            ty2 = min(cy_thermal + th // 2, thermal_height - 1)

            # Crop thermal region
            thermal_crop = thermal_frame[ty1:ty2, tx1:tx2]

            # Check size match (optional)
            # Save both thermal and RGB crops without resizing
            if thermal_crop.size > 0 and rgb_crop.size > 0:
                filename = f"frame_{crop_counter:05d}.jpg"
                cv.imwrite(os.path.join("rgb_crops", filename), rgb_crop)
                cv.imwrite(os.path.join("thermal_crops", filename), thermal_crop)
                crop_counter += 1




    cv.imshow("Frame", frame)
    if cv.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
thermal_cap.release()
cv.destroyAllWindows()