import cv2 as cv
import numpy as np
from ultralytics import YOLO
import os
import torch
import re

# Specify video paths
# video_path = "DJi Dust Videos/First Pass/50mph_video_rgb.MP4"
# thermal_path = "DJi Dust Videos/First Pass/50mph_video_ir.MP4"

# video_path = "DJi Dust Videos/Oskaloosa/DJI_0314_W.MP4"
# thermal_path = "DJi Dust Videos/Oskaloosa/DJI_0315_T.MP4"

video_path = "Raw Dust Videos/Buchanan/red_truck_high.mp4"
# thermal_path = "DJi Dust Videos/Buchanan/red_truck_50mph.mp4"

# video_path = "Old_Videos/DJI_0407_W.MP4"
# thermal_path = "Old_Videos/DJI_0408_T.MP4"  # Replace with your actual thermal video path

cap = cv.VideoCapture(video_path)
# thermal_cap = cv.VideoCapture(thermal_path)

# Load YOLOv8 model and move to GPU
model = YOLO('yolov8l.pt')
model.to('cuda')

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
    print(
        "❌ Couldn't read video.")
    exit()

clone = frame.copy()

# Resize display window to fit screen
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
cv.namedWindow("Select Road Area", cv.WINDOW_NORMAL)
cv.resizeWindow("Select Road Area", DISPLAY_WIDTH, DISPLAY_HEIGHT)
cv.setMouseCallback("Select Road Area", draw_polygon)

print("🖱 Click exactly 4 corners of the road polygon.")
print("✅ Press ENTER or SPACE when done, ESC to cancel.")

# Create output base folders if they don't exist
os.makedirs("rgb_crops", exist_ok=True)
os.makedirs("thermal_frames", exist_ok=True)

# Extract video file names without extension for subfolder names
base = os.path.basename(video_path)          # 'red_truck_high.mp4'
rgb_video_name = os.path.splitext(base)[0]      
# thermal_video_name = re.sub(r'\.MP4$', '', os.path.basename(thermal_path))  # e.g., "0mph_video_ir"

# Create subfolders using video names
rgb_output_folder = os.path.join("rgb_crops_test_for_paper", rgb_video_name)
# thermal_output_folder = os.path.join("thermal_frames", thermal_video_name)
os.makedirs(rgb_output_folder, exist_ok=True)
print(f"✅ Created folder: {rgb_output_folder}")
# os.makedirs(thermal_output_folder, exist_ok=True)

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
        # thermal_cap.release()
        cv.destroyAllWindows()
        exit()

cv.destroyWindow("Select Road Area")
road_polygon = np.array(polygon_points, dtype=np.int32)

# Get dynamic resolution of RGB and thermal
rgb_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
rgb_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
# ret, thermal_sample = thermal_cap.read()
if not ret:
    print("❌ Couldn't read thermal video.")
    exit()
# thermal_height, thermal_width = thermal_sample.shape[:2]

cap.set(cv.CAP_PROP_POS_FRAMES, 0)
fps = cap.get(cv.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 33

TARET = 224

# while cap.isOpened() and thermal_cap.isOpened():
while cap.isOpened():
    ret, frame = cap.read()
    frame_copy = frame.copy()  # Keep a copy for drawing
    # ret_thermal, thermal_frame = thermal_cap.read()
    # if not ret or not ret_thermal:
    #     print("End of video stream")
    #     break
    if not ret:
        print("End of video stream")
        break

    # Synchronize frame indices
    frame_idx = int(cap.get(cv.CAP_PROP_POS_FRAMES))
    # thermal_cap.set(cv.CAP_PROP_POS_FRAMES, frame_idx)

    results = model.predict(source=frame, conf=0.05, imgsz=960, verbose=False)
    cv.polylines(frame, [road_polygon], isClosed=True, color=(0, 0, 255), thickness=3)

    if results[0].boxes is not None and results[0].boxes.data is not None:
        boxes = results[0].boxes.xyxy
        class_indices = results[0].boxes.cls
        confidences = results[0].boxes.conf

    # Inside the main loop, after detecting objects
    for box, class_index, confidence in zip(boxes, class_indices, confidences):
        label_name = classlist[int(class_index)]
        if label_name not in vehicle_classes:
            continue

        x1, y1, x2, y2 = map(int, box.tolist())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        inside = cv.pointPolygonTest(road_polygon, (cx, cy), False)
        if inside < 0:
            encroached = False
        else:
            encroached = True

        color = (255, 255, 0)
        cv.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv.putText(frame, f"{label_name} conf:{confidence:.2f}",
                   (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 2, color, 3)

        # Compute enlarged box in RGB space with padding
        w = x2 - x1
        h = y2 - y1
        def center_square_from_frame(frame, cx, cy, side):
            H, W = frame.shape[:2]
            # Cap the side so it fits inside the image
            side = int(min(side, H, W))
            # Centered window
            x1 = int(round(cx - side / 2))
            y1 = int(round(cy - side / 2))
            # Clamp, but keep size == side where possible
            x1 = max(0, min(x1, W - side))
            y1 = max(0, min(y1, H - side))
            x2 = x1 + side
            y2 = y1 + side
            return frame[y1:y2, x1:x2]

        TARGET = 224

        # ...inside your loop, after you compute x1,y1,x2,y2 and cx,cy...
        w = x2 - x1
        h = y2 - y1

        if w >= TARGET or h >= TARGET:
            # Rule 1: crop a square with the larger size, then resize to 224
            side = max(w, h)
        else:
            # Rule 2: both < 224 → crop a 224×224 square (clamped to frame edges)
            side = TARGET

        # Make the square crop directly from the original frame (not the pre-cropped rgb_crop)
        square_crop = center_square_from_frame(frame_copy, cx, cy, side)

        # Finally resize to the target input size
        rgb_processed = cv.resize(square_crop, (TARGET, TARGET), interpolation=cv.INTER_AREA)


        # Save RGB and corresponding thermal frame
        if rgb_processed.size > 0:
            rgb_filename = f"frame_{crop_counter:05d}.jpg"
            cv.imwrite(os.path.join(rgb_output_folder, rgb_filename), rgb_processed)
            thermal_filename = f"frame_{crop_counter:05d}.jpg"
            # cv.imwrite(os.path.join(thermal_output_folder, thermal_filename), thermal_frame)  # Save full thermal frame
            crop_counter += 1

        # Debug: Visualize thermal bounding box (optional)
        # thermal_display = thermal_frame.copy()
        # tx1 = max(int(nx1 * (thermal_width / rgb_width)), 0)
        # ty1 = max(int(ny1 * (thermal_height / rgb_height)), 0)
        # tx2 = min(int(nx2 * (thermal_width / rgb_width)), thermal_width - 1)
        # ty2 = min(int(ny2 * (thermal_height / rgb_height)), thermal_height - 1)
        # cv.rectangle(thermal_display, (tx1, ty1), (tx2, ty2), (255, 255, 0), 1)
        # cv.imshow("Thermal Frame", thermal_display)

        # print(f"RGB Crop Size: {rgb_processed.shape}")
        print(f"RGB Processed Size: {rgb_processed.shape}")
        # print(f"Thermal Frame Size: {thermal_frame.shape}")

    if frame_idx == 1:
        cv.namedWindow("Frame", cv.WINDOW_NORMAL)
        cv.resizeWindow("Frame", DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv.imshow("Frame", frame)
    if cv.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
# thermal_cap.release()
cv.destroyAllWindows()