import cv2 as cv
import numpy as np
from ultralytics import YOLO
import os
import torch
import re

# Function to resize frame for display while maintaining aspect ratio
def resize_for_display(frame, max_width=1280, max_height=720):
    """Resize frame to fit screen while maintaining aspect ratio"""
    h, w = frame.shape[:2]
    
    # Calculate scaling factor
    scale = min(max_width/w, max_height/h, 1.0)  # Don't upscale
    
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv.resize(frame, (new_w, new_h), interpolation=cv.INTER_AREA), scale
    return frame, 1.0

# Specify video paths
path = ["Buchanan/Trailer_vid.mp4", "Buchanan/red_truck_high.mp4", "Buchanan/red_truck_25mph.mp4",\
        "First Pass/50mph_video_rgb.MP4", \
              "First Pass/30mph_video_rgb.MP4", "First Pass/25mph_video_rgb.MP4", "First Pass/0mph_video_rgb.MP4", "First Pass/35mph_video_rgb.MP4", \
                "Second Pass/40mph_video_rgb.MP4", "Second Pass/Extra_50mph_video_rgb.MP4", "Second Pass/Extra_2_50mph_video_rgb.MP4",\
               "Old_Videos/DJI_0407_W.MP4"]
index = 1

video_path = path[index]
video_path = 'Raw Dust Videos/' + video_path
print(f"Processing video: {video_path}")

cap = cv.VideoCapture(video_path)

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
    print("❌ Couldn't read video.")
    exit()

# Store original dimensions
original_height, original_width = frame.shape[:2]

# Resize for comfortable viewing and get the scale factor
frame_display, scale_factor = resize_for_display(frame)

clone = frame_display.copy()
cv.namedWindow("Select Road Area")
cv.setMouseCallback("Select Road Area", draw_polygon)

print("🖱 Click exactly 4 corners of the road polygon.")
print("✅ Press ENTER or SPACE when done, ESC to cancel.")

# Create output base folders if they don't exist
TESTING ='rgb_crops'
os.makedirs(TESTING, exist_ok=True)
    
# Extract video file name without extension for subfolder name
base = os.path.basename(video_path)  # 'Trailer_vid.mp4'
rgb_video_name = os.path.splitext(base)[0]

# Create subfolder using video name
rgb_output_folder = os.path.join(TESTING, rgb_video_name)
os.makedirs(rgb_output_folder, exist_ok=True)
print(f"✅ Created folder: {rgb_output_folder}")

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

# Scale polygon points back to original frame coordinates
if scale_factor < 1.0:
    scaled_polygon_points = [(int(x / scale_factor), int(y / scale_factor)) for x, y in polygon_points]
    print(f"✅ Scaled polygon from display ({scale_factor:.2f}x) to original resolution")
else:
    scaled_polygon_points = polygon_points

road_polygon = np.array(scaled_polygon_points, dtype=np.int32)

# Display the frame with the selected road polygon for verification
temp_frame = clone.copy()
# Draw on the display-sized frame using original (not scaled) points
cv.polylines(temp_frame, [np.array(polygon_points)], isClosed=True, color=(255, 0, 0), thickness=3)

cv.putText(temp_frame, "Road Polygon Selected. Press any key to continue.", (30, 40),
           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
cv.imshow("Road Polygon Verification", temp_frame)
print("✅ Displaying frame with road polygon. Press any key to continue.")
cv.waitKey(0)  # Wait for any key press
cv.destroyWindow("Road Polygon Verification")

# Get dynamic resolution of RGB
rgb_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
rgb_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))

cap.set(cv.CAP_PROP_POS_FRAMES, 0)
fps = cap.get(cv.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 33

TARGET = 224
PADDING = 10  # Padding to add on each side (10 pixels)

def center_square_from_frame(frame, cx, cy, side):
    H, W = frame.shape[:2]
    # Add padding to the side length (10 pixels on each side, so +20 total)
    padded_side = side + 2 * PADDING
    # Cap the side so it fits inside the image
    padded_side = int(min(padded_side, H, W))
    # Centered window
    x1 = int(round(cx - padded_side / 2))
    y1 = int(round(cy - padded_side / 2))
    # Clamp, but keep size == padded_side where possible
    x1 = max(0, min(x1, W - padded_side))
    y1 = max(0, min(y1, H - padded_side))
    x2 = x1 + padded_side
    y2 = y1 + padded_side
    return frame[y1:y2, x1:x2]

# Flag to track if a vehicle has encroached the road
road_encroached = False

while cap.isOpened():
    ret, frame = cap.read()
    frame_copy = frame.copy()  # Keep a copy at full resolution for cropping
    if not ret:
        print("End of video stream")
        break

    # Synchronize frame indices
    frame_idx = int(cap.get(cv.CAP_PROP_POS_FRAMES))

    results = model.predict(source=frame, conf=0.05, imgsz=960, verbose=False)
    cv.polylines(frame, [road_polygon], isClosed=True, color=(0, 0, 255), thickness=3)

    # Initialize a flag to track if any vehicle was detected in this frame
    vehicle_detected = False

    if results[0].boxes is not None and results[0].boxes.data is not None:
        boxes = results[0].boxes.xyxy
        class_indices = results[0].boxes.cls
        confidences = results[0].boxes.conf

        for box, class_index, confidence in zip(boxes, class_indices, confidences):
            label_name = classlist[int(class_index)]
            if label_name not in vehicle_classes:
                continue

            vehicle_detected = True  # Mark that a vehicle was detected

            x1, y1, x2, y2 = map(int, box.tolist())
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            inside = cv.pointPolygonTest(road_polygon, (cx, cy), False)
            if inside >= 0:
                road_encroached = True  # Set flag when a vehicle encroaches the road
                encroached = True
            else:
                encroached = False

            color = (255, 255, 0)
            cv.rectangle(frame, (x1, y1), (x2, y2), color, 1)
            cv.putText(frame, f"{label_name} conf:{confidence:.2f}",
                       (x1, y1 - 5), cv.FONT_HERSHEY_SIMPLEX, 1, color, 1)

            # Only process vehicles inside the road polygon
            if inside >= 0:
                # Compute enlarged box in RGB space with padding
                w = x2 - x1
                h = y2 - y1

                if w >= TARGET or h >= TARGET:
                    # Rule 1: crop a square with the larger size, then resize to 224
                    side = max(w, h)
                else:
                    # Rule 2: both < 224 → crop a 224×224 square (clamped to frame edges)
                    side = TARGET

                # Make the square crop directly from the original frame with padding
                square_crop = center_square_from_frame(frame_copy, cx, cy, side)

                # Resize to the target input size
                rgb_processed = cv.resize(square_crop, (TARGET, TARGET), interpolation=cv.INTER_AREA)

                # Save RGB frame
                if rgb_processed.size > 0:
                    rgb_filename = f"frame_{crop_counter:05d}.jpg"
                    cv.imwrite(os.path.join(rgb_output_folder, rgb_filename), rgb_processed)
                    crop_counter += 1

                print(f"RGB Processed Size: {rgb_processed.shape}")

    # If no vehicles were detected and a vehicle has previously encroached, process the entire road polygon
    if not vehicle_detected and road_encroached:
        # Find the bounding box of the road polygon
        x_coords = [pt[0] for pt in road_polygon]
        y_coords = [pt[1] for pt in road_polygon]
        leftmost = min(x_coords)
        rightmost = max(x_coords)
        topmost = min(y_coords)
        bottommost = max(y_coords)

        # Compute the width and height of the bounding box
        w = rightmost - leftmost
        h = bottommost - topmost

        # Determine the side length for a square crop
        if w >= TARGET or h >= TARGET:
            side = max(w, h)
        else:
            side = TARGET

        # Compute the center of the polygon
        cx = (leftmost + rightmost) // 2
        cy = (topmost + bottommost) // 2

        # Crop a square region centered on the polygon with padding
        square_crop = center_square_from_frame(frame_copy, cx, cy, side)

        # Resize to the target size
        rgb_processed = cv.resize(square_crop, (TARGET, TARGET), interpolation=cv.INTER_AREA)

        # Save the cropped road section
        if rgb_processed.size > 0:
            rgb_filename = f"frame_{crop_counter:05d}.jpg"
            cv.imwrite(os.path.join(rgb_output_folder, rgb_filename), rgb_processed)
            crop_counter += 1

        print(f"RGB Processed Size (Road Section): {rgb_processed.shape}")

    # Resize for display before showing
    display_frame, _ = resize_for_display(frame)
    cv.imshow("Frame", display_frame)
    
    if cv.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()