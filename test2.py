import cv2 as cv
import matplotlib.pyplot as plt

# Specify video path
video_path = "DJi Dust Videos/Buchanan/red_truck_high.mp4"

# Initialize video capture
cap = cv.VideoCapture(video_path)
if not cap.isOpened():
    print(f"❌ Failed to open video: {video_path}")
    exit()

# Read a single frame
ret, frame = cap.read()
if not ret:
    print(f"❌ Failed to read frame from video: {video_path}")
    cap.release()
    exit()

# Convert BGR to RGB for matplotlib
frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

# Display frame
plt.imshow(frame_rgb)
plt.axis('off')
plt.title("Video Frame")
plt.show()

# Cleanup
cap.release()

# import matplotlib.pyplot as plt
# import numpy as np

# # Create a blank 640x480 black image
# blank_image = np.zeros((480, 640, 3), dtype=np.uint8)

# # Display with matplotlib
# plt.imshow(blank_image)
# plt.axis('off')
# plt.title("Blank Image Test")
# plt.show()
# print("✅ If you see a black image, matplotlib is working. Close the window to exit.")