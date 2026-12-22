image_files = "rgb_crops/"

#plot the width, height of all the images in the fiolder

import os
import cv2 as cv
import matplotlib.pyplot as plt


def plot_image_sizes(image_folder):
    widths = []
    heights = []
    
    for filename in os.listdir(image_folder):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            img_path = os.path.join(image_folder, filename)
            img = cv.imread(img_path)
            if img is not None:
                height, width = img.shape[:2]
                widths.append(width)
                heights.append(height)
    
    plt.figure(figsize=(10, 5))
    plt.scatter(widths[:-10], heights[:-10], alpha=0.5)
    plt.title("Image Width vs Height")
    plt.xlabel("Width")
    plt.ylabel("Height")
    plt.grid(True)
    plt.xlim(0, max(widths) + 100)
    plt.ylim(0, max(heights) + 100)
    plt.show()

if __name__ == "__main__":
    plot_image_sizes(image_files)