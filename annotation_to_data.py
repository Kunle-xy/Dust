import pandas as pd
import os
import shutil

# Define paths
annotation = "Label_studio_10_16.csv"
Training_Data = "Training_Data"
RGB_images = os.path.join(Training_Data, "RGB_images")
s3_bucket = "rgb.only.dataset/"

# Create directories if they don't exist
os.makedirs(RGB_images, exist_ok=True)

# Read the CSV file
df = pd.read_csv(annotation)
df = df[['choice', 'image']]

def remove_s3_and_prefix(row):
    row = row.split("//")[-1]  # Remove S3 prefix
    if row.startswith(s3_bucket):
        row = row.replace(s3_bucket, "")  # Remove s3_bucket prefix
    return row

df['image'] = df['image'].apply(remove_s3_and_prefix)

# Define source root folder
source_root_folder = ""  # Parent directory containing rgb_crops

# Function to find and copy images
def copy_images(row):
    image_path = row['image']
    path_parts = image_path.split("/")
    if len(path_parts) > 1:
        subfolder = "/".join(path_parts[:-1])  # e.g., rgb_crops/red_truck_high
        filename = path_parts[-1]  # e.g., frame_00508.jpg
    else:
        subfolder = ""
        filename = image_path
    
    video_name = subfolder.split("/")[-1] if subfolder else "unknown_video"
    
    # Handle DJI video names
    if video_name.startswith("DJI_"):
        base_name = video_name.split("_")[0]
        number_part = video_name.split("_")[1]
        try:
            number_part = str(int(number_part) + 1).zfill(4)
        except ValueError:
            number_part = "0000"
        video_name = f"{base_name}_{number_part}_T"
    
    # Construct source path
    rgb_source_base = os.path.join(source_root_folder, subfolder).lstrip("/")
    rgb_source_path = None
    for root, dirs, files in os.walk(rgb_source_base):
        if filename in files:
            rgb_source_path = os.path.join(root, filename)
            break
    
    # Copy file if found
    if rgb_source_path:
        dest_filename = f"{video_name}_{filename}"
        rgb_dest_path = os.path.join(RGB_images, dest_filename)
        shutil.copy2(rgb_source_path, rgb_dest_path)
        print(f"Copied {rgb_source_path} to {rgb_dest_path}")
    else:
        print(f"Warning: RGB image {image_path} not found in {rgb_source_base}")

# Apply the copy function
df.apply(copy_images, axis=1)

# Count images in destination folder
rgb_count = len(os.listdir(RGB_images))
print(f"RGB images copied: {rgb_count}")











# import pandas as pd
# import os
# import cv2 as cv
# import numpy as np
# import shutil

# # Define paths
# annotation = "Label_studio_10_16.csv" #"dust_annotation.csv"
# Training_Data = "Training_Data"
# RGB_images = os.path.join(Training_Data, "RGB_images")
# Thermal_images = os.path.join(Training_Data, "Thermal_images")
# s3_bucket  = "rgb.only.dataset/"

# # Create directories if they don't exist
# os.makedirs(Training_Data, exist_ok=True)
# os.makedirs(RGB_images, exist_ok=True)
# # os.makedirs(Thermal_images, exist_ok=True)

# # Read the CSV file
# df = pd.read_csv(annotation)
# df = df[['choice', 'image']]

# def remove_s3_and_prefix(row):
#     row = row.split("//")[-1]  # Remove S3 prefix
#     if row.startswith(s3_bucket):
#         row = row.replace(s3_bucket, "")  # Remove s3_bucket prefix
#     return row

# df['image'] = df['image'].apply(remove_s3_and_prefix)

# # Define source root folder
# source_root_folder = "rgb_crops"  # Root where rgb_crops and thermal_frames reside

# # Function to find and copy images with debug and pair validation
# def copy_images(row):
#     image_path = row['image']
#     # print(f"Searching for image pair: {image_path}")
    
#     # Split the path into components
#     path_parts = image_path.split("/")
#     if len(path_parts) > 1:
#         subfolder = "/".join(path_parts[:-1])  # e.g., "rgb_crops/50mph_video_rgb" or "rgb_crops/DJI_0407_W"
#         filename = path_parts[-1]  # e.g., "frame_00141.jpg"
#     else:
#         subfolder = ""
#         filename = image_path
    
#     # Extract video name safely
#     video_name_parts = subfolder.split("/") if subfolder else []
#     video_name = video_name_parts[-1] if video_name_parts else "unknown_video"  # Default to "unknown_video"
    
#     # Adjust video name for DJI videos
#     if video_name.startswith("DJI_"):
#         # Replace the number before '_rgb' or '_ir' with the next number
#         base_name = video_name.split("_")[0]  # e.g., "DJI"
#         number_part = video_name.split("_")[1]  # e.g., "0407"
#         # letter_part = video_name.split("_")[2]  # e.g., "W"

#         #add 1 to the number part and replace it
#         try:
#             number_part = str(int(number_part) + 1).zfill(4)  # Increment and pad with zeros
#         except ValueError:
#             number_part = "0000"
#         video_name = f"{base_name}_{number_part}_T"  # e.g., "DJI_0408_T"

    
#     # Construct full source paths
#     rgb_source_base = os.path.join(source_root_folder, subfolder)

#     # thermal_source_base = os.path.join(source_root_folder, "thermal_frames", video_name.replace("_rgb", "_ir"))  # Adjust for thermal frames
    
#     # Search for RGB image
#     rgb_source_path = None
#     for root, dirs, files in os.walk(rgb_source_base):
#         if filename in files:
#             rgb_source_path = os.path.join(root, filename)
#             break
    
#     # # Search for Thermal image
#     # thermal_source_path = None
#     # for root, dirs, files in os.walk(thermal_source_base):
#     #     if filename in files:
#     #         thermal_source_path = os.path.join(root, filename)
#     #         break
    
#     # Validate and copy pair
#     # if rgb_source_path and thermal_source_path:
#     #     # Construct destination filenames with video name
#     #     dest_filename = f"{video_name}_{filename}"
#     #     rgb_dest_path = os.path.join(RGB_images, dest_filename)
#     #     thermal_dest_path = os.path.join(Thermal_images, dest_filename.replace("_rgb", "_ir").replace("_ir", "_ir"))  # Ensure _ir for thermal
        
#     #     shutil.copy2(rgb_source_path, rgb_dest_path)
#     #     shutil.copy2(thermal_source_path, thermal_dest_path)
#     #     # print(f"Found and copied RGB image from {rgb_source_path} to {rgb_dest_path}")
#     #     # print(f"Found and copied Thermal image from {thermal_source_path} to {thermal_dest_path}")
#     # else:
#     #     if not rgb_source_path:
#     #         print(f"Warning: RGB image {image_path} not found in {rgb_source_base}")
#     #     if not thermal_source_path:
#     #         print(f"Warning: Thermal image {image_path} not found in {thermal_source_base}")
#     print(rgb_source_path)
#     if rgb_source_path:
#         # Construct destination filenames with video name
#         dest_filename = f"{video_name}_{filename}"
#         rgb_dest_path = os.path.join(RGB_images, dest_filename)
#         # thermal_dest_path = os.path.join(Thermal_images, dest_filename.replace("_rgb", "_ir").replace("_ir", "_ir"))  # Ensure _ir for thermal
        
#         shutil.copy2(rgb_source_path, rgb_dest_path)
#         # shutil.copy2(thermal_source_path, thermal_dest_path)
#         # print(f"Found and copied RGB image from {rgb_source_path} to {rgb_dest_path}")
#         # print(f"Found and copied Thermal image from {thermal_source_path} to {thermal_dest_path}")
#     else:
#         if not rgb_source_path:
#             print(f"Warning: RGB image {image_path} not found in {rgb_source_base}")
#         # if not thermal_source_path:
#         #     print(f"Warning: Thermal image {image_path} not found in {thermal_source_base}")

# # Apply the copy function to each row
# df.apply(copy_images, axis=1)

# # Count images in destination folders
# rgb_count = len(os.listdir(RGB_images))
# # thermal_count = len(os.listdir(Thermal_images))
# print(f"RGB images copied: {rgb_count}")
# # print(f"Thermal images copied: {thermal_count}")
# # if rgb_count != thermal_count:
# #     print(f"Warning: Mismatch in RGB ({rgb_count}) and Thermal ({thermal_count}) image counts!")

# # print(df.head())

# if __name__ == "__main__":
#     pass