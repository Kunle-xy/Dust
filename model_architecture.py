import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import models, transforms
from PIL import Image
import pandas as pd
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# === 1. Custom Dataset ===
class DustDataset(Dataset):
    def __init__(self, dataframe, rgb_dir, thermal_dir, rgb_transform=None, thermal_transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.rgb_dir = rgb_dir
        self.thermal_dir = thermal_dir
        self.rgb_transform = rgb_transform
        self.thermal_transform = thermal_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['image']
        label = row['choice']

        # Load RGB image
        if 'DJI' in img_name:
            # If the image name starts with DJI, replace DJI_0407_W with DJI_0408_T
            img_name = img_name.replace("DJI_0407_W", "DJI_0408_T")

        rgb_path = os.path.join(self.rgb_dir, img_name)
    
        rgb_img = Image.open(rgb_path).convert('RGB')

        if 'rgb' in img_name:
            img_name = img_name.replace('rgb', 'ir')

        thermal_path = os.path.join(self.thermal_dir, img_name)

        if not os.path.exists(thermal_path):
            raise FileNotFoundError(f"Thermal image not found: {thermal_path}")

        thermal_img = Image.open(thermal_path).convert('RGB')

        if self.rgb_transform:
            rgb_img = self.rgb_transform(rgb_img)
        if self.thermal_transform:
            thermal_img = self.thermal_transform(thermal_img)

        return rgb_img, thermal_img, label


# === 2. Thermal Mean/Std Calculation ===
def compute_thermal_mean_std(df, thermal_dir):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    all_pixels = []
    for img_name in tqdm(df['image'], desc="Computing mean/std"):

        # replace RGB with IR if RGB in img_name
        if 'rgb' in img_name:
            img_name = img_name.replace('rgb', 'ir')

        # if it startswith DJI, replace DJI_0408_T
        if img_name.startswith("DJI_"):
            img_name = img_name.replace("DJI_0407_W", "DJI_0408_T")

        # check if image is in thermal_dir
        if not os.path.exists(os.path.join(thermal_dir, img_name)):
            print(os.path.join(thermal_dir, img_name), "does not exist, skipping.")
            continue
        else:
            # Load and transform the thermal image
            img = Image.open(os.path.join(thermal_dir, img_name)).convert('RGB')
            tensor = transform(img)
            all_pixels.append(tensor)
    if not all_pixels:
        raise ValueError("No valid thermal images found in the dataset.")

    stacked = torch.stack(all_pixels)  # Shape: [N, 3, H, W]
    mean = stacked.mean(dim=[0, 2, 3])
    std = stacked.std(dim=[0, 2, 3])
    return mean.tolist(), std.tolist()

# === 3. Thermal CNN ===
class ThermalCNN(nn.Module):
    def __init__(self):
        super(ThermalCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

    def forward(self, x):
        return self.cnn(x)

# === 4. Dual Branch CNN ===
class DualBranchCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(DualBranchCNN, self).__init__()
        self.rgb_branch = models.resnet18(pretrained=True)
        self.rgb_branch.fc = nn.Identity()

        self.thermal_branch = ThermalCNN()

        self.fc1 = nn.Linear(512 + 128, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, rgb_input, thermal_input):
        rgb_feat = self.rgb_branch(rgb_input)
        thermal_feat = self.thermal_branch(thermal_input)
        x = torch.cat((rgb_feat, thermal_feat), dim=1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# === 5. Load and Split Data ===
csv_path = "dust_annotation.csv"
rgb_dir = "Training_Data/RGB_images"
thermal_dir = "Training_Data/Thermal_images"

df = pd.read_csv(csv_path)[['choice', 'image']]
#remove S3 and dust.datasets prefix
def remove_s3_and_prefix(row):
    row = row.split("//")[-1]  # Remove S3 prefix
    if row.startswith("dust.datasets/rgb_crops/"):
        row = row.replace("dust.datasets/rgb_crops/", "")  # Remove dust.datasets prefix
    return row
df['image'] = df['image'].apply(remove_s3_and_prefix)
# replace / with _ in image names
df['image'] = df['image'].str.replace('/', '_', regex=False)
df['choice'] = df['choice'].map({'Low Dust': 1, 'No Dust': 0})
df = df[df['choice'].isin([0, 1])]


train_df = df.sample(frac=0.8, random_state=42)
test_df = df.drop(train_df.index)

# === 6. Compute Thermal Mean/Std ===
thermal_mean, thermal_std = compute_thermal_mean_std(train_df, thermal_dir)
print(f"Thermal mean: {thermal_mean}")
print(f"Thermal std: {thermal_std}")

# === 7. Transforms ===
rgb_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

thermal_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=thermal_mean, std=thermal_std)
])

# === 8. Load Datasets and DataLoaders ===
train_dataset = DustDataset(train_df, rgb_dir, thermal_dir, rgb_transform, thermal_transform)
test_dataset = DustDataset(test_df, rgb_dir, thermal_dir, rgb_transform, thermal_transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# === 9. Training ===
model = DualBranchCNN(num_classes=2).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for rgb_inputs, thermal_inputs, labels in train_loader:
        rgb_inputs, thermal_inputs, labels = rgb_inputs.to(device), thermal_inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(rgb_inputs, thermal_inputs).float()
        labels = labels.long()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

# === 10. Evaluation ===
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for rgb_inputs, thermal_inputs, labels in test_loader:
        rgb_inputs, thermal_inputs, labels = rgb_inputs.to(device), thermal_inputs.to(device), labels.to(device)
        outputs = model(rgb_inputs, thermal_inputs)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"✅ Test Accuracy: {100 * correct / total:.2f}%")
