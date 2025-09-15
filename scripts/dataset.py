#performing preprocessing tasks and obtain image tensors and labels for each frame

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class VideoFrameDataset(Dataset):
    def __init__(self, csv_file, split="train", transform=None):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data["split"] == split].reset_index(drop=True)
        self.transform = transform

        self.data["label"] = 0  

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = row["frame_path"]

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        label = row["label"]  
        return image, label

#transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])


csv_path = r"D:\StreamPulse\src\data\video_frames_metadata.csv"
output_dir = r"D:\StreamPulse\src\data\preprocessed_tensors"
os.makedirs(output_dir, exist_ok=True)


train_dataset = VideoFrameDataset(csv_path, split="train", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

all_train_images, all_train_labels = [], []

for images, labels in train_loader:
    all_train_images.append(images)
    all_train_labels.append(labels)

all_train_images = torch.cat(all_train_images)
all_train_labels = torch.cat(all_train_labels)

torch.save(all_train_images, os.path.join(output_dir, "train_images.pt"))
torch.save(all_train_labels, os.path.join(output_dir, "train_labels.pt"))

print(f"✅ Saved train tensors: {all_train_images.shape}, {all_train_labels.shape}")



test_dataset = VideoFrameDataset(csv_path, split="test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

all_test_images, all_test_labels = [], []

for images, labels in test_loader:
    all_test_images.append(images)
    all_test_labels.append(labels)

all_test_images = torch.cat(all_test_images)
all_test_labels = torch.cat(all_test_labels)

torch.save(all_test_images, os.path.join(output_dir, "test_images.pt"))
torch.save(all_test_labels, os.path.join(output_dir, "test_labels.pt"))

print(f"✅ Saved test tensors: {all_test_images.shape}, {all_test_labels.shape}")
