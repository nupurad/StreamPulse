import os
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from dataset import VideoFrameDataset
import numpy as np

CSV_PATH = r"D:\StreamPulse\src\data\video_frames_metadata.csv"
OUTPUT_DIR = r"D:\StreamPulse\src\data\embeddings"
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(os.path.join(OUTPUT_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "test"), exist_ok=True)

#transformations
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

#datasets and loaders
train_dataset = VideoFrameDataset(CSV_PATH, split="train", transform=transform)
test_dataset = VideoFrameDataset(CSV_PATH, split="test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

#MODEL: RESNET50
resnet = models.resnet50(pretrained=True)
resnet.fc = nn.Identity()  #remove final classification layer
resnet = resnet.to(DEVICE)
resnet.eval()

@torch.no_grad()
def extract_and_save(loader, split):
    for images, labels in loader:
        images = images.to(DEVICE)

        embeddings = resnet(images)  
        embeddings = embeddings.cpu().numpy()

        #save each embedding individually
        batch_size = embeddings.shape[0]
        for i in range(batch_size):
            row = loader.dataset.data.iloc[i + loader.dataset.idx]
            video_id = row["video_id"]
            frame_number = row["frame_number"]

            out_path = os.path.join(OUTPUT_DIR, split, f"{video_id}_frame{frame_number:04d}.npy")
            np.save(out_path, embeddings[i])

        loader.dataset.idx += batch_size

#initialize dataset index
train_dataset.idx = 0
test_dataset.idx = 0


print("🔹 Extracting embeddings for TRAIN...")
extract_and_save(train_loader, "train")

print("🔹 Extracting embeddings for TEST...")
extract_and_save(test_loader, "test")

print("✅ Done! Embeddings saved in", OUTPUT_DIR)
