import os
import glob
import time
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 1. HYPERPARAMETERS & SETUP
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_CLASSES = 8          # Class indices 0 through 7
MAX_IMAGES_TO_USE = None # Set to None to train on all 149,600 images

BASE_DIR = '/content/dataset_folder/SEN-2 LULC'
TRAIN_IMG_DIR = os.path.join(BASE_DIR, 'train_images', 'train')
TRAIN_MASK_DIR = os.path.join(BASE_DIR, 'train_masks', 'train')

# ==========================================
# 2. CUSTOM DATASET LOADER
# ==========================================
class Sen2Dataset(Dataset):
    def __init__(self, image_dir, mask_dir, max_images=None):
        valid_exts = ('.tif', '.png', '.jpg', '.jpeg')
        self.image_paths = sorted([p for p in glob.glob(os.path.join(image_dir, '*.*')) if p.lower().endswith(valid_exts)])
        self.mask_paths = sorted([p for p in glob.glob(os.path.join(mask_dir, '*.*')) if p.lower().endswith(valid_exts)])

        if max_images:
            self.image_paths = self.image_paths[:max_images]
            self.mask_paths = self.mask_paths[:max_images]

        assert len(self.image_paths) == len(self.mask_paths), \
            f"Dataset Mismatch: {len(self.image_paths)} images vs {len(self.mask_paths)} masks!"

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Read RGB image and normalize uint8 [0, 255]
        with rasterio.open(img_path) as src_img:
            image = src_img.read().astype(np.float32) / 255.0

        # Read single-band integer mask
        with rasterio.open(mask_path) as src_mask:
            mask = src_mask.read(1).astype(np.int64)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.long)

print("\nInitializing DataLoaders...")
train_dataset = Sen2Dataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, max_images=MAX_IMAGES_TO_USE)
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)
print(f"Loaded {len(train_dataset)} training images.")

# ==========================================
# 3. U-NET ARCHITECTURE
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=NUM_CLASSES):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        features = [64, 128, 256]
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx // 2]
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](concat_skip)

        return self.final_conv(x)

# Model initialization (in_channels=3 for RGB)
model = UNet(in_channels=3, out_channels=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. TRAINING LOOP
# ==========================================
print("\n--- Starting Full U-Net Training ---")
start_total_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    loop = tqdm(train_loader, leave=True)

    for images, masks in loop:
        images = images.to(device)
        masks = masks.to(device)

        # Forward pass
        predictions = model(images)
        loss = criterion(predictions, masks)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        loop.set_description(f"Epoch [{epoch + 1}/{EPOCHS}]")
        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(train_loader)
    print(f"--> Epoch {epoch + 1} Complete. Average Loss: {epoch_loss:.4f}\n")

total_time = time.time() - start_total_time
print(f"Training Complete! Total Time: {total_time / 60:.2f} minutes.")

# Save trained weights
torch.save(model.state_dict(), 'unet_lulc_weights_full.pth')
print("Model saved to 'unet_lulc_weights_full.pth'")