"""Dataset loading and spatial/photometric augmentations for LULC segmentation."""

import glob
import os
import random
from typing import Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

try:
    import rasterio
except ImportError:
    rasterio = None

try:
    from torchvision.transforms import ColorJitter
except ImportError:
    ColorJitter = None


def _read_image_and_mask(img_path: str, mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Reads an RGB image (C, H, W) float32 in [0, 1] and an int64 mask (H, W)."""
    if rasterio is not None:
        with rasterio.open(img_path) as src_img:
            image = src_img.read().astype(np.float32) / 255.0
        with rasterio.open(mask_path) as src_mask:
            mask = src_mask.read(1).astype(np.int64)
        return image, mask

    with Image.open(img_path) as pil_img:
        rgb = pil_img.convert("RGB")
        image = np.transpose(np.asarray(rgb, dtype=np.float32), (2, 0, 1)) / 255.0
    with Image.open(mask_path) as pil_mask:
        mask = np.asarray(pil_mask, dtype=np.int64)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
    return image, mask


class Sen2Dataset(Dataset):
    """Sentinel-2 / LoveDA segmentation dataset with flips, multi-scale crops, and color jitter."""

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        max_images: Optional[int] = None,
        augment: bool = False,
        scale_range: Tuple[float, float] = (0.75, 1.25),
    ) -> None:
        valid_exts = (".tif", ".png", ".jpg", ".jpeg")
        self.image_paths = sorted(
            p for p in glob.glob(os.path.join(image_dir, "*.*")) if p.lower().endswith(valid_exts)
        )
        self.mask_paths = sorted(
            p for p in glob.glob(os.path.join(mask_dir, "*.*")) if p.lower().endswith(valid_exts)
        )

        if max_images is not None:
            self.image_paths = self.image_paths[:max_images]
            self.mask_paths = self.mask_paths[:max_images]

        assert len(self.image_paths) == len(self.mask_paths), (
            f"Dataset mismatch: {len(self.image_paths)} images vs {len(self.mask_paths)} masks."
        )

        self.augment = augment
        self.scale_range = scale_range
        self.color_jitter = (
            ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
            if ColorJitter is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def _apply_augmentations(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, height, width = image.shape

        # Random horizontal and vertical flips
        if random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[1])
        if random.random() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[0])

        # Random multi-scale crop/zoom back to original (height, width)
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        if scale != 1.0:
            new_h = max(int(round(height * scale)), 1)
            new_w = max(int(round(width * scale)), 1)
            img_scaled = F.interpolate(
                image.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False
            ).squeeze(0)
            mask_scaled = (
                F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(), size=(new_h, new_w), mode="nearest")
                .squeeze(0)
                .squeeze(0)
                .long()
            )

            if new_h >= height and new_w >= width:
                top = random.randint(0, new_h - height)
                left = random.randint(0, new_w - width)
                image = img_scaled[:, top : top + height, left : left + width]
                mask = mask_scaled[top : top + height, left : left + width]
            else:
                pad_h = max(height - new_h, 0)
                pad_w = max(width - new_w, 0)
                img_padded = F.pad(img_scaled, (0, pad_w, 0, pad_h), value=0.0)
                mask_padded = F.pad(mask_scaled, (0, pad_w, 0, pad_h), value=0)
                image = img_padded[:, :height, :width]
                mask = mask_padded[:height, :width]

        # Photometric color jitter on image channels only
        if self.color_jitter is not None and image.shape[0] == 3:
            image = torch.clamp(self.color_jitter(image), 0.0, 1.0)

        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_np, mask_np = _read_image_and_mask(self.image_paths[idx], self.mask_paths[idx])
        image = torch.from_numpy(img_np).float()
        mask = torch.from_numpy(mask_np).long()

        if self.augment:
            image, mask = self._apply_augmentations(image, mask)

        return image, mask
