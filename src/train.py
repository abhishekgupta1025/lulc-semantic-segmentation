"""Training CLI entrypoint for Custom U-Net (7.71M) and ResNet-50 SMP U-Net (32.58M)."""

import argparse
import os
import time
from typing import Optional, Sequence

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import Sen2Dataset
from .losses import CompoundLULCLoss
from .model import build_model


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LULC semantic segmentation model with hybrid Focal+Dice+Lovasz+Boundary loss",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=os.environ.get("LULC_DATA_DIR", "./data/SEN-2_LULC"),
        help="Root directory containing train_images/train and train_masks/train",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["custom_unet", "resnet50_unet"],
        default="custom_unet",
        help="Segmentation architecture to train",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument("--num-classes", type=int, default=8, help="Number of LULC classes (0..7)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap on training samples")
    parser.add_argument("--no-augment", action="store_true", help="Disable spatial and color augmentations")
    parser.add_argument(
        "--output",
        type=str,
        default="unet_lulc_weights_full.pth",
        help="Output checkpoint path",
    )
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Arch: {args.arch}")

    train_img_dir = os.path.join(args.data_dir, "train_images", "train")
    train_mask_dir = os.path.join(args.data_dir, "train_masks", "train")

    train_dataset = Sen2Dataset(
        train_img_dir,
        train_mask_dir,
        max_images=args.max_images,
        augment=not args.no_augment,
    )
    if len(train_dataset) == 0:
        raise FileNotFoundError(
            f"No training images found under '{train_img_dir}'. Pass --data-dir pointing to the dataset."
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    print(f"Loaded {len(train_dataset)} training images.")

    model = build_model(arch=args.arch, num_classes=args.num_classes, in_channels=3).to(device)
    criterion = CompoundLULCLoss(num_classes=args.num_classes, ignore_index=0).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    start_total_time = time.time()
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, leave=True)

        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_description(f"Epoch [{epoch + 1}/{args.epochs}]")
            loop.set_postfix(loss=loss.item())

        epoch_loss = running_loss / max(len(train_loader), 1)
        print(f"--> Epoch {epoch + 1} Complete. Average Loss: {epoch_loss:.4f}")

    total_time = time.time() - start_total_time
    print(f"Training Complete in {total_time / 60:.2f} minutes.")

    torch.save(model.state_dict(), args.output)
    print(f"Model saved to '{args.output}'")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
