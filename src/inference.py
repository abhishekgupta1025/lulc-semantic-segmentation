"""
Inference and 7-Tier Heuristic + Morphological Road Closing Post-Processing Engine.
"""

import argparse
from io import BytesIO
import os
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import requests
import torch
import torch.nn.functional as F

from .model import build_model, load_checkpoint

COLOR_MAP = np.array(
    [
        [0, 0, 0],        # 0: Ignore / No-Data (Black)
        [255, 255, 255],  # 1: Background (White)
        [239, 68, 68],    # 2: Building (Red)
        [234, 179, 8],    # 3: Road (Yellow)
        [59, 130, 246],   # 4: Water Bodies (Blue)
        [156, 163, 175],  # 5: Barren Land (Gray)
        [21, 128, 61],    # 6: Forest (Dark Green)
        [134, 239, 172],  # 7: Agriculture / Pasture (Light Green)
    ],
    dtype=np.uint8,
)

CLASS_NAMES: Dict[int, str] = {
    2: "Building",
    3: "Road",
    4: "Water Bodies",
    5: "Barren Land",
    6: "Forest",
    7: "Agriculture / Pasture",
}


def apply_seven_tier_postprocessing(
    logits: torch.Tensor,
    enable_logit_banning: bool = True,
    enable_heuristics: bool = True,
    enable_opencv_closing: bool = True,
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Applies the 7-tier domain post-processing cascade to raw (1, C, H, W) logits:
      Tier 0: Logit banning (-1e9) on No-Data (0) and Background (1)
      Rules 1-6: Scene-aware spectral/confidence overrides (Agri, Barren, Shadow, Canopy, Road)
      Rule 7: OpenCV 7x7 morphological closing on Road masks (class 3)

    Returns:
        Tuple of (prediction_np (H, W) uint8/int64 array, probabilities (C, H, W) tensor).
    """
    working_logits = logits.clone()
    if enable_logit_banning:
        working_logits[:, 0, :, :] = -1e9
        working_logits[:, 1, :, :] = -1e9

    probs = F.softmax(working_logits, dim=1).squeeze(0)
    top3_probs, top3_indices = torch.topk(probs, k=3, dim=0)
    p1, p2, p3 = top3_probs[0], top3_probs[1], top3_probs[2]
    c1, c2, c3 = top3_indices[0], top3_indices[1], top3_indices[2]

    final_prediction = c1.clone()

    if enable_heuristics:
        mean_probs = probs.mean(dim=(1, 2))
        is_urban_context = (mean_probs[2] + mean_probs[3]).item() > 0.12
        margin = p1 - p2

        # Rule 1: Agriculture vs Metal/Tin Roof Override
        r1_bldg = (c1 == 7) & (c2 == 2) & (p2 >= 0.40 * p1) & (p2 > 0.20) & (margin < 0.35)
        r1_gen = (c1 == 7) & (c2 != 2) & (p2 >= 0.80 * p1) & (margin < 0.20)
        final_prediction = torch.where(r1_bldg | r1_gen, c2, final_prediction)

        # Rule 2: Adaptive Barren vs Building Override
        bldg_ratio = (3 / 7) if is_urban_context else 0.75
        bldg_floor = 0.22 if is_urban_context else 0.45
        r2_bldg = (c1 == 5) & (c2 == 2) & (p2 >= bldg_ratio * p1) & (p2 > bldg_floor) & (margin < 0.30)
        r2_gen = (c1 == 5) & (c2 != 2) & (p2 >= 0.60 * p1) & (margin < 0.25)
        r2_barren_override = r2_bldg | r2_gen

        # Rule 3: Deep Inception Override (Barren -> Agriculture -> 3rd Choice)
        rule3_deep_override = r2_barren_override & (c2 == 7) & (p3 > 0.5 * p2) & (margin < 0.25)

        # Rule 4: Calibrated Shadow & Glare Reclaimer
        r4_bldg = (c1 == 4) & (c2 == 2) & (p2 >= 0.20) & is_urban_context
        r4_forest = (c1 == 4) & (c2 == 6) & (p2 >= 0.10) & (p1 < 0.85)

        # Rule 5: Hidden Canopy Rooftop Fix
        rule5_forest_building = (c1 == 6) & (c2 == 2) & (p2 >= 0.50 * p1) & (p2 > 0.25) & (margin < 0.30)

        # Rule 6: Uncertain Road Recovery
        road_probs = probs[3]
        building_probs = probs[2]
        rule6_road = (p1 < 0.50) & (road_probs > 0.08) & (building_probs < road_probs)

        final_prediction = torch.where(r2_barren_override, c2, final_prediction)
        final_prediction = torch.where(rule3_deep_override, c3, final_prediction)
        final_prediction = torch.where(r4_bldg, torch.full_like(final_prediction, 2), final_prediction)
        final_prediction = torch.where(r4_forest, torch.full_like(final_prediction, 6), final_prediction)
        final_prediction = torch.where(rule5_forest_building, c2, final_prediction)
        final_prediction = torch.where(rule6_road, torch.full_like(final_prediction, 3), final_prediction)

    prediction_np = final_prediction.cpu().numpy()

    if enable_opencv_closing and enable_heuristics:
        road_mask = (prediction_np == 3).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        connected_roads = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, kernel)
        prediction_np[connected_roads == 1] = 3

    return prediction_np, probs


def get_google_maps_url(lat: float, lon: float, zoom: int = 18, api_key: str = "") -> str:
    base_url = "https://maps.googleapis.com/maps/api/staticmap"
    return f"{base_url}?center={lat},{lon}&zoom={zoom}&size=640x640&maptype=satellite&key={api_key}"


def fetch_image_from_url(image_url: str, timeout: int = 10) -> Image.Image:
    """Downloads a satellite tile and verifies HTTP status + image Content-Type."""
    with requests.Session() as session:
        response = session.get(image_url, timeout=timeout)
    if response.status_code != 200:
        raise RuntimeError(f"Tile API Error ({response.status_code}): {response.text[:200]}")

    content_type = response.headers.get("content-type", "").lower()
    if not content_type.startswith("image/"):
        raise ValueError(f"Expected image/* Content-Type, received '{content_type or 'unknown'}'")

    return Image.open(BytesIO(response.content)).convert("RGB")


def predict_image(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    size: Tuple[int, int] = (1024, 1024),
    enable_logit_banning: bool = True,
    enable_heuristics: bool = True,
    enable_opencv_closing: bool = True,
) -> Tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """Runs forward inference + 7-tier post-processing on a PIL RGB image."""
    resized = image.convert("RGB").resize(size)
    img_np = np.array(resized)
    tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
    tensor_img = tensor_img.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor_img)
        prediction_np, probs = apply_seven_tier_postprocessing(
            logits,
            enable_logit_banning=enable_logit_banning,
            enable_heuristics=enable_heuristics,
            enable_opencv_closing=enable_opencv_closing,
        )

    return prediction_np, probs, img_np


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 7-Tier LULC semantic segmentation inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=os.environ.get("LULC_WEIGHTS_PATH", "best_loveda_resnet50.pth"),
        help="Path to PyTorch model checkpoint",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=["custom_unet", "resnet50_unet"],
        default="resnet50_unet",
        help="Model architecture corresponding to weights",
    )
    parser.add_argument("--image", type=str, default=None, help="Local image file path for offline inference")
    parser.add_argument("--lat", type=float, default=22.328144, help="Latitude for satellite tile fetch")
    parser.add_argument("--lon", type=float, default=87.332827, help="Longitude for satellite tile fetch")
    parser.add_argument("--zoom", type=int, default=17, help="Zoom level for satellite tile fetch")
    parser.add_argument("--output", type=str, default="prediction_mask.png", help="Path to save RGB mask")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(arch=args.arch, num_classes=8, in_channels=3).to(device)
    load_checkpoint(model, args.weights, device)
    model.eval()
    print(f"Loaded '{args.arch}' checkpoint from '{args.weights}' on {device}.")

    if args.image:
        pil_img = Image.open(args.image).convert("RGB")
    else:
        api_key = os.environ.get("GOOGLE_MAPS_API_KEY", "")
        if not api_key:
            raise ValueError("Set GOOGLE_MAPS_API_KEY env var or pass --image for local inference.")
        tile_url = get_google_maps_url(args.lat, args.lon, zoom=args.zoom, api_key=api_key)
        pil_img = fetch_image_from_url(tile_url, timeout=10)

    prediction_np, _, _ = predict_image(model, pil_img, device)
    unique_classes, pixel_counts = np.unique(prediction_np, return_counts=True)
    total_pixels = prediction_np.size

    print("\n--- Land Cover Distribution ---")
    for cls_id, count in zip(unique_classes, pixel_counts):
        if int(cls_id) in CLASS_NAMES:
            pct = (count / total_pixels) * 100.0
            print(f"{CLASS_NAMES[int(cls_id)]:<22}: {pct:>6.2f}%")

    color_mask = COLOR_MAP[np.clip(prediction_np, 0, 7)]
    Image.fromarray(color_mask).save(args.output)
    print(f"\nSaved segmentation mask to '{args.output}'.")


if __name__ == "__main__":
    main()
