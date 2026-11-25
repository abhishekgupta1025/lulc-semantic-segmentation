"""Tests for 7-tier post-processing rules, tile validation, dataset augmentations, and CLI safety."""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest
import torch

from src.dataset import Sen2Dataset
from src.inference import apply_seven_tier_postprocessing, fetch_image_from_url
from src.train import parse_args as parse_train_args


def _logits_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Converts normalized (1, C, H, W) probabilities cleanly into log-space logits."""
    return torch.log(torch.clamp(probs, min=1e-7))


def test_seven_tier_logit_banning_and_overrides():
    probs = torch.full((1, 8, 16, 16), 1e-4)
    # Default pixels: Background (1) highest before banning -> should be banned to Building (2) / Agriculture (7)
    probs[:, 1, :, :] = 0.90
    probs[:, 7, :, :] = 0.09

    # Patch A (Shadow Reclaimer Rule 4 Forest): Water=0.60, Forest=0.25 -> should become Forest (6)
    probs[:, :, 0:4, 0:4] = 1e-4
    probs[:, 4, 0:4, 0:4] = 0.60
    probs[:, 6, 0:4, 0:4] = 0.25

    # Patch B (Hidden Canopy Rooftop Rule 5): Forest=0.50, Building=0.35 (p2 >= 0.5*p1 & p2 > 0.25 & margin < 0.30) -> Building (2)
    probs[:, :, 4:8, 0:4] = 1e-4
    probs[:, 6, 4:8, 0:4] = 0.50
    probs[:, 2, 4:8, 0:4] = 0.35

    # Patch C (Uncertain Road Recovery Rule 6): p1=0.40 (Barren) < 0.50, Road=0.20, Building=0.05 -> Road (3)
    probs[:, :, 8:12, 0:4] = 1e-4
    probs[:, 5, 8:12, 0:4] = 0.40
    probs[:, 7, 8:12, 0:4] = 0.35
    probs[:, 3, 8:12, 0:4] = 0.20
    probs[:, 2, 8:12, 0:4] = 0.05

    probs = probs / probs.sum(dim=1, keepdim=True)
    logits = _logits_from_probs(probs)

    pred, _ = apply_seven_tier_postprocessing(
        logits,
        enable_logit_banning=True,
        enable_heuristics=True,
        enable_opencv_closing=False,
    )

    assert not np.isin(pred, [0, 1]).any(), "Classes 0 and 1 must be suppressed by Tier 0 banning"
    assert (pred[0:4, 0:4] == 6).all(), "Shadow over forest should be reclaimed as Forest (6)"
    assert (pred[4:8, 0:4] == 2).all(), "Canopy rooftop should be recovered as Building (2)"
    assert (pred[8:12, 0:4] == 3).all(), "Uncertain road pixel should be recovered as Road (3)"


def test_rule7_opencv_morphological_road_closing():
    probs = torch.full((1, 8, 20, 20), 1e-4)
    probs[:, 7, :, :] = 0.95  # Agriculture everywhere
    # Create two collinear road patches separated by a 3-pixel gap (< 7x7 kernel)
    probs[:, 7, 10:12, 2:7] = 1e-4
    probs[:, 3, 10:12, 2:7] = 0.95
    probs[:, 7, 10:12, 10:15] = 1e-4
    probs[:, 3, 10:12, 10:15] = 0.95

    probs = probs / probs.sum(dim=1, keepdim=True)
    pred, _ = apply_seven_tier_postprocessing(
        _logits_from_probs(probs),
        enable_logit_banning=True,
        enable_heuristics=True,
        enable_opencv_closing=True,
    )
    # Gap at col 7..9 row 10..11 must be bridged into continuous Road (3)
    assert (pred[10:12, 7:10] == 3).all()


def test_fetch_image_rejects_non_image_content_type():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "text/html; charset=utf-8"}
    mock_resp.content = b"<html>error</html>"

    with patch("src.inference.requests.Session") as session_cls:
        session_cls.return_value.__enter__.return_value.get.return_value = mock_resp
        with pytest.raises(ValueError, match="Content-Type"):
            fetch_image_from_url("https://example.com/tile", timeout=10)


def test_sen2_dataset_augmentations_preserve_valid_mask_classes():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_dir = Path(tmpdir) / "images"
        mask_dir = Path(tmpdir) / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()

        Image.fromarray(np.full((32, 32, 3), 128, dtype=np.uint8)).save(img_dir / "sample.png")
        Image.fromarray(np.full((32, 32), 3, dtype=np.uint8)).save(mask_dir / "sample.png")

        ds = Sen2Dataset(str(img_dir), str(mask_dir), augment=True)
        assert len(ds) == 1
        img, mask = ds[0]
        assert img.shape == (3, 32, 32)
        assert mask.shape == (32, 32)
        assert mask.dtype == torch.long
        assert set(mask.unique().tolist()).issubset({0, 3})


def test_train_module_import_safe_and_parses_cli():
    args = parse_train_args(["--data-dir", "/tmp/data", "--arch", "resnet50_unet", "--epochs", "2"])
    assert args.data_dir == "/tmp/data"
    assert args.arch == "resnet50_unet"
    assert args.epochs == 2
