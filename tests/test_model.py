"""Tests for UNet / ResNet-50 SMP UNet architectures and safe checkpoint loading."""

from pathlib import Path
import tempfile

import torch

from src.model import UNet, build_model, load_checkpoint


def test_custom_unet_param_count_and_divisible_shape():
    model = UNet(in_channels=3, out_channels=8)
    trainable_params = sum(p.numel() for p in model.parameters())
    total_state_tensors = sum(v.numel() for v in model.state_dict().values())
    assert trainable_params == 7_700_616
    assert total_state_tensors == 7_706_262

    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 8, 128, 128)


def test_custom_unet_handles_non_divisible_by_8_inputs():
    model = UNet(in_channels=3, out_channels=8)
    # 131 and 149 are not divisible by 8 -> tests F.interpolate skip guard
    x = torch.randn(1, 3, 131, 149)
    out = model(x)
    assert out.shape == (1, 8, 131, 149)


def test_build_model_resnet50_unet_forward():
    model = build_model(arch="resnet50_unet", num_classes=8, in_channels=3, encoder_weights=None)
    x = torch.randn(1, 3, 64, 64)
    out = model(x)
    assert out.shape == (1, 8, 64, 64)


def test_load_checkpoint_strips_dataparallel_prefix():
    model = UNet(in_channels=3, out_channels=8)
    wrapped_state = {f"module.{k}": v for k, v in model.state_dict().items()}

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "wrapped.pth"
        torch.save(wrapped_state, ckpt_path)

        target = UNet(in_channels=3, out_channels=8)
        load_checkpoint(target, ckpt_path, torch.device("cpu"))

        for (k1, v1), (_, v2) in zip(model.state_dict().items(), target.state_dict().items()):
            assert torch.equal(v1, v2), f"Mismatch on parameter {k1}"
