"""Tests for FocalLoss, BoundaryLoss, LovaszSoftmaxLoss, and CompoundLULCLoss."""

import torch
import torch.nn.functional as F

from src.losses import BoundaryLoss, CompoundLULCLoss, FocalLoss


def test_focal_loss_modulation_and_gamma_zero_equivalence():
    torch.manual_seed(42)
    logits = torch.randn(2, 8, 16, 16, requires_grad=True)
    targets = torch.randint(0, 8, (2, 16, 16))

    focal_gamma0 = FocalLoss(gamma=0.0, ignore_index=0)
    ce_ref = F.cross_entropy(logits, targets, ignore_index=0)
    assert torch.allclose(focal_gamma0(logits, targets), ce_ref, atol=1e-5)

    focal_gamma2 = FocalLoss(gamma=2.0, ignore_index=0)
    loss_g2 = focal_gamma2(logits, targets)
    # With gamma=2, (1 - p_t)^2 down-weights loss relative to plain CE
    assert 0.0 < loss_g2.item() < ce_ref.item()

    loss_g2.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_all_ignored_returns_zero_with_grad():
    logits = torch.randn(1, 8, 8, 8, requires_grad=True)
    targets = torch.zeros(1, 8, 8, dtype=torch.long)  # all ignore_index=0

    focal = FocalLoss(gamma=2.0, ignore_index=0)
    loss = focal(logits, targets)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None


def test_boundary_loss_registers_laplacian_buffer():
    bnd = BoundaryLoss(num_classes=8, ignore_index=0)
    buffers = dict(bnd.named_buffers())
    assert "laplacian_kernel" in buffers
    assert buffers["laplacian_kernel"].shape == (1, 1, 3, 3)


def test_compound_loss_masks_ignore_index_in_dice_and_backprops():
    torch.manual_seed(7)
    logits = torch.randn(2, 8, 16, 16, requires_grad=True)
    targets = torch.randint(2, 8, (2, 16, 16))
    targets[:, :4, :4] = 0  # ignored region

    criterion = CompoundLULCLoss(num_classes=8, ignore_index=0)
    loss_a = criterion(logits, targets)
    assert torch.isfinite(loss_a)

    # Perturbing logits strictly inside ignored (targets == 0) pixels must NOT alter Focal+Dice loss
    logits_only_focal_dice = CompoundLULCLoss(w_focal=0.5, w_dice=0.5, w_lovasz=0.0, w_boundary=0.0, ignore_index=0)
    logits_perturbed = logits.detach().clone()
    logits_perturbed[:, 2:, :4, :4] += 5.0
    assert torch.allclose(
        logits_only_focal_dice(logits, targets),
        logits_only_focal_dice(logits_perturbed, targets),
        atol=1e-5,
    )

    loss_a.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
