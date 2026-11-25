"""
Loss formulations for multi-class LULC semantic segmentation:
- FocalLoss (hard pixel modulation with (1 - p_t)^gamma)
- LovaszSoftmaxLoss (direct Jaccard/mIoU surrogate optimization)
- BoundaryLoss (Laplacian contour edge alignment with registered buffer)
- CompoundLULCLoss (hybrid Focal + Dice + Lovasz + Boundary loss)
"""

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss down-weighting well-classified pixels via (1 - p_t)^gamma."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, torch.Tensor]] = None,
        ignore_index: Optional[int] = 0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_kwargs = {"reduction": "none"}
        if self.ignore_index is not None:
            ce_kwargs["ignore_index"] = self.ignore_index

        ce_loss = F.cross_entropy(logits, targets, **ce_kwargs)

        if self.ignore_index is not None:
            valid = targets != self.ignore_index
            if not valid.any():
                return logits.sum() * 0.0
            ce_valid = ce_loss[valid]
            targets_valid = targets[valid]
        else:
            ce_valid = ce_loss.reshape(-1)
            targets_valid = targets.reshape(-1)

        pt = torch.exp(-ce_valid)
        focal = ((1.0 - pt) ** self.gamma) * ce_valid

        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(device=logits.device, dtype=focal.dtype)[targets_valid]
                focal = alpha_t * focal
            else:
                focal = float(self.alpha) * focal

        return focal.mean()


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Computes gradient of the Lovasz extension w.r.t. sorted errors (Berman et al., CVPR 2018)."""
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def lovasz_softmax_flat(
    probas: torch.Tensor,
    labels: torch.Tensor,
    classes: str = "present",
) -> torch.Tensor:
    """Multi-class Lovasz-Softmax loss on flattened probabilities."""
    if probas.numel() == 0:
        return probas.sum() * 0.0

    num_classes = probas.size(1)
    losses = []
    class_to_sum = list(range(num_classes)) if classes in ("all", "present") else classes
    for c in class_to_sum:
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        class_pred = probas[:, 0] if num_classes == 1 else probas[:, c]
        errors = (fg - class_pred).abs()
        errors_sorted, perm = torch.sort(errors, 0, descending=True)
        fg_sorted = fg[perm.detach()]
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg_sorted)))
    return torch.stack(losses).mean() if losses else (probas.sum() * 0.0)


class LovaszSoftmaxLoss(nn.Module):
    """Differentiable Lovasz-Softmax IoU surrogate loss."""

    def __init__(self, ignore_index: Optional[int] = None) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probas = F.softmax(logits, dim=1)
        num_classes = probas.size(1)
        probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, num_classes)
        targets_flat = targets.view(-1)

        if self.ignore_index is not None:
            valid = targets_flat != self.ignore_index
            probas = probas[valid]
            targets_flat = targets_flat[valid]

        return lovasz_softmax_flat(probas, targets_flat)


class BoundaryLoss(nn.Module):
    """Differentiable Laplacian boundary alignment loss with pre-registered filter buffer."""

    def __init__(self, num_classes: int = 8, ignore_index: int = 0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        laplacian = torch.tensor(
            [[[[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]]],
            dtype=torch.float32,
        )
        self.register_buffer("laplacian_kernel", laplacian)

    def compute_distance_map(self, mask_np: np.ndarray) -> np.ndarray:
        """Computes signed Euclidean distance transform map (CPU reference utility)."""
        from scipy.ndimage import distance_transform_edt

        dist_map = np.zeros_like(mask_np, dtype=np.float32)
        posmask = mask_np.astype(bool)
        if posmask.any():
            negmask = ~posmask
            dist_map = (
                distance_transform_edt(negmask) * negmask
                - (distance_transform_edt(posmask) - 1.0) * posmask
            )
        return dist_map

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        batch_size, num_classes, height, width = probs.shape
        start_cls = 2 if num_classes > 2 else 0
        active_classes = num_classes - start_cls
        if active_classes <= 0:
            return logits.sum() * 0.0

        valid = (targets != self.ignore_index).unsqueeze(1).float()
        safe_targets = torch.where(targets != self.ignore_index, targets, torch.zeros_like(targets))
        targets_1hot = (
            F.one_hot(safe_targets, num_classes=num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        p_act = (probs[:, start_cls:] * valid).reshape(batch_size * active_classes, 1, height, width)
        gt_act = (targets_1hot[:, start_cls:] * valid).reshape(batch_size * active_classes, 1, height, width)

        kernel = self.laplacian_kernel.to(dtype=p_act.dtype)
        edge_p = F.relu(F.conv2d(p_act, kernel, padding=1))
        edge_gt = F.relu(F.conv2d(gt_act, kernel, padding=1))
        return F.l1_loss(edge_p, edge_gt)


class CompoundLULCLoss(nn.Module):
    """
    Unified multi-objective loss:
    w_focal * FocalLoss + w_dice * MaskedDiceLoss + w_lovasz * LovaszSoftmax + w_boundary * BoundaryLoss.
    """

    def __init__(
        self,
        w_focal: float = 0.4,
        w_dice: float = 0.3,
        w_lovasz: float = 0.2,
        w_boundary: float = 0.1,
        num_classes: int = 8,
        ignore_index: int = 0,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.w_focal = w_focal
        self.w_dice = w_dice
        self.w_lovasz = w_lovasz
        self.w_boundary = w_boundary
        self.ignore_index = ignore_index

        self.focal = FocalLoss(gamma=focal_gamma, ignore_index=ignore_index)
        self.lovasz = LovaszSoftmaxLoss(ignore_index=ignore_index)
        self.boundary = BoundaryLoss(num_classes=num_classes, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal_loss = self.focal(logits, targets)

        # Ignore-index masked Dice loss over actionable classes (2..C-1 when C > 2)
        probs = F.softmax(logits, dim=1)
        valid_mask = targets != self.ignore_index
        safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))
        targets_1hot = (
            F.one_hot(safe_targets, num_classes=logits.shape[1])
            .permute(0, 3, 1, 2)
            .float()
        )

        valid_4d = valid_mask.unsqueeze(1).float()
        start_cls = 2 if logits.shape[1] > 2 else 0
        probs_masked = probs[:, start_cls:] * valid_4d
        targets_masked = targets_1hot[:, start_cls:] * valid_4d

        intersection = (probs_masked * targets_masked).sum(dim=(2, 3))
        union = probs_masked.sum(dim=(2, 3)) + targets_masked.sum(dim=(2, 3))
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (union + 1e-6)).mean()

        lov_loss = self.lovasz(logits, targets)
        bnd_loss = self.boundary(logits, targets)

        return (
            self.w_focal * focal_loss
            + self.w_dice * dice_loss
            + self.w_lovasz * lov_loss
            + self.w_boundary * bnd_loss
        )
