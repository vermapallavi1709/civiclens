"""Model builder: the one place where the backbone is chosen (CLAUDE.md §8).

To swap the backbone later (e.g. DINOv2-Small for a commercial licence), change ``model.name``
in the config and, if needed, ``trainable_tail`` below. Nothing else depends on the backbone.
"""

from __future__ import annotations

from typing import Any

import timm
import torch
from torch import nn


def build_model(cfg: dict[str, Any], num_labels: int, pretrained: bool = True) -> nn.Module:
    """timm model with a fresh classifier of ``num_labels`` outputs (logits; sigmoid is applied later)."""
    return timm.create_model(cfg["model"]["name"], pretrained=pretrained, num_classes=num_labels)


def normalisation(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean and std the pretrained weights expect."""
    dc = timm.data.resolve_model_data_config(model)
    return tuple(dc["mean"]), tuple(dc["std"])


def head_modules(model: nn.Module) -> list[nn.Module]:
    """The new classifier (trained in phase 1)."""
    return [model.get_classifier()]


def trainable_tail(model: nn.Module, unfreeze_blocks: int) -> list[nn.Module]:
    """The last ``unfreeze_blocks`` stages plus the head (trained in phase 2).

    For MobileNetV4 in timm: ``blocks`` holds the 5 stages, then ``conv_head`` / ``norm_head``
    and the classifier.
    """
    mods: list[nn.Module] = list(model.blocks[-unfreeze_blocks:]) if unfreeze_blocks > 0 else []
    for name in ["conv_head", "norm_head"]:
        if hasattr(model, name):
            mods.append(getattr(model, name))
    return mods + head_modules(model)


def set_trainable(model: nn.Module, modules: list[nn.Module]) -> int:
    """Freeze everything, then unfreeze ``modules``. Returns the number of trainable parameters."""
    for p in model.parameters():
        p.requires_grad = False
    for m in modules:
        for p in m.parameters():
            p.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_bn_of_frozen(model: nn.Module) -> None:
    """Keep BatchNorm layers whose weights are frozen in eval mode (their running stats stay fixed).

    Call after ``model.train()``.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def best_device() -> torch.device:
    """CUDA (Colab GPU), then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
