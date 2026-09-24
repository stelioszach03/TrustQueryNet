"""Backbone creation through timm."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import math


def create_backbone(name: str, pretrained: bool, num_classes: int, img_size: int, mc_dropout_head_rate: float = 0.0) -> nn.Module:
    if isinstance(mc_dropout_head_rate, bool) or not isinstance(mc_dropout_head_rate, (int, float)) or not math.isfinite(mc_dropout_head_rate) or not 0 <= mc_dropout_head_rate < 1:
        raise ValueError("mc_dropout_head_rate must be finite in [0, 1)")
    try:
        model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes, img_size=img_size)
    except TypeError:
        model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    if mc_dropout_head_rate:
        # A registered module, rather than timm's optional functional dropout,
        # can be enabled during MC inference while batch normalization stays frozen.
        classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
        paths = [path for path, module in model.named_modules() if path and module is classifier]
        if not isinstance(classifier, nn.Module) or len(paths) != 1:
            raise ValueError("Backbone must expose one registered classifier for explicit MC head dropout")
        path = paths[0]
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child, nn.Sequential(nn.Dropout(float(mc_dropout_head_rate)), classifier))
    return model


def _flatten_embeddings(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim <= 2:
        return tensor
    reduce_dims = tuple(range(2, tensor.ndim))
    return tensor.mean(dim=reduce_dims)


def forward_with_embeddings(model: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(model, "forward_features") and hasattr(model, "forward_head"):
        features = model.forward_features(images)
        try:
            embeddings = model.forward_head(features, pre_logits=True)
        except TypeError:
            embeddings = features
        logits = model.forward_head(features)
        return _flatten_embeddings(logits), _flatten_embeddings(embeddings)

    logits = model(images)
    return logits, logits
