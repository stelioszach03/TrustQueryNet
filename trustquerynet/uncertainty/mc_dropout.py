"""MC Dropout helpers."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn

from trustquerynet.models.backbones import forward_with_embeddings


def _enable_dropout(module: nn.Module) -> None:
    if isinstance(
        module,
        (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout),
    ):
        module.train()


@torch.no_grad()
def predict_mc_dropout(model, loader, device: torch.device, num_samples: int) -> Dict[str, Any]:
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer")
    original_modes = [(module, module.training) for module in model.modules()]
    sample_prob_list = []
    labels = None
    indices = None
    mean_embeddings = None
    try:
        model.eval()
        model.apply(_enable_dropout)
        for _ in range(num_samples):
            probs_pass, embeddings_pass, labels_pass, indices_pass = [], [], [], []
            for batch in loader:
                images = batch["image"].to(device)
                logits, embeddings = forward_with_embeddings(model, images)
                probs_pass.append(torch.softmax(logits, dim=1).cpu())
                embeddings_pass.append(embeddings.cpu())
                labels_pass.append(batch["y_clean"].cpu())
                indices_pass.append(batch["index"].cpu())
            if not probs_pass:
                raise ValueError("MC dropout requires a nonempty, reiterable loader")
            current_indices = torch.cat(indices_pass).numpy()
            current_labels = torch.cat(labels_pass).numpy()
            current_probs = torch.cat(probs_pass).numpy()
            if len(np.unique(current_indices)) != len(current_indices):
                raise ValueError("MC dropout requires unique sample indices")
            if indices is None:
                indices = current_indices
                labels = current_labels
                mean_embeddings = torch.cat(embeddings_pass).numpy()
            else:
                positions = {index: pos for pos, index in enumerate(current_indices.tolist())}
                if set(positions) != set(indices.tolist()):
                    raise ValueError("MC dropout sample indices changed between passes")
                order = [positions[index] for index in indices.tolist()]
                current_probs = current_probs[order]
                if not np.array_equal(current_labels[order], labels):
                    raise ValueError("MC dropout labels changed between passes")
            sample_prob_list.append(current_probs)
    finally:
        # Restore each module, including intentionally frozen batch-normalization layers.
        for module, training in original_modes:
            module.training = training

    stacked = np.stack(sample_prob_list, axis=0)
    return {
        "samples": stacked,
        "mean_probs": stacked.mean(axis=0),
        "labels": labels,
        "indices": indices,
        "embeddings": mean_embeddings,
    }
