"""One tiny synthetic CPU training/evaluation pass; not medical accuracy evidence."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import torch

from trustquerynet.data.common import BaseImageDataset
from trustquerynet.data.transforms import build_eval_transform
from trustquerynet.training import trainer


class SyntheticColors(BaseImageDataset):
    def _load_pil_image(self, row):
        return Image.new("RGB", (8, 8), (220, 30, 30) if row["y_clean"] == 0 else (30, 220, 30))


def test_actual_trainer_keeps_mc_prediction_and_calibration_basis_consistent(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    datasets = {}
    for split, count in (("train", 8), ("val", 4), ("test", 4)):
        manifest = pd.DataFrame({"sample_id": [f"{split}-{i}" for i in range(count)], "group_id": [f"{split}-{i}" for i in range(count)], "y_clean": np.arange(count) % 2, "split": split})
        datasets[split] = SyntheticColors(manifest, build_eval_transform(8))
    bundle = SimpleNamespace(**datasets, class_names=["red", "green"], manifests={key: value.manifest.copy() for key, value in datasets.items()})

    def tiny_backbone(**kwargs):
        assert kwargs["mc_dropout_head_rate"] == 0.2
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(0.2), torch.nn.Linear(3, 2))

    monkeypatch.setattr(trainer, "create_backbone", tiny_backbone)
    monkeypatch.setattr(trainer, "save_reliability_diagram", lambda *a, **k: None)
    monkeypatch.setattr(trainer, "save_risk_coverage_plot", lambda *a, **k: None)
    cfg = {"seed": 11, "device": "cpu", "deterministic": True, "num_workers": 0,
        "dataset": {"img_size": 8}, "training": {"backbone": "synthetic", "epochs": 1, "batch_size": 4, "loss": "cross_entropy", "optimizer": "adamw", "lr": 0.01, "pretrained": False, "mc_dropout_head_rate": 0.2, "amp": False},
        "uncertainty": {"method": "mc_dropout", "mc_dropout_samples": 2}, "evaluation": {"checkpoint_policy": "last", "num_thresholds": 3, "bootstrap_samples": 0}}
    result = trainer.train_one_run(cfg, dataset_bundle=bundle, output_dir=tmp_path / "synthetic", apply_noise=False)
    assert result.metrics["calibration_basis"] == "log_mc_mean_probabilities"
    assert result.train_mc_probs.shape == (2, 8, 2)
    assert result.test_probs.shape == (4, 2)
    assert result.metrics["selected_checkpoint"]["epoch"] == 1
    for split in ("train", "validation", "test"):
        assert result.metrics["mc_dropout_mechanism"][split]["dropout_forward_calls"] > 0
    assert np.isfinite(result.test_probs).all()
