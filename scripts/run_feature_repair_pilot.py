#!/usr/bin/env python3
"""Operator-only frozen-encoder/head pilot, restricted to a single RunPod GPU."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time

import numpy as np
from PIL import Image
import torch
import timm
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from safetensors.torch import load_file, save_file
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_cross_dataset_pixels import load_inputs  # noqa: E402
from audit_ham_pixels import digest, sha_file  # noqa: E402
from trustquerynet.active.acquisition import compute_scores  # noqa: E402
from trustquerynet.eval.metrics import compute_all  # noqa: E402
from trustquerynet.noise.symmetric import SymmetricNoise  # noqa: E402
from trustquerynet.training.trainer import _prediction_basis  # noqa: E402
from trustquerynet.uncertainty.mc_dropout import predict_mc_dropout  # noqa: E402
from trustquerynet.uncertainty.temperature_scaling import fit_temperature  # noqa: E402

PROTOCOL = "trustquery-runpod-feature-repair-v1"
WEIGHT_SHA = "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ARMS = ("no_repair", "random_repair", "bald_repair")
SEEDS = (17, 29)


def settings():
    return {"protocol": PROTOCOL, "seeds": list(SEEDS), "arms": list(ARMS), "encoder": "efficientnet_b0", "encoder_revision": "1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a", "encoder_weight_sha256": WEIGHT_SHA,
        "classes": CLASSES, "image_size": 224, "resize_shorter_side": 256, "interpolation": "bicubic", "feature_batch": 32, "head_batch": 256,
        "noise_rate": 0.2, "initial_epochs": 30, "continuation_epochs": 10, "query_fraction": 0.05, "queries": 351,
        "dropout": 0.2, "mc_samples": 8, "learning_rate": 0.001, "weight_decay": 0.0001, "temperature_max_iter": 50,
        "cpu_threads": 2, "loader_workers": 0, "maximum_seconds": 1800, "cuda_precision": "float32; autocast and TF32 disabled",
        "class_weighting": "Inverse frequency from initial observed labels; fixed across all arms", "checkpoint_selection": "Final fixed-step head; no early stopping or test selection",
        "seed_streams": {"noise": 0, "head_initialization": 1000, "initial_training": 2000, "acquisition_draws": 3000, "random_queries": 4000, "continuation": 5000, "validation_mc": 6000, "evaluation_mc": 7000},
        "encoder_device": "cuda:0", "head_training_device": "cpu_on_runpod", "calibration_device": "cpu_on_runpod", "pod_maximum_seconds": 3600, "maximum_hourly_usd": 1.0, "maximum_allocation_usd": 3.0}


def source_hashes():
    paths = list((ROOT / "trustquerynet").rglob("*.py"))
    paths += [Path(__file__), ROOT / "scripts/audit_cross_dataset_pixels.py", ROOT / "scripts/audit_ham_pixels.py", ROOT / "scripts/prepare_feature_pilot_inputs.py", ROOT / "configs/feature-pilot-requirements.txt", ROOT / "docs/LOCAL_FEATURE_REPAIR_PILOT_V1.md", ROOT / "docs/RUNPOD_FEATURE_REPAIR_AMENDMENT_V1.md"]
    return {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(paths)}


def environment():
    return {"python": platform.python_version(), "platform": platform.system(), "architecture": platform.machine(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "torchvision", "timm", "numpy", "pillow", "safetensors", "scikit-learn")},
        "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
        "cuda_devices": [{"name": torch.cuda.get_device_name(i), "memory_bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],
        "runpod_environment_present": bool(os.environ.get("RUNPOD_POD_ID"))}


def require_runpod_cuda():
    if platform.system() != "Linux" or not os.environ.get("RUNPOD_POD_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Real-data execution requires one CUDA GPU inside the reviewed RunPod pod; local/MPS fallback is disabled")


def inputs(directory, weights):
    rows, ham_meta, labels, splits, external, _, provenance = load_inputs(directory)
    if sha_file(weights / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Pinned encoder weight hash mismatch")
    card = (weights / "README.md").read_text()
    if "license: apache-2.0" not in card:
        raise ValueError("Pinned encoder model-card license declaration absent")
    exclusions = set()
    candidates = directory / "cross-pixel-audit-v1/complete-radius4.csv"
    with candidates.open() as f:
        for row in csv.DictReader(f):
            if row["mapped_external"] == "True":
                exclusions.add(row["external_sample_id"])
    if len(exclusions) != 1455:
        raise ValueError("Candidate-exclusion snapshot differs from reviewed audit")
    items = []
    for dataset, folder in (("ham", "ham_images"), ("isic", "isic_images_official")):
        for row in rows[dataset]:
            sample = Path(row["name"]).stem
            label = labels[sample] if dataset == "ham" else external[sample]["mapped_label"]
            items.append({"dataset": dataset, "sample_id": sample, "path": str(directory / folder / row["name"]), "sha256": row["sha256"],
                "label": CLASSES.index(label) if label is not None else -1, "split": splits[sample] if dataset == "ham" else "external", "excluded": sample in exclusions if dataset == "isic" else False})
    provenance.update(candidate_csv_sha256=sha_file(candidates), encoder_files_sha256={name: sha_file(weights / name) for name in ("model.safetensors", "config.json", "README.md")}, encoder_license="Apache-2.0", feature_order_sha256=digest([{k: row[k] for k in ("dataset", "sample_id", "sha256", "split", "excluded")} for row in items]), external_candidate_exclusions=len(exclusions))
    return items, provenance


def freeze(args):
    _, provenance = inputs(args.inputs, args.weights)
    require_runpod_cuda()
    value = {"protocol": PROTOCOL, "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "configuration": settings(), "input_provenance": provenance,
        "source_sha256": source_hashes(), "environment": environment(), "freeze_scope": "RunPod pre-execution freeze after unexecuted local draft was superseded; public release follows execution", "interpretation": "Frozen ImageNet encoder and new heads, simulated noise/oracle repair; not historical full-CNN replication or clinical validation"}
    value["sha256"] = digest(value)
    args.freeze.parent.mkdir(parents=True, exist_ok=True)
    with args.freeze.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"frozen": True, "sha256": value["sha256"]}))


class ImageInputs(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([transforms.Resize(256, interpolation=InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        if path.is_symlink() or sha_file(path) != row["sha256"]:
            raise ValueError("Image bytes changed after freeze")
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))


class FeatureInputs(Dataset):
    def __init__(self, values, labels=None):
        self.values = np.asarray(values, dtype=np.float32)
        self.labels = np.full(len(values), -1, dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return {"image": torch.from_numpy(self.values[index]), "y_clean": int(self.labels[index]), "index": index}


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(data.dtype).encode()); h.update(str(tuple(data.shape)).encode()); h.update(data.numpy().tobytes())
    return h.hexdigest()


def extract_features(items, weights, output, progress):
    model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1000)
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
    model.eval().requires_grad_(False)
    before = state_hash(model)
    require_runpod_cuda()
    model = model.to("cuda:0")
    chunks = []
    loader = DataLoader(ImageInputs(items), batch_size=32, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            features = model.forward_head(model.forward_features(batch.to("cuda:0")), pre_logits=True)
            chunks.append(features.cpu().numpy())
            if (index + 1) % 50 == 0:
                progress("features", min((index + 1) * 32, len(items)))
    torch.cuda.synchronize()
    if state_hash(model) != before:
        raise RuntimeError("Frozen encoder parameters or buffers changed")
    values = np.concatenate(chunks).astype(np.float32)
    if values.shape != (len(items), 1280) or not np.isfinite(values).all():
        raise ValueError("Unexpected encoder feature shape or nonfinite values")
    np.save(output / "features.npy", values, allow_pickle=False)
    memory = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    del model
    torch.cuda.empty_cache()
    return values, {"state_hash_before_and_after": before, "feature_file_sha256": sha_file(output / "features.npy"), "feature_shape": list(values.shape), "memory_at_completion": memory}


def train_head(head, optimizer, features, labels, class_weights, epochs, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    x, y = torch.from_numpy(np.asarray(features, dtype=np.float32)), torch.as_tensor(labels, dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights, dtype=torch.float32))
    head.train()
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=generator)
        total = 0.0
        for start in range(0, len(order), 256):
            selected = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x[selected]), y[selected])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(selected)
        losses.append(total / len(y))
    return losses


def acquire(method, *, sample_probabilities, budget, seed):
    """Acquisition cannot accept clean labels, validation targets or test data."""
    count = sample_probabilities.shape[1]
    if not 0 <= budget <= count:
        raise ValueError("Invalid acquisition budget")
    if method == "random":
        return np.sort(np.random.default_rng(seed).choice(count, budget, replace=False))
    if method != "bald":
        raise ValueError("Unknown matched acquisition arm")
    if np.array_equal(sample_probabilities, np.broadcast_to(sample_probabilities[0], sample_probabilities.shape)):
        raise ValueError("No observed stochastic variation for BALD selection")
    scores = compute_scores("bald", sample_probabilities)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite BALD score")
    return np.lexsort((np.arange(count), -scores))[:budget]


def oracle_repair(observed, selected, clean):
    selected = np.asarray(selected, dtype=np.int64)
    if len(set(selected.tolist())) != len(selected) or (selected < 0).any() or (selected >= len(observed)).any():
        raise ValueError("Invalid oracle query indices")
    result = np.asarray(observed).copy()
    result[selected] = np.asarray(clean)[selected]
    return result


def predict(head, features, labels, seed):
    loader = DataLoader(FeatureInputs(features, labels), batch_size=256, shuffle=False, num_workers=0)
    head.eval()
    with torch.no_grad():
        logits = torch.cat([head(batch["image"]) for batch in loader]).numpy()
    reference = {"logits": logits, "probs": torch.softmax(torch.from_numpy(logits), dim=1).numpy(), "indices": np.arange(len(features)), "labels": np.asarray(labels)}
    torch.manual_seed(seed)
    mc = predict_mc_dropout(head, loader, torch.device("cpu"), 8)
    return reference, mc


def metric_bundle(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    result = compute_all(labels, probabilities, thresholds=np.linspace(0, 1, 101))
    if result["coverage_at_0.5"] == 0:
        result["risk_at_0.5"] = float("nan")
    result["balanced_accuracy"] = float(balanced_accuracy_score(labels, probabilities.argmax(axis=1)))
    result["nll"] = float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
    precision, recall, f1, support = precision_recall_fscore_support(labels, probabilities.argmax(axis=1), labels=np.arange(7), zero_division=0)
    result["per_class"] = {name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i, name in enumerate(CLASSES)}
    result["samples"] = len(labels)
    reasons = {key: "Metric unavailable for this cohort/probability configuration; see per-class support" for key, value in result.items() if isinstance(value, float) and not math.isfinite(value)}
    result = {key: value if not isinstance(value, float) or math.isfinite(value) else None for key, value in result.items()}
    result["unavailable_metric_reasons"] = reasons
    return result


def slice_predictions(base, mc, positions):
    """A sensitivity cohort reuses original predictions, never new MC draws."""
    return ({key: np.asarray(value)[positions] for key, value in base.items()},
        {**mc, "indices": np.asarray(mc["indices"])[positions], "labels": np.asarray(mc["labels"])[positions],
         "mean_probs": np.asarray(mc["mean_probs"])[positions], "samples": np.asarray(mc["samples"])[:, positions],
         "mechanism": {**mc["mechanism"], "scope": "Full external inference reused before candidate exclusion"}})


def run(args):
    require_runpod_cuda()
    items, provenance = inputs(args.inputs, args.weights)
    frozen = json.loads(args.run.read_text())
    if frozen.get("sha256") != digest({k: v for k, v in frozen.items() if k != "sha256"}) or frozen["configuration"] != settings() or frozen["input_provenance"] != provenance or frozen["source_sha256"] != source_hashes() or frozen["environment"] != environment():
        raise ValueError("Frozen source, inputs, runtime or settings changed")
    private = args.private_output.resolve()
    if private == ROOT or ROOT in private.parents:
        raise ValueError("Feature/prediction/image identity artifacts must stay private")
    private.mkdir(parents=True, exist_ok=False, mode=0o700)
    args.public_output.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(timezone.utc)
    if started_at <= datetime.fromisoformat(frozen["frozen_at_utc"]):
        raise ValueError("Execution must follow freeze")
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    begin = time.perf_counter()
    manifest = {"status": "running", "started_at_utc": started_at.isoformat(), "freeze_sha256": frozen["sha256"], "real_data_training_started": False}
    def progress(stage, completed=None):
        manifest.update(stage=stage, completed=completed, elapsed_seconds=time.perf_counter() - begin)
        (private / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"stage": stage, "completed": completed, "elapsed_seconds": round(manifest["elapsed_seconds"], 1)}), flush=True)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("1800-second pilot bound")))
    signal.alarm(1800)
    trained = []
    try:
        progress("feature_extraction", 0)
        features, encoder_receipt = extract_features(items, args.weights, private, progress)
        labels = np.array([row["label"] for row in items], dtype=np.int64)
        indices = {split: np.array([i for i, row in enumerate(items) if row["dataset"] == "ham" and row["split"] == split]) for split in ("train", "val", "test")}
        indices["external_full"] = np.array([i for i, row in enumerate(items) if row["dataset"] == "isic" and row["label"] >= 0])
        indices["external_candidate_excluded"] = np.array([i for i, row in enumerate(items) if row["dataset"] == "isic" and row["label"] >= 0 and not row["excluded"]])
        if {k: len(v) for k, v in indices.items()} != {"train": 7028, "val": 1502, "test": 1485, "external_full": 6191, "external_candidate_excluded": 4736}:
            raise ValueError("Frozen cohort sizes changed")
        (private / "feature_order.json").write_text(json.dumps([{k: r[k] for k in ("dataset", "sample_id", "label", "split", "excluded")} for r in items]) + "\n")
        train_x, clean = features[indices["train"]], labels[indices["train"]]
        training_records = []
        for seed in SEEDS:
            observed, noise = SymmetricNoise(0.2, 7).generate(clean, seed=seed)
            counts = np.bincount(observed, minlength=7)
            if (counts == 0).any(): raise ValueError("Observed class absent")
            class_weights = len(observed) / (7 * counts)
            torch.manual_seed(seed + 1000)
            initial = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(1280, 7))
            optimizer = torch.optim.AdamW(initial.parameters(), lr=0.001, weight_decay=0.0001)
            manifest["real_data_training_started"] = True
            progress("initial_head_training", seed)
            initial_loss = train_head(initial, optimizer, train_x, observed, class_weights, 30, seed + 2000)
            torch.manual_seed(seed + 3000)
            unlabeled_loader = DataLoader(FeatureInputs(train_x), batch_size=256, shuffle=False, num_workers=0)
            sampled = predict_mc_dropout(initial, unlabeled_loader, torch.device("cpu"), 8)
            queries = {"no_repair": np.array([], dtype=np.int64), "random_repair": acquire("random", sample_probabilities=sampled["samples"], budget=351, seed=seed + 4000), "bald_repair": acquire("bald", sample_probabilities=sampled["samples"], budget=351, seed=seed + 4000)}
            selection_overlap = len(np.intersect1d(queries["random_repair"], queries["bald_repair"]))
            np.save(private / f"observed-labels-seed{seed}.npy", observed, allow_pickle=False)
            for arm in ARMS:
                selected = queries[arm]
                # Clean labels enter the oracle only after all selected indices are fixed.
                repaired = oracle_repair(observed, selected, clean)
                head = copy.deepcopy(initial)
                arm_optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
                arm_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
                progress("matched_head_continuation", f"{seed}:{arm}")
                losses = train_head(head, arm_optimizer, train_x, repaired, class_weights, 10, seed + 5000)
                checkpoint = private / f"head-seed{seed}-{arm}.safetensors"
                save_file({k: v.detach().contiguous() for k, v in head.state_dict().items()}, str(checkpoint))
                np.save(private / f"queried-indices-seed{seed}-{arm}.npy", selected, allow_pickle=False)
                training_records.append({"seed": seed, "arm": arm, "noise": noise, "realized_corrupted_labels": int(np.sum(observed != clean)), "random_bald_selection_overlap": selection_overlap, "initial_optimizer_steps": 30 * math.ceil(len(clean) / 256), "continuation_optimizer_steps": 10 * math.ceil(len(clean) / 256), "initial_observed_class_counts": counts.tolist(), "fixed_class_weights": class_weights.tolist(), "initial_loss": initial_loss, "continuation_loss": losses, "queries": len(selected), "corrupted_labels_repaired": int(np.sum(observed[selected] != clean[selected])), "checkpoint_sha256": sha_file(checkpoint), "acquisition_mechanism": sampled["mechanism"]})
                trained.append((seed, arm, head))
        progress("validation_calibration", len(trained))
        results = []
        calibrated_heads = []
        for seed, arm, head in trained:
            val_ids = indices["val"]
            val_base, val_mc = predict(head, features[val_ids], labels[val_ids], seed + 6000)
            scalers = {}
            for method in ("deterministic", "mc_mean"):
                val_logits, _, basis = _prediction_basis(val_base, val_mc if method == "mc_mean" else None)
                scaler = fit_temperature(val_logits, labels[val_ids], max_iter=50)
                if not torch.isfinite(scaler.temperature) or float(scaler.temperature.detach()) <= 0: raise ValueError("Invalid temperature")
                scalers[method] = (scaler, basis)
            calibrated_heads.append((seed, arm, head, scalers))
        progress("final_evaluation_after_all_calibration", len(calibrated_heads))
        for seed, arm, head, scalers in calibrated_heads:
            predictions = {}
            for cohort in ("test", "external_full"):
                ids = indices[cohort]
                predictions[cohort] = predict(head, features[ids], labels[ids], seed + 7000)
            positions = np.where(np.isin(indices["external_full"], indices["external_candidate_excluded"]))[0]
            predictions["external_candidate_excluded"] = slice_predictions(*predictions["external_full"], positions)
            for cohort in ("test", "external_full", "external_candidate_excluded"):
                ids = indices[cohort]
                base, mc = predictions[cohort]
                for method in ("deterministic", "mc_mean"):
                    logits, probabilities, basis = _prediction_basis(base, mc if method == "mc_mean" else None)
                    scaler, _ = scalers[method]
                    with torch.no_grad(): calibrated = scaler.predict_proba(torch.as_tensor(logits, dtype=torch.float32)).numpy()
                    results.append({"seed": seed, "arm": arm, "cohort": cohort, "predictor": method, "temperature": float(scaler.temperature.detach()), "calibration_basis": basis, "uncalibrated": metric_bundle(labels[ids], probabilities), "calibrated": metric_bundle(labels[ids], calibrated), "mc_mechanism": mc["mechanism"] if method == "mc_mean" else None})
                    np.savez_compressed(private / f"predictions-{seed}-{arm}-{cohort}-{method}.npz", probabilities=probabilities, calibrated=calibrated)
        for path in private.iterdir():
            if path.is_file(): path.chmod(0o600)
        output = {"protocol": PROTOCOL, "status": "complete", "freeze_sha256": frozen["sha256"], "started_at_utc": started_at.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.perf_counter() - begin, "encoder_receipt": encoder_receipt, "configuration": settings(), "environment": environment(), "cohort_sizes": {k: len(v) for k, v in indices.items()}, "training": training_records, "results": results,
            "private_artifact_sha256": {p.name: sha_file(p) for p in sorted(private.iterdir()) if p.is_file() and p.name != "manifest.json"},
            "interpretation": "Small frozen-ImageNet-encoder/head pilot; simulated label noise and oracle repair, image-level metrics. External full and hash-candidate-excluded sensitivity do not establish patient independence. No historical full-CNN replication, significance or clinical claim."}
        (args.public_output / "results.json").write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (args.public_output / "frozen-protocol.json").write_bytes(args.run.read_bytes())
        manifest.update(status="complete", finished_at_utc=output["finished_at_utc"], completed_heads=len(trained), metric_rows=len(results))
        progress("complete", len(results))
    except BaseException as error:
        manifest.update(status="incomplete", error_type=type(error).__name__, failed_stage=manifest.get("stage"), completed_heads=len(trained))
        progress("stopped")
        (args.public_output / "incomplete.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (args.public_output / "frozen-protocol.json").write_bytes(args.run.read_bytes())
        raise
    finally:
        signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", type=Path)
    action.add_argument("--run", type=Path)
    parser.add_argument("--private-output", type=Path)
    parser.add_argument("--public-output", type=Path)
    args = parser.parse_args()
    if args.freeze: freeze(args)
    else:
        if args.private_output is None or args.public_output is None: parser.error("Separate private/public outputs required")
        run(args)


if __name__ == "__main__": main()
