# RunPod frozen-feature repair pilot — execution amendment v1

Recorded before any pilot feature extraction, training or held-out evaluation. The user requested that experiments run on RunPod instead of the laptop. The unexecuted [local draft](LOCAL_FEATURE_REPAIR_PILOT_V1.md) remains as the scientific design: data, splits, source and pretrained weight hashes, two seeds, simulated noise, matched controls, epochs, acquisition budget, calibration, metrics and interpretation are unchanged. This is an execution-environment amendment, not a response to outcomes.

## Remote execution and freeze

Use exactly one RunPod Secure Cloud NVIDIA RTX4090 with24GB VRAM, at most$1/hour, with no persistent volume. The planned official image is `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`; record its immutable registry digest in the allocation receipt. Record the actual driver, CUDA, Python and installed package versions before execution. Freeze the script, all imported repository source, both protocol documents, image/split/exclusion manifests and Safetensors encoder hash on the pod before any real-data forward pass. Copy the freeze receipt to the operator host before starting the experiment.

The encoder uses CUDA float32, with autocast, TF32 and cuDNN benchmarking disabled. Feature batch32, two CPU threads and zero DataLoader workers remain unchanged. Heads, MC sampling, temperature fitting and metrics use the pod's CPU; this preserves the matched CPU RNG schedule in the draft. There is no local/MPS fallback. Seeds are recorded without claiming cross-hardware bitwise determinism.

Dependency changes are operational setup only and must finish before freeze. Abort if the strict Safetensors architecture load or required package/API checks fail. Synthetic unit fixtures may check code correctness; no real-data pilot runs on the laptop.

## Bounded allocation and shutdown

The account must have no active pod before allocation. A controller on the existing portfolio VPS creates a unique experiment lease before requesting the pod. An independent systemd watchdog on that VPS terminates only the pod matching that exact lease name/id after60 minutes from the creation request, including setup and transfer time. The lease has a$3 maximum total envelope; the admitted GPU rate must be positive and≤$1/hour. Unexpected rates trigger immediate termination. No creation retry after an uncertain response: discover by the exact lease name first.

The experiment itself has a30-minute SIGALRM bound plus an outer process timeout. It may start only with at least35 minutes left on the pod lease, leaving5 minutes for output transfer. No automatic retry, additional seeds, changed hyperparameters or extended lease. If setup exceeds25 minutes, stop without running and preserve an incomplete setup receipt. The controller copies and hashes complete or partial outputs before immediate normal termination; the watchdog remains armed until the API confirms absence. If extraction, training or evaluation fails, preserve the failure and completed artifacts without inventing results.

## Data handling

Transfer only the specifically recovered research inputs required by the frozen design, over authenticated SSH: licensed HAM/ISIC images, required CSV/JSON provenance, the candidate-exclusion list, pinned Safetensors weights and source code. No account credentials, browser state, unrelated local files or RunPod API key enter the pod. The controller key stays on the VPS. Image-level inputs and model outputs remain private; publish only aggregate reports, code and hashes. No public image hosting or redistribution. Terminating the nonpersistent pod removes its remote working copy after verified recovery of outputs.

The official ISIC input is under [CC BY-NC4.0](https://creativecommons.org/licenses/by-nc/4.0/) and is used for this noncommercial research pilot. Preserve the [official dataset attribution](https://challenge.isic-archive.com/data/) and the pinned pretrained model's Apache-2.0 notice. This pilot does not confer clinical validity or patient independence, and it is not a replication of historical full-CNN results.
