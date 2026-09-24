# Local frozen-feature label-repair pilot — protocol draft v1

**Superseded before execution by [RunPod amendment v1](RUNPOD_FEATURE_REPAIR_AMENDMENT_V1.md).** No real-data feature extraction, head training or pilot outcomes were produced on the laptop. The scientific design below is retained; its local-device paragraph is superseded. This is a small new study of corrected dropout/repair mechanics. It is not a replication of the historical full-ConvNeXt experiments, a clinical model, or a new foundation model.

## Data and pretrained source

Use the recovered HAM input snapshot and its persisted split: 7,028 train, 1,502 validation, 1,485 test images; group IDs match the recorded lesion IDs and do not span splits. Freeze metadata, split, extraction receipts and every image's encoded hash. The HAM-only audit found two canonical-pixel-equal pairs within their own lesion group/split and none across splits. No patient IDs are inferred.

External descriptive evaluation uses the independently recovered official ISIC2019 test archive. The two official CSVs are byte-identical to the recovered CSVs and all 8,238 image names/sizes match the prior inventory; historical Drive image byte identity is unproved. Retain the historical class mapping (SCC and AK → `akiec`, exclude UNK), yielding 6,191 images. Also report the prespecified conservative sensitivity subset excluding all 1,455 mapped external images with at least one complete-radius4 dHash candidate against any HAM split: 4,736 images remain. These are unresolved similarity candidates; neither exclusion nor zero exact pixel matches establishes patient independence. The full set and filtered set remain separately labeled.

Images remain private. The official challenge data are CC BY-NC4.0; preserve source/license attribution and publish no images or per-image identifiers.

Frozen encoder: `timm/efficientnet_b0.ra_in1k`, revision `1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a`, Apache-2.0 as declared in the pinned model card. Load the pinned Safetensors file into the matching 1,000-class architecture strictly, then use the 1,280-dimensional pooled pre-classifier features. Freeze the original weight/config/card hashes. Do not use the unrelated local CIFAR checkpoints. Credit pretrained ImageNet features; the encoder is not trained here.

Use the pinned encoder's ordinary evaluation transform: RGB, bicubic resize of the shorter side to256, center crop224, tensor normalization with mean(0.485,0.456,0.406), std(0.229,0.224,0.225). No augmentation, transform tuning or image resizing based on labels. Extract/cache features once in eval mode and verify the encoder parameters/buffers remain unchanged.

## Fixed training and matched controls

Two seeds: **17 and29**. Seven-class heads only: registered `Dropout(p=0.2)` followed by a linear classifier. All arms use this same architecture and initialization for a seed; dropout is active during training, disabled for deterministic inference, and selectively enabled for MC inference. The corrected helper must reject an absent/inactive dropout path. At least two MC draws are required; this study uses eight.

For each seed:

1. Simulate20% symmetric label noise on the training labels using the repository's noise generator. True labels are used by the data manager to create this simulation; acquisition receives predictions/observed labels only. Record the realized flip count.
2. Train one shared initial head for30 epochs on the observed labels. AdamW, learning rate0.001, weight decay0.0001, batch256, ordinary shuffling. Cross-entropy uses fixed inverse-frequency class weights derived from the initial **observed** labels only. Keep those weights fixed for all arms.
3. Use the initial head to obtain eight-draw MC predictions on the training pool. Select exactly `floor(0.05*7028)=351` images either uniformly at random or by descending BALD score; ties use ascending sample order. Acquisition cannot access clean training labels, validation labels, test labels or external labels.
4. Only after the selected indices are fixed, the oracle data manager replaces their observed labels with the known clean labels. This is simulated oracle repair, not actual clinician annotation. Both strategies receive351 queries, including queries whose observed labels were already correct.
5. Clone the same initial head and optimizer state into three arms: **no repair**, **random repair**, **BALD repair**. Each receives the same10 continuation epochs and the same batch/dropout RNG schedule for that seed. No early stopping or checkpoint selection; evaluate the final fixed-step checkpoint. No additional clean-reference arm or hyperparameter sweep.

Keep noise generation, initial model initialization, initial training, acquisition draws, random queries, continuation, validation MC and final evaluation RNG streams separately seeded and recorded. Seeds request repeatability; they do not establish deterministic Metal/GPU kernels.

## Inference, calibration and metrics

For every trained head, evaluate both **deterministic softmax confidence** and **eight-draw MC mean prediction**, which share exactly the same learned weights. This separates stochastic inference from training/repair effects.

Fit a separate scalar temperature on validation labels only for each predictor/arm/seed, at most50 LBFGS iterations. Deterministic calibration uses logits; MC calibration uses log(mean probability) from validation MC draws and applies that temperature to the corresponding test MC mean. Align sample IDs explicitly. Do not calibrate MC metrics using the deterministic predictor's logits.

After all training and calibration are fixed, evaluate internal test and both external cohorts. The candidate-excluded external cohort reuses slices of the full external prediction arrays, including the same MC draws; it does not trigger new random predictions. Report calibrated and uncalibrated balanced accuracy, macro F1, accuracy, NLL, multiclass Brier score, ECE (15 equal-width bins), per-class precision/recall/F1/support and selective risk/coverage. Undefined metrics remain null with reasons. Report actual class support for the filtered cohort. Report per-seed results and descriptive means/ranges; two seeds do not justify population confidence intervals or significance claims.

Also retain realized repaired-corruption counts, selection overlap, training loss/steps, observed dropout execution/variation, temperature values, feature/checkpoint hashes and elapsed time. Negative or incomplete outcomes remain visible. No model or inclusion rule is selected based on test/external results.

## Resource and publication bounds

Local Apple M4 Max with48GiB RAM. Frozen feature extraction uses MPS with per-process memory fraction≤0.2, batch32, two CPU threads and zero loader workers. Small cached-feature heads and calibration run on CPU. No cloud upload or paid inference/GPU allocation. Hard wall budget:30 minutes total; stop with an incomplete receipt if exceeded or if resource/model/data checks fail. No silent device fallback, automatic extra seeds, epochs or retry training.

Before execution, root reviews the concrete protocol; record source, package, weight, data/split/exclusion and configuration hashes in a timestamped local freeze. Private outputs contain feature arrays, image identifiers, selected indices, predictions and newly trained heads. Public outputs contain aggregate/anonymized metrics, tables/plots and reproducibility hashes only. Original historical source/results are preserved; the new run is clearly identified as a frozen-encoder/head pilot.
