#!/usr/bin/env python3
"""Derive descriptive aggregate tables/figures from the completed fixed pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_directory", type=Path)
    args = parser.parse_args()
    directory = args.artifact_directory
    result_path = directory / "results.json"
    result = json.loads(result_path.read_text())
    if result["status"] != "complete" or len(result["results"]) != 36:
        raise ValueError("Expected complete frozen six-head, two-predictor, three-cohort pilot")
    rows = result["results"]
    arms = ("no_repair", "random_repair", "bald_repair")
    cohorts = ("test", "external_full", "external_candidate_excluded")
    methods = ("deterministic", "mc_mean")
    metrics = ("balanced_accuracy", "macro_f1", "accuracy", "ece", "nll", "brier")
    summary = []
    for cohort in cohorts:
        for method in methods:
            for arm in arms:
                selected = [r for r in rows if r["cohort"] == cohort and r["predictor"] == method and r["arm"] == arm]
                if sorted(r["seed"] for r in selected) != [17, 29]:
                    raise ValueError("Missing/duplicate prespecified seed")
                stats = {metric: {"mean": statistics.mean(r["calibrated"][metric] for r in selected), "minimum": min(r["calibrated"][metric] for r in selected), "maximum": max(r["calibrated"][metric] for r in selected)} for metric in metrics}
                summary.append({"cohort": cohort, "predictor": method, "arm": arm, "calibrated": stats})
    derived = {"source_results_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(), "freeze_sha256": result["freeze_sha256"], "summary": summary, "uncertainty_statement": "Means and observed ranges of two fixed seeds; no population confidence interval or significance claim"}
    (directory / "descriptive-summary.json").write_text(json.dumps(derived, indent=2) + "\n")

    lines = ["# Frozen-feature label-repair pilot: measured results", "", f"Executed on RunPod; {result['started_at_utc']} to {result['finished_at_utc']}. Experiment wall time: {result['elapsed_seconds']:.1f} seconds. Both prespecified seeds completed all three arms, producing 36 predictor/cohort result rows.", "", "A frozen ImageNet-pretrained EfficientNet-B0 encoder supplies features; only new dropout/linear heads are trained. This is a small simulated label-noise/oracle-repair pilot, not the historical full-CNN experiment, a new foundation model or clinical validation.", "", "All training and validation-only temperatures were fixed before test/external evaluation. Each repair arm receives 351 queries and the same continuation budget; the no-repair control receives the same continuation steps. The candidate-excluded cohort reuses the full external predictions, including identical MC draws.", "", "## Calibrated outcomes", "", "Entries are descriptive means across seeds 17 and 29. Full per-seed, calibrated/uncalibrated values, per-class metrics and mechanism receipts are in [results.json](results.json); observed ranges are in [descriptive-summary.json](descriptive-summary.json). Two seeds do not establish superiority or statistical significance.", ""]
    for cohort in cohorts:
        lines += [f"### {cohort} — {result['cohort_sizes'][cohort]:,} images", "", "| Predictor / repair | Balanced accuracy | Macro F1 | Accuracy | ECE | NLL | Brier |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in [r for r in summary if r["cohort"] == cohort]:
            lines.append("| " + row["predictor"] + " / " + row["arm"] + " | " + " | ".join(f"{row['calibrated'][m]['mean']:.4f}" for m in metrics) + " |")
        lines += [""]
    ham_mc = {r["arm"]: r["calibrated"]["balanced_accuracy"]["mean"] for r in summary if r["cohort"] == "test" and r["predictor"] == "mc_mean"}
    lines += ["## Interpretation", "", f"Calibrated MC-mean HAM balanced accuracy is {ham_mc['no_repair']:.4f} without repair, {ham_mc['random_repair']:.4f} with random repair and {ham_mc['bald_repair']:.4f} with BALD repair. This pilot does not establish a predictive advantage for BALD. The full external cohorts have balanced accuracy around 0.35 and ECE around 0.20; the measurements do not support clinical deployment. Repairing more simulated corrupt labels is not equivalent to improving held-out predictions.", "", "The pinned image tag names PyTorch 2.4.0, but its actual pre-execution runtime was PyTorch 2.4.1+cu124 / torchvision 0.19.1+cu124. The immutable container digest and actual package versions are retained in the operations receipt and freeze. No laptop real-data pilot ran.", ""]
    lines += ["## Oracle accounting", "", "Noise is simulated in the training pool only. A query can return an already-correct label; the matched budget counts every query.", "", "| Seed | Repair arm | Queries | Actually corrupted labels repaired | Random/BALD selection overlap |", "|---:|---|---:|---:|---:|"]
    for row in result["training"]:
        lines.append(f"| {row['seed']} | {row['arm']} | {row['queries']} | {row['corrupted_labels_repaired']} | {row['random_bald_selection_overlap']} |")
    lines += ["", "## Boundaries", "", "- HAM uses the recovered split: 7,028 training, 1,502 validation and 1,485 test images. No recovered metadata lesion group or exact decoded-pixel group spans those splits; this does not establish patient independence.", "- Official ISIC2019 evaluation uses 6,191 mapped images (including the disclosed SCC/AK→akiec coarsening). Excluding 1,455 unresolved radius 4 dHash candidates leaves 4,736. This is a conservative descriptive sensitivity, not an adjudicated independent or 'clean' cohort.", "- No image, sample identifier, feature vector, predicted row, private cloud path or checkpoint is included in this public evidence directory. Image/weight licenses are separate from the MIT source license.", "- Historical softmax/full-CNN result tables remain unchanged. The new MC path measures head dropout only; its execution does not prove useful uncertainty or clinical safety.", "", "## Reproduction and provenance", "", "The pre-execution [frozen protocol](frozen-protocol.json) records exact source, dataset, split, candidate-list and pretrained-weight hashes, actual environment and settings. The local draft was amended to RunPod before real-data execution. Source/runtime/input setup precedes freeze; publication follows execution. Authorized users must acquire the licensed datasets and pinned weights separately.", "", "Regenerate this report/figure with `python scripts/report_feature_repair_pilot.py ARTIFACT_DIRECTORY`. This command reads aggregate results only and does not train or evaluate a model.", "", "![Calibrated MC-mean results for both fixed seeds](pilot-comparison.png)", ""]
    operations_path = directory / "operations-receipt.json"
    if operations_path.exists():
        operations = json.loads(operations_path.read_text())
        lines += ["## Operations and exact source", "", f"There were {operations['allocations']} allocations and {operations['real_data_experiments']} real-data experiment. Two setup-only failures were retained: the NumPy API compatibility test failure, then a slow VPS-to-pod transfer. The completed setup passed all90 tests; direct authenticated transfer resolved the transport issue. No model outcome was discarded or rerun.", "", f"Combined rate-times-allocation-lifetime estimate: ${operations['total_rate_times_elapsed_estimate_usd']:.6f}. Separately observed account-balance decrease: ${operations['observed_account_balance_decrease_usd']:.6f}. Itemized provider billing was still pending; neither figure is represented as a settled invoice. All pods were terminated and ephemeral SSH keys removed. See [operations receipt](operations-receipt.json).", "", "[Exact executed-source archive](executed-source.tar.gz) contains only the46 frozen source/config/protocol files, with a [hash manifest](executed-source-manifest.json). The private archive containing medical features, identifiers, predictions and checkpoints is not published.", ""]
    (directory / "REPORT.md").write_text("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["svg.hashsalt"] = "trustquery-feature-pilot-v1"
    import matplotlib.pyplot as plt
    colors = ("#475569", "#0369a1", "#0f766e")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.5))
    for column, cohort in enumerate(cohorts):
        for row_index, metric in enumerate(("balanced_accuracy", "ece")):
            ax = axes[row_index, column]
            for j, (arm, color) in enumerate(zip(arms, colors)):
                values = [r["calibrated"][metric] for r in rows if r["cohort"] == cohort and r["predictor"] == "mc_mean" and r["arm"] == arm]
                ax.scatter([j-.05,j+.05], values, s=28, color=color, zorder=3)
                ax.hlines(statistics.mean(values), j-.19, j+.19, colors=color, linewidth=2)
            ax.set_xticks(range(3), ["No repair", "Random", "BALD"])
            ax.set_ylabel("Balanced accuracy" if metric == "balanced_accuracy" else "ECE · lower is better")
            ax.set_title(cohort.replace("external_candidate_excluded", "External · candidates excluded").replace("external_full", "External · full").replace("test", "HAM test"), fontsize=10)
            ax.set_ylim(0, 1 if metric == "balanced_accuracy" else max(.25, max(r["calibrated"]["ece"] for r in rows if r["predictor"] == "mc_mean")*1.12))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
    fig.suptitle("Frozen features / new heads · calibrated 8-draw MC prediction", fontsize=14)
    fig.text(.5,.012,"Left/right dots: seeds 17/29. Bars: means. No significance or patient-independence claim.",ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95))
    fig.savefig(directory / "pilot-comparison.png", dpi=180)
    svg_path = directory / "pilot-comparison.svg"
    fig.savefig(svg_path, metadata={"Date": None})
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(json.dumps({"source_results_sha256": derived["source_results_sha256"], "summary_rows": len(summary)}))


if __name__ == "__main__": main()
