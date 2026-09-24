#!/usr/bin/env python3
"""Read-only inventory for an overlap audit, never an image adjudication.

Only explicitly supplied project roots and the historical report's documented
Colab paths are checked. No image bytes, diagnostic labels or patient identities
are read or exported. Output refuses overwrite.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


EXPECTED = (
    "data/ham10000/HAM10000_metadata.csv",
    "data/ham10000/images",
    "data/ham10000/splits.csv",
    "data/isic2019_external_test/ISIC_2019_Test_GroundTruth.csv",
    "data/isic2019_external_test/ISIC_2019_Test_Metadata.csv",
    "data/isic2019_external_test/images",
    "artifacts/overlap/ham10000-isic2019/near_duplicate_candidates.csv",
    "artifacts/overlap/ham10000-isic2019/exact_matches.csv",
)
SEARCH_NAMES = {
    "HAM10000_metadata.csv",
    "ISIC_2019_Test_Metadata.csv",
    "ISIC_2019_Test_GroundTruth.csv",
    "near_duplicate_candidates.csv",
}


def inventory(repo, original):
    historical = repo / "artifacts/overlap/ham10000-isic2019/overlap_report.json"
    content = historical.read_bytes()
    report = json.loads(content)
    roots = []
    for label, root in (
        ("current_checkout", repo),
        ("original_documented_project", original),
    ):
        discovered = []
        for path in root.rglob("*"):
            if path.is_file() and path.name in SEARCH_NAMES:
                discovered.append(str(path.relative_to(root)))
        roots.append(
            {
                "logical_root": label,
                "exists": root.is_dir(),
                "expected_paths": [
                    {
                        "path": name,
                        "exists": (root / name).exists(),
                        "kind": "directory"
                        if (root / name).is_dir()
                        else "file"
                        if (root / name).is_file()
                        else "missing",
                    }
                    for name in EXPECTED
                ],
                "recursive_named_input_matches": sorted(discovered),
                "data_directory_entries": sorted(
                    p.name for p in (root / "data").iterdir()
                )
                if (root / "data").is_dir()
                else None,
            }
        )
    documented = [
        {"path": report[key], "exists": Path(report[key]).is_file()}
        for key in ("exact_matches_csv", "near_duplicate_candidates_csv")
    ]
    available = any(item["exists"] for root in roots for item in root["expected_paths"])
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "kind": "bounded_local_input_inventory_not_overlap_adjudication",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "inventory_source_sha256": sha(Path(__file__)),
        "historical_summary_sha256": hashlib.sha256(content).hexdigest(),
        "historical_audit_source_sha256": sha(
            repo / "scripts/audit_ham10000_isic2019_overlap.py"
        ),
        "historical_reported_counts_not_recomputed": {
            k: report[k]
            for k in (
                "ham10000_samples",
                "isic2019_external_samples",
                "exact_match_count",
                "near_duplicate_candidate_count",
                "dhash_threshold",
            )
        },
        "roots": roots,
        "historical_documented_csv_paths": documented,
        "status": "inputs_require_review"
        if available
        or any(r["recursive_named_input_matches"] for r in roots)
        or any(p["exists"] for p in documented)
        else "blocked_missing_inputs",
        "candidate_pairs_adjudicated": None,
        "decoded_pixel_duplicate_count": None,
        "matching_lesion_identifier_count": None,
        "images_decoded": 0,
        "network_requests": 0,
        "raw_data_modified": False,
        "interpretation": "Missing files are a measurement blocker, not evidence of zero overlap. The historical near-candidate count has not been reproduced or adjudicated.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    result = inventory(repo, args.original_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "images_decoded": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
