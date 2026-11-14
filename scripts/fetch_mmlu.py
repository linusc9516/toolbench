"""Download the pinned MMLU test file into data/ (gitignored), check its SHA-256, and print the filter counts.

The only step that needs the network for the mmlu family; every other step reads the local copy.
"""

import argparse
import json
import sys
from pathlib import Path

from brbench import mmlu
from brbench.runner import DATA_DIR, ROOT, load_config, select_family


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "exp1.yaml")
    args = parser.parse_args()

    dataset = select_family(load_config(args.config), mmlu.FAMILY)["task"]["dataset"]
    path = mmlu.fetch(dataset, DATA_DIR)
    print(f"{dataset['repo']}@{dataset['revision']} {dataset['file']} -> {path.relative_to(ROOT)} (SHA-256 checked)")
    report = mmlu.load(dataset, DATA_DIR)[1]
    (path.parent / "filter_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"rows {report['rows']}, kept {report['kept']} {report['by_split']}, subjects {report['subjects']}")
    print("dropped (each row counts against the first filter it fails):")
    for name, count in report["dropped"].items():
        print(f"  {name:<20}{count:>6}")
    kept, rows = report["kept_by_subject"], report["rows_by_subject"]
    thin = {s: f"{kept.get(s, 0)}/{n}" for s, n in rows.items() if kept.get(s, 0) < 0.6 * n}
    if thin:
        print(f"subjects with under 60% of rows kept: {thin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
