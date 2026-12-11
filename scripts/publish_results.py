"""Copy a finished run's report, metrics and figures into docs/results/<name>/ for version control.

    python scripts/publish_results.py artifacts/sim-20k
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

KEEP = [
    "report.md",
    "metrics.json",
    "dataset_summary.json",
    "results_summary.csv",
    "results_per_seed.csv",
    "recall_by_typology.csv",
    "recall_by_degree.csv",
]


def main(run_dir: str) -> None:
    run = Path(run_dir)
    dest = Path("docs/results") / run.name
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    for name in KEEP:
        if (run / name).exists():
            shutil.copy2(run / name, dest / name)
    for fig in (run / "figures").glob("*.png"):
        shutil.copy2(fig, dest / "figures" / fig.name)
    print(f"published {run} -> {dest}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "artifacts/sim-20k")
