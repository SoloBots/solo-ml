"""Saves run folders of Slurm jobs to MLflow, so that they can be deleted (see archive.py).

The job script calls this at the end of every job. Run it by hand to try again, or for runs
from before it existed. Exit code 0 means that every given folder is completely in MLflow.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from solo_ml_common.archive import archive


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path, nargs="+", help="<root>/runs/<task>/<run id>")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    # A server that is down must not hold the job (and its GPU) for long.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "3")
    results = []
    for run_dir in parser.parse_args().run_dir:
        try:
            results.append(archive(run_dir))
        except Exception as err:
            print(f"[solo-ml] NOT SAVED, keep {run_dir}: {err}")
            results.append(False)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
