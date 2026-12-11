"""Orchestrate every reported Edwards / NAIADES / replica output (seed 42).

Usage (from the paper_coag_open directory, after placing raw data as in README):

    python analysis/run_all.py

Optional: SKIP_REPLICA_LOGO=1 reuses table_replica_logo_by_sheet.csv.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(__file__).resolve().parent
PYTHON = sys.executable
ENV = os.environ.copy()
ENV.setdefault("MPLBACKEND", "Agg")


def _run(script: str) -> None:
    path = ANALYSIS / script
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([PYTHON, str(path)], cwd=str(ROOT), env=ENV, check=True)


def main() -> None:
    _run("run_pipeline.py")
    _run("edwards_logo_alt_learners.py")
    _run("si_edwards_replicate_noise_rf.py")
    _run("si_edwards_rounding_missingness.py")
    _run("review_sensitivity.py")
    _run("review_round2.py")
    _run("stratum_logo_bootstrap.py")
    _run("refresh_manuscript_figures.py")
    print("\nAll reported pipeline scripts finished.", flush=True)


if __name__ == "__main__":
    main()
