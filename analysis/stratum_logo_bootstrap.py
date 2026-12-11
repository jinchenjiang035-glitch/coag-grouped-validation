"""Cluster-bootstrap stratum R² for Edwards one-hot LOGO (Methods section 3.5).

Resamples fingerprints, uses stored predictions, and does not refit.
B = 10,000, seed 42 independently for each stratum, percentile 2.5/97.5,
variance threshold 1e-12.

Default input is the frozen derived table
``tables/si_edwards_logo_oof_stratum.csv`` (group id, observed settled
turbidity, stored LOGO prediction, number of coagulant codes). That file is
not the NECSD workbook. ``--from-parquet`` rebuilds it from
``outputs/processed/edwards_clean.parquet`` and
``outputs/processed/edwards_logo_oof_onehot.parquet``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import PROCESSED_DIR, RANDOM_STATE, TABLES_DIR  # noqa: E402

FROZEN = TABLES_DIR / "si_edwards_logo_oof_stratum.csv"
OUT = TABLES_DIR / "si_edwards_logo_stratum_bootstrap.csv"
B = 10_000
VAR_MIN = 1e-12


def _from_parquet() -> pd.DataFrame:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    oof = pd.read_parquet(PROCESSED_DIR / "edwards_logo_oof_onehot.parquet")
    y = ed["settled_turbidity_ntu"].to_numpy(dtype=float)
    y_oof = oof["settled_turbidity_ntu"].to_numpy(dtype=float)
    if not np.allclose(y_oof, y):
        raise SystemExit("LOGO cache is not aligned with edwards_clean.parquet")
    n_coag = ed.groupby("water_group_id")["coagulant_code"].nunique()
    return pd.DataFrame(
        {
            "water_group_id": ed["water_group_id"].to_numpy(),
            "settled_turbidity_ntu": y,
            "y_logo": oof["y_logo"].to_numpy(dtype=float),
            "n_coagulant_codes": ed["water_group_id"].map(n_coag).to_numpy(dtype=int),
        }
    )


def _ci(g: np.ndarray, y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    keys = pd.unique(g[mask])
    g_m = g[mask]
    yy, pp = y[mask], pred[mask]
    idx = {k: np.flatnonzero(g_m == k) for k in keys}
    rng = np.random.default_rng(RANDOM_STATE)
    boots: list[float] = []
    for _ in range(B):
        ii = np.concatenate([idx[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        if len(yy[ii]) >= 2 and np.var(yy[ii]) > VAR_MIN:
            boots.append(float(r2_score(yy[ii], pp[ii])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n_groups": int(len(keys)),
        "n_jars": int(mask.sum()),
        "r2": float(r2_score(yy, pp)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(len(boots)),
        "B": B,
        "seed": RANDOM_STATE,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-parquet",
        action="store_true",
        help="Rebuild the frozen prediction table from outputs/processed parquet files.",
    )
    args = parser.parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    if args.from_parquet or not FROZEN.exists():
        frame = _from_parquet()
        frame.to_csv(FROZEN, index=False)
    else:
        frame = pd.read_csv(FROZEN)
    g = frame["water_group_id"].to_numpy()
    y = frame["settled_turbidity_ntu"].to_numpy(dtype=float)
    pred = frame["y_logo"].to_numpy(dtype=float)
    multi = frame["n_coagulant_codes"].to_numpy(dtype=int) > 1
    rows = []
    for name, mask in (
        ("All fingerprints", np.ones(len(frame), dtype=bool)),
        ("Single-coagulant fingerprints", ~multi),
        ("Multi-coagulant fingerprints", multi),
    ):
        row = {"stratum": name, **_ci(g, y, pred, mask)}
        rows.append(row)
        print(
            f"{name}: R2={row['r2']:.4f} CI=[{row['ci_low']:.4f}, {row['ci_high']:.4f}] "
            f"groups={row['n_groups']} jars={row['n_jars']} boots={row['n_boot']}"
        )
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {FROZEN.name} and {OUT.name}")


if __name__ == "__main__":
    main()
