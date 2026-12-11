"""Verify frozen Table 3 / JSON numbers; LOGO unseen-code coverage; replica duplicates.

No model retraining. Seed is unused except replica jitter elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    OUTPUT_ROOT,
    PROCESSED_DIR,
    TABLES_DIR,
)

SUMMARY = OUTPUT_ROOT / "analysis_summary.json"
VERIFY_LOG = OUTPUT_ROOT / "revision_verification.json"


def _group_id(df: pd.DataFrame) -> pd.Series:
    parts = [
        df[c].round(EDWARDS_SOURCE_WATER_ROUND[c]).astype(str)
        for c in EDWARDS_SOURCE_WATER_COLS
    ]
    return parts[0].str.cat(parts[1:], sep="|")


def verify_primary_metrics() -> dict:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    t3 = pd.read_csv(TABLES_DIR / "table3_edwards_cv_metrics.csv")
    primary = t3[
        (t3["cv_protocol"] == "leave_one_source_water_6col")
        & (t3["model"] == "RandomForest")
        & (t3["encoding"] == "onehot_in_fold")
    ].iloc[0]
    cv = summary["task1"]["primary_cv_rf"]
    boot = cv["logo_error_distribution"]["cluster_bootstrap"]["pooled_r2"]
    checks = {
        "table3_rmse": float(primary["rmse"]),
        "table3_mae": float(primary["mae"]),
        "table3_r2": float(primary["r2"]),
        "json_rmse": float(cv["rmse"]),
        "json_r2": float(cv["r2"]),
        "json_ci_low": float(boot["ci_low"]),
        "json_ci_high": float(boot["ci_high"]),
        "rmse_matches_json": abs(float(primary["rmse"]) - float(cv["rmse"])) < 1e-12,
        "r2_matches_json": abs(float(primary["r2"]) - float(cv["r2"])) < 1e-12,
        "reported_rmse_7_17": round(float(primary["rmse"]), 2) == 7.17,
        "reported_r2_0_16": round(float(primary["r2"]), 2) == 0.16,
        "ci_includes_zero": boot["ci_low"] < 0 < boot["ci_high"],
    }
    return checks


def unseen_coagulant_codes() -> pd.DataFrame:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    groups = _group_id(ed).to_numpy()
    codes = ed["coagulant_code"].to_numpy()
    y = ed["settled_turbidity_ntu"].to_numpy(dtype=float)
    logo = LeaveOneGroupOut()
    rows = []
    n_jars_unseen = 0
    n_groups_unseen = 0
    for train_idx, test_idx in logo.split(y, y, groups):
        train_set = set(codes[train_idx].tolist())
        test_codes = codes[test_idx]
        unseen_mask = np.array([c not in train_set for c in test_codes])
        n_unseen = int(unseen_mask.sum())
        n_jars_unseen += n_unseen
        if n_unseen:
            n_groups_unseen += 1
        rows.append(
            {
                "water_group_id": str(groups[test_idx][0]),
                "n_jars": int(len(test_idx)),
                "n_jars_unseen_code": n_unseen,
                "test_codes": ",".join(str(int(c)) for c in sorted(set(test_codes))),
                "n_train_codes": len(train_set),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n_jars_unseen"] = n_jars_unseen
    out.attrs["n_groups_unseen"] = n_groups_unseen
    out.attrs["n_jars"] = int(len(ed))
    out.attrs["n_groups"] = int(pd.Series(groups).nunique())
    return out


def replica_duplicates() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "replica_clean.parquet")
    key_cols = [
        "turbidity_in",
        "conductivity_in",
        "ph_in",
        "temperature_in",
        "filtrationTime",
        "coagulantDosage",
        "clorineDosage",
    ]
    use = df[key_cols + ["scenario", "group"]].copy()
    use["sheet"] = use["group"].astype(str).str.split(".xlsx_", n=1).str[-1]
    use["_key"] = pd.util.hash_pandas_object(use[key_cols], index=False)
    n = len(use)
    n_dup_rows = int(use["_key"].duplicated(keep=False).sum())
    n_dup_extra = int(use["_key"].duplicated(keep="first").sum())
    key_nunique = use.groupby("_key").agg(
        n_sheet=("sheet", "nunique"), n_scen=("scenario", "nunique")
    )
    cross_sheet = int((key_nunique["n_sheet"] > 1).sum())
    cross_scen = int((key_nunique["n_scen"] > 1).sum())
    sheet_mae = pd.read_csv(TABLES_DIR / "table_replica_logo_by_sheet.csv")
    sheet_mae["constant"] = sheet_mae["test_dose_n_unique"] <= 1
    balanced = (
        sheet_mae.groupby("scenario")["mae"]
        .mean()
        .rename("unweighted_mean_sheet_mae")
        .reset_index()
    )
    summary = pd.DataFrame(
        [
            {"metric": "n_rows", "value": n},
            {"metric": "n_rows_in_exact_duplicate_keys", "value": n_dup_rows},
            {"metric": "n_extra_copies_beyond_first", "value": n_dup_extra},
            {"metric": "n_keys_shared_across_sheets", "value": int(cross_sheet)},
            {"metric": "n_keys_shared_across_scenarios", "value": int(cross_scen)},
        ]
    )
    balanced.to_csv(TABLES_DIR / "si_replica_sheet_balanced_mae.csv", index=False)
    return summary


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    checks = verify_primary_metrics()
    unseen = unseen_coagulant_codes()
    unseen.to_csv(TABLES_DIR / "si_edwards_logo_unseen_coagulant.csv", index=False)
    dup = replica_duplicates()
    dup.to_csv(TABLES_DIR / "si_replica_exact_duplicates.csv", index=False)
    payload = {
        "primary_metric_checks": checks,
        "unseen_coagulant": {
            "n_groups_with_any_unseen_code": unseen.attrs["n_groups_unseen"],
            "n_jars_with_unseen_code": unseen.attrs["n_jars_unseen"],
            "n_groups": unseen.attrs["n_groups"],
            "n_jars": unseen.attrs["n_jars"],
            "fraction_jars_unseen": unseen.attrs["n_jars_unseen"] / unseen.attrs["n_jars"],
        },
        "replica_duplicates": dup.set_index("metric")["value"].to_dict(),
        "table3_sha256": hashlib.sha256(
            (TABLES_DIR / "table3_edwards_cv_metrics.csv").read_bytes()
        ).hexdigest(),
        "summary_sha256": hashlib.sha256(SUMMARY.read_bytes()).hexdigest(),
    }
    VERIFY_LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
