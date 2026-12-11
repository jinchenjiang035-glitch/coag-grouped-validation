"""Group-key rounding n_groups and Edwards dropped-row turbidity contrast."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    EDWARDS_RF_N_ESTIMATORS,
    EDWARDS_SOURCE_WATER_COLS,
    EDWARDS_SOURCE_WATER_ROUND,
    EDWARDS_XLS,
    PROCESSED_DIR,
    RANDOM_STATE,
    TABLES_DIR,
)

FEATURE_COLS = [
    "turbidity_ntu",
    "ph",
    "doc_mg_l",
    "toc_in_mg_l",
    "uv254_in",
    "alkalinity_mg_caco3",
    "dose_mmol_l",
    "settle_time_min",
    "coagulant_code",
]
IMPUTE_COLS = [
    "doc_mg_l",
    "toc_in_mg_l",
    "uv254_in",
    "alkalinity_mg_caco3",
    "settle_time_min",
]
PRIMARY_R2 = 0.27


def _water_group_id(ed: pd.DataFrame, prec: dict[str, int]) -> pd.Series:
    parts = [ed[c].round(prec[c]).astype(str) for c in EDWARDS_SOURCE_WATER_COLS]
    return parts[0].str.cat(parts[1:], sep="|")


def _logo_r2(ed: pd.DataFrame, groups: pd.Series) -> float:
    ed_model = ed.copy()
    for col in IMPUTE_COLS:
        ed_model[col] = ed_model[col].fillna(ed_model[col].median())
    X = ed_model[FEATURE_COLS].values
    y = ed_model["settled_turbidity_ntu"].values.astype(float)
    g = groups.astype(str).values
    y_pred = np.zeros_like(y)
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, g):
        model = RandomForestRegressor(
            n_estimators=EDWARDS_RF_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = model.predict(X[test_idx])
    return float(r2_score(y, y_pred))


def rounding_table(ed: pd.DataFrame) -> pd.DataFrame:
    g_primary = _water_group_id(ed, EDWARDS_SOURCE_WATER_ROUND)
    variants = [
        ("Primary (Table 3)", dict(EDWARDS_SOURCE_WATER_ROUND)),
        (
            "Turbidity to 1 decimal",
            {**EDWARDS_SOURCE_WATER_ROUND, "turbidity_ntu": 1},
        ),
        (
            "Turbidity to 3 decimals",
            {**EDWARDS_SOURCE_WATER_ROUND, "turbidity_ntu": 3},
        ),
    ]
    rows = []
    for name, prec in variants:
        g = _water_group_id(ed, prec)
        identical = bool((g == g_primary).all())
        if identical:
            r2 = PRIMARY_R2
            note = "same membership as primary"
        else:
            r2 = round(_logo_r2(ed, g), 2)
            note = "membership remapped; LOGO retrained"
        rows.append(
            {
                "rounding": name,
                "n_groups": int(g.nunique()),
                "n_jars": int(len(ed)),
                "identical_to_primary": identical,
                "logo_r2": r2,
                "note": note,
            }
        )
    return pd.DataFrame(rows)


def _read_using_toc() -> pd.DataFrame:
    try:
        raw = pd.read_excel(
            EDWARDS_XLS,
            sheet_name="Using TOC",
            header=None,
            skiprows=10,
            engine="xlrd",
        )
    except ImportError:
        import xlrd

        book = xlrd.open_workbook(EDWARDS_XLS)
        sheet = book.sheet_by_name("Using TOC")
        rows = [sheet.row_values(i) for i in range(sheet.nrows)]
        raw = pd.DataFrame(rows).iloc[10:]
    return raw.iloc[1:]


def dropped_contrast() -> pd.DataFrame | None:
    if not EDWARDS_XLS.is_file():
        return None
    raw = _read_using_toc()
    raw = raw.replace(["--", "", "NA", " "], None)
    df = pd.DataFrame(
        {
            "coagulant_code": pd.to_numeric(raw[2], errors="coerce"),
            "dose_mmol_l": pd.to_numeric(raw[15], errors="coerce"),
            "turbidity_ntu": pd.to_numeric(raw[11], errors="coerce"),
            "ph": pd.to_numeric(raw[12], errors="coerce"),
            "settled_turbidity_ntu": pd.to_numeric(raw[21], errors="coerce"),
        }
    )
    complete = df.dropna(
        subset=[
            "dose_mmol_l",
            "ph",
            "turbidity_ntu",
            "settled_turbidity_ntu",
            "coagulant_code",
        ]
    )
    dropped = df.loc[~df.index.isin(complete.index)]
    out = pd.DataFrame(
        {
            "subset": ["retained", "dropped"],
            "n": [int(len(complete)), int(len(dropped))],
            "median_inlet_turbidity_ntu": [
                float(complete["turbidity_ntu"].median()),
                float(dropped["turbidity_ntu"].median())
                if dropped["turbidity_ntu"].notna().any()
                else float("nan"),
            ],
            "n_with_inlet_turbidity": [
                int(complete["turbidity_ntu"].notna().sum()),
                int(dropped["turbidity_ntu"].notna().sum()),
            ],
        }
    )
    return out


def main() -> None:
    ed = pd.read_parquet(PROCESSED_DIR / "edwards_clean.parquet")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rnd = rounding_table(ed)
    rnd_path = TABLES_DIR / "si_edwards_rounding_groups.csv"
    rnd.to_csv(rnd_path, index=False)
    print(rnd.to_string(index=False))
    print("wrote", rnd_path)

    drop = dropped_contrast()
    if drop is None:
        print("Edwards XLS not found; skipped dropped-row contrast")
        return
    drop_path = TABLES_DIR / "si_edwards_dropped_rows.csv"
    drop.to_csv(drop_path, index=False)
    print(drop.to_string(index=False))
    print("wrote", drop_path)


if __name__ == "__main__":
    main()
