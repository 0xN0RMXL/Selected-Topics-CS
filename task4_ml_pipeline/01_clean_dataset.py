"""
Course task 4.1 — Data cleaning on the UCI Student Performance dataset.

Steps:
    1. Load data/student_performance.csv
    2. Show shape, dtypes, head, describe, missing-value count
    3. Fill missing values (median for numeric, mode for categorical)
    4. Drop duplicates
    5. Flag outliers in G3 with the IQR rule
    6. Encode categoricals (ordinal where natural, one-hot otherwise)
    7. Save cleaned dataframe to data/student_performance_clean.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "student_performance.csv"
CLEAN = ROOT / "data" / "student_performance_clean.csv"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)
np.random.seed(42)


def main() -> None:
    t0 = time.time()
    print("=== 01_clean_dataset ===")
    if not RAW.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {RAW}).")

    df = pd.read_csv(RAW)
    print(f"  loaded {RAW} -> {df.shape}")

    print("\n[2] dtypes:")
    print(df.dtypes)
    print("\n[2] head():")
    print(df.head())
    print("\n[2] describe():")
    print(df.describe(include="all").T.head(20))
    print("\n[2] missing values per column:")
    print(df.isna().sum())

    # Step 3 — handle missing values (demo even when none).
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categ_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categ_cols:
        mode = df[col].mode()
        if not mode.empty:
            df[col] = df[col].fillna(mode.iloc[0])
    print("\n[3] missing values after imputation:")
    print(df.isna().sum().sum(), "total NaNs remaining")

    # Step 4 — drop duplicates.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\n[4] dropped {before - len(df)} duplicate rows ({len(df)} remain)")

    # Step 5 — IQR outlier flag for G3.
    q1, q3 = df["G3"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["is_outlier"] = ((df["G3"] < lo) | (df["G3"] > hi)).astype(int)
    print(f"\n[5] G3 IQR=[{lo:.2f}, {hi:.2f}] -> {df['is_outlier'].sum()} outliers flagged")

    # Step 6 — encoding.
    # studytime is already ordinal (1..4), keep as int.
    df["studytime"] = df["studytime"].astype(int)
    one_hot_cols = [c for c in categ_cols if c in df.columns]
    df_encoded = pd.get_dummies(df, columns=list(one_hot_cols), drop_first=True)
    # Cast bool dummies to int so it survives a CSV round-trip cleanly.
    bool_cols = df_encoded.select_dtypes(include="bool").columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)
    print(f"\n[6] one-hot encoded {len(one_hot_cols)} categorical columns "
          f"-> final shape {df_encoded.shape}")

    # Step 7 — save.
    df_encoded.to_csv(CLEAN, index=False)
    print(f"\n[7] saved cleaned dataset -> {CLEAN}")

    # Persist a small metrics snapshot for the goal-detection report later.
    metrics_path = OUTPUTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["clean"] = {
        "rows_after_clean": int(len(df_encoded)),
        "n_outliers_g3": int(df["is_outlier"].sum()),
        "n_features_after_encoding": int(df_encoded.shape[1]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  wrote {metrics_path}")

    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
