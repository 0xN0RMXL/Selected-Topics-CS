"""
Course task 2 — File handling: read a CSV with pandas.read_csv().

Run:
    python task2_file_handling/read_csv.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "students_grades.csv"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("=== read_csv ===")
    if not CSV.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {CSV}).")

    df = pd.read_csv(CSV)
    print(f"  loaded {CSV} -> {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDtypes:")
    print(df.dtypes)

    means = df.groupby("Subject")["Grade"].mean().sort_values(ascending=False)
    print("\nMean grade per subject:")
    print(means.round(2))

    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title("Task 2 (CSV) — Mean grade per subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Mean grade")
    ax.tick_params(axis="x", rotation=30)
    out = PLOTS / "task2_csv.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved plot -> {out}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
