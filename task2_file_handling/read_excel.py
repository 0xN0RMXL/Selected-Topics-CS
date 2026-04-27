"""
Course task 2 — File handling: read an Excel workbook with
pandas.read_excel(..., sheet_name='Grades', engine='openpyxl').

Run:
    python task2_file_handling/read_excel.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "data" / "students_grades.xlsx"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("=== read_excel ===")
    if not XLSX.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {XLSX}).")

    df = pd.read_excel(XLSX, sheet_name="Grades", engine="openpyxl")
    print(f"  loaded {XLSX} -> {df.shape}")

    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\ndescribe(include='all'):")
    print(df.describe(include="all"))

    means = df.groupby("Subject")["Grade"].mean().sort_values(ascending=False)
    print("\nMean grade per subject:")
    print(means.round(2))

    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax, color="#C44E52")
    ax.set_title("Task 2 (Excel) — Mean grade per subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Mean grade")
    ax.tick_params(axis="x", rotation=30)
    out = PLOTS / "task2_excel.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved plot -> {out}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
