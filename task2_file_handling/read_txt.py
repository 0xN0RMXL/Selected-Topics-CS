"""
Course task 2 — File handling: read a whitespace-delimited TXT
with pandas.read_table(..., sep=r"\\s+", header=None, names=[...]).

Run:
    python task2_file_handling/read_txt.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TXT = ROOT / "data" / "students_grades.txt"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("=== read_txt ===")
    if not TXT.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {TXT}).")

    # delim_whitespace=True is deprecated in newer pandas; use sep=r"\s+" instead.
    df = pd.read_table(
        TXT,
        sep=r"\s+",
        header=None,
        names=["ID", "Name", "Subject", "Grade"],
        engine="python",
    )
    print(f"  loaded {TXT} -> {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nSummary statistics:")
    print(df.describe(include="all"))

    means = df.groupby("Subject")["Grade"].mean().sort_values(ascending=False)
    print("\nMean grade per subject:")
    print(means.round(2))

    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax, color="#55A868")
    ax.set_title("Task 2 (TXT) — Mean grade per subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Mean grade")
    ax.tick_params(axis="x", rotation=30)
    out = PLOTS / "task2_txt.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved plot -> {out}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
