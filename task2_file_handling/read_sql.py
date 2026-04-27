"""
Course task 2 — File handling: read from a SQLite database with sqlite3 +
pandas.read_sql_query("SELECT * FROM grades", conn).

Run:
    python task2_file_handling/read_sql.py
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "students_grades.db"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("=== read_sql ===")
    if not DB.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {DB}).")

    with sqlite3.connect(DB) as conn:
        df = pd.read_sql_query("SELECT * FROM grades", conn)
    print(f"  loaded {DB} -> {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nTop 3 students per subject:")
    top3 = (
        df.sort_values(["subject", "grade"], ascending=[True, False])
        .groupby("subject")
        .head(3)
        .reset_index(drop=True)
    )
    print(top3)

    means = df.groupby("subject")["grade"].mean().sort_values(ascending=False)
    print("\nMean grade per subject:")
    print(means.round(2))

    fig, ax = plt.subplots(figsize=(8, 5))
    means.plot(kind="bar", ax=ax, color="#8172B2")
    ax.set_title("Task 2 (SQL) — Mean grade per subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Mean grade")
    ax.tick_params(axis="x", rotation=30)
    out = PLOTS / "task2_sql.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved plot -> {out}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
