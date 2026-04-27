"""
Course task 4.2 — Visualizations on the cleaned Student Performance dataset.

Produces:
    outputs/plots/02_hist_g3.png
    outputs/plots/02_box_g3_by_sex.png
    outputs/plots/02_bar_g3_by_studytime.png
    outputs/plots/02_pie_school.png
    outputs/plots/02_scatter_g1_vs_g3.png
    outputs/plots/02_corr_heatmap.png
    outputs/plots/02_pairplot.png
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "student_performance.csv"  # use the original (still has 'sex','school') for richer plots
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
np.random.seed(42)
sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, name: str) -> None:
    out = PLOTS / name
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved -> {out}")


def main() -> None:
    t0 = time.time()
    print("=== 02_visualization ===")
    if not RAW.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {RAW}).")

    df = pd.read_csv(RAW)
    print(f"  loaded {RAW} -> {df.shape}")

    # Histogram of G3.
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["G3"], bins=20, kde=True, ax=ax, color="#4C72B0")
    ax.set_title("Distribution of final grade G3")
    ax.set_xlabel("G3 (0..20)")
    ax.set_ylabel("Frequency")
    save(fig, "02_hist_g3.png")

    # Boxplot of G3 by sex.
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=df, x="sex", y="G3", ax=ax, palette="Set2", hue="sex", legend=False)
    ax.set_title("Final grade (G3) by sex")
    save(fig, "02_box_g3_by_sex.png")

    # Bar: mean G3 per studytime.
    fig, ax = plt.subplots(figsize=(7, 4))
    means = df.groupby("studytime")["G3"].mean()
    means.plot(kind="bar", ax=ax, color="#55A868")
    ax.set_title("Mean G3 by studytime (1=<2h … 4=>10h)")
    ax.set_xlabel("studytime")
    ax.set_ylabel("Mean G3")
    save(fig, "02_bar_g3_by_studytime.png")

    # Pie chart: school distribution.
    fig, ax = plt.subplots(figsize=(5, 5))
    counts = df["school"].value_counts()
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90,
           colors=sns.color_palette("Set2", n_colors=len(counts)))
    ax.set_title("Distribution of school")
    save(fig, "02_pie_school.png")

    # Scatter: G1 vs G3 colored by sex.
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="G1", y="G3", hue="sex", style="sex", ax=ax, palette="Set1", alpha=0.7)
    ax.set_title("G1 vs G3, coloured by sex")
    ax.legend(title="sex")
    save(fig, "02_scatter_g1_vs_g3.png")

    # Correlation heatmap on numeric columns.
    numeric = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                annot_kws={"size": 7})
    ax.set_title("Correlation heatmap (numeric columns)")
    save(fig, "02_corr_heatmap.png")

    # Pairplot.
    pp_cols = ["G1", "G2", "G3", "studytime", "absences"]
    grid = sns.pairplot(df[pp_cols + ["sex"]], hue="sex", palette="Set1", corner=True, diag_kind="kde")
    grid.figure.suptitle("Pairplot — G1, G2, G3, studytime, absences", y=1.01)
    out = PLOTS / "02_pairplot.png"
    grid.figure.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(grid.figure)
    print(f"  saved -> {out}")

    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
