"""
Course task 4.3 — Polynomial regression at degrees 1, 2, 3, 4.

Single-feature: predict G3 from G1 (so the four curves can be plotted).
Multi-feature: linear regression on [G1, G2, studytime, failures, absences].

Produces:
    outputs/plots/03_polyfit_degrees.png
    outputs/metrics.json (regression key updated)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "student_performance.csv"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
METRICS_PATH = ROOT / "outputs" / "metrics.json"

np.random.seed(42)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def main() -> None:
    t0 = time.time()
    print("=== 03_linear_regression_degrees ===")
    if not RAW.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {RAW}).")

    df = pd.read_csv(RAW)
    print(f"  loaded {RAW} -> {df.shape}")

    # ---------- Single-feature polynomial fits ----------
    x = df["G1"].to_numpy()
    y = df["G3"].to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_train, y_train, alpha=0.45, label="train")
    ax.scatter(x_test, y_test, alpha=0.7, marker="x", color="black", label="test")

    xs_line = np.linspace(x.min() - 1, x.max() + 1, 200)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    table_rows: list[dict] = []
    for deg, color in zip([1, 2, 3, 4], colors):
        coeffs = np.polyfit(x_train, y_train, deg)
        model = np.poly1d(coeffs)

        y_train_pred = model(x_train)
        y_test_pred = model(x_test)
        train_m = metrics(y_train, y_train_pred)
        test_m = metrics(y_test, y_test_pred)

        ax.plot(xs_line, model(xs_line), color=color, linewidth=2,
                label=f"deg {deg} (test R²={test_m['r2']:.3f})")

        print(f"\n  degree {deg}")
        print(f"    train: R²={train_m['r2']:.3f}  MSE={train_m['mse']:.3f}  "
              f"RMSE={train_m['rmse']:.3f}  MAE={train_m['mae']:.3f}")
        print(f"    test : R²={test_m['r2']:.3f}  MSE={test_m['mse']:.3f}  "
              f"RMSE={test_m['rmse']:.3f}  MAE={test_m['mae']:.3f}")

        table_rows.append({"degree": deg, "train_r2": train_m["r2"], "test_r2": test_m["r2"],
                           "test_mse": test_m["mse"], "test_rmse": test_m["rmse"],
                           "test_mae": test_m["mae"]})

    ax.set_title("Polynomial fits of degree 1..4 — G1 vs G3")
    ax.set_xlabel("G1 (first-period grade)")
    ax.set_ylabel("G3 (final grade)")
    ax.legend()
    out = PLOTS / "03_polyfit_degrees.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"\n  saved -> {out}")

    leaderboard = pd.DataFrame(table_rows).sort_values("test_r2", ascending=False)
    print("\nLeaderboard (single-feature polynomials, sorted by test R²):")
    print(leaderboard.to_string(index=False))

    # ---------- Multi-feature linear regression ----------
    feats = ["G1", "G2", "studytime", "failures", "absences"]
    Xm = df[feats].to_numpy()
    ym = df["G3"].to_numpy()
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.2, random_state=42)
    lr = LinearRegression().fit(Xm_tr, ym_tr)
    pred_tr = lr.predict(Xm_tr)
    pred_te = lr.predict(Xm_te)

    print("\nMultiple linear regression on [G1, G2, studytime, failures, absences]:")
    for f, c in zip(feats, lr.coef_):
        print(f"  coef {f:>10s} = {c:+.4f}")
    print(f"  intercept = {lr.intercept_:+.4f}")
    print(f"  train: {metrics(ym_tr, pred_tr)}")
    print(f"  test : {metrics(ym_te, pred_te)}")

    # ---------- Comment on overfitting ----------
    best = leaderboard.iloc[0]
    worst_gap = max(
        abs(r["train_r2"] - r["test_r2"]) for r in leaderboard.to_dict("records")
    )
    print(
        f"\nObservation: best generalisation comes from degree "
        f"{int(best['degree'])} (test R² = {best['test_r2']:.3f}). "
        f"Higher-degree polynomials curve more aggressively to fit training "
        f"points, but the train/test R² gap (max {worst_gap:.3f}) shows "
        f"diminishing returns and overfitting at deg ≥ 3."
    )

    # Persist metrics for the goal-detection report.
    metrics_blob = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics_blob["regression"] = {
        "single_feature_leaderboard": leaderboard.to_dict("records"),
        "best_degree": int(best["degree"]),
        "best_test_r2": float(best["test_r2"]),
        "multi_feature": {
            "features": feats,
            "intercept": float(lr.intercept_),
            "coef": {f: float(c) for f, c in zip(feats, lr.coef_)},
            **{f"test_{k}": v for k, v in metrics(ym_te, pred_te).items()},
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics_blob, indent=2))
    print(f"  wrote {METRICS_PATH}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
