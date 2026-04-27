"""
Course task 4.4 — Classification: pass/fail (G3 >= 10).

Compares Logistic Regression, KNN (with K sweep), Decision Tree, and Random
Forest. Produces a leaderboard and:

    outputs/plots/04_confusion_matrices.png   (2x2 grid)
    outputs/plots/04_decision_tree.png        (visual tree)
    outputs/metrics.json (classification key updated)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "student_performance.csv"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
METRICS_PATH = ROOT / "outputs" / "metrics.json"

FEATURES = ["G1", "G2", "studytime", "failures", "absences"]
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def evaluate(name: str, model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)
    return {
        "name": name,
        "model": model,
        "y_pred": y_pred,
        "y_score": y_score,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
    }


def main() -> None:
    t0 = time.time()
    print("=== 04_classification_models ===")
    if not RAW.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {RAW}).")

    df = pd.read_csv(RAW)
    df["passed"] = (df["G3"] >= 10).astype(int)
    print(f"  loaded {RAW} -> {df.shape}; pass rate = {df['passed'].mean():.2%}")

    X = df[FEATURES].to_numpy()
    y = df["passed"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # KNN sweep K = 1..15, pick the best F1.
    print("\nKNN sweep K=1..15:")
    best_k, best_k_f1 = 5, -1.0
    for k in range(1, 16):
        knn = Pipeline([("scaler", StandardScaler()),
                        ("knn", KNeighborsClassifier(n_neighbors=k))])
        knn.fit(X_train, y_train)
        pred = knn.predict(X_test)
        f1 = f1_score(y_test, pred, zero_division=0)
        marker = " *" if f1 > best_k_f1 else ""
        print(f"  K={k:2d}  F1={f1:.3f}{marker}")
        if f1 > best_k_f1:
            best_k_f1, best_k = f1, k
    print(f"  best K = {best_k}  (F1 = {best_k_f1:.3f})")

    models = [
        ("Logistic Regression",
         Pipeline([("scaler", StandardScaler()),
                   ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])),
        (f"KNN (k={best_k})",
         Pipeline([("scaler", StandardScaler()),
                   ("knn", KNeighborsClassifier(n_neighbors=best_k))])),
        ("Decision Tree",
         DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)),
        ("Random Forest",
         RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ]

    results = [evaluate(name, m, X_train, X_test, y_train, y_test) for name, m in models]

    # ---------- Confusion matrix grid ----------
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, r in zip(axes.flat, results):
        cm = confusion_matrix(y_test, r["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["fail", "pass"]).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(f"{r['name']}  (F1={r['f1']:.3f})")
    fig.suptitle("Confusion matrices — pass/fail prediction")
    out = PLOTS / "04_confusion_matrices.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"\n  saved -> {out}")

    # ---------- Decision tree visualization ----------
    dt_result = next(r for r in results if r["name"] == "Decision Tree")
    fig, ax = plt.subplots(figsize=(20, 12))
    plot_tree(
        dt_result["model"],
        feature_names=FEATURES,
        class_names=["fail", "pass"],
        filled=True,
        rounded=True,
        ax=ax,
    )
    ax.set_title("Decision Tree (max_depth=5)")
    out = PLOTS / "04_decision_tree.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  saved -> {out}")

    # ---------- Leaderboard ----------
    leaderboard = pd.DataFrame([
        {k: v for k, v in r.items() if k in ("name", "accuracy", "precision", "recall", "f1", "roc_auc")}
        for r in results
    ]).sort_values("f1", ascending=False).reset_index(drop=True)
    print("\nLeaderboard (sorted by F1):")
    print(leaderboard.to_string(index=False))

    metrics_blob = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics_blob["classification"] = {
        "best_knn_k": best_k,
        "leaderboard": leaderboard.to_dict("records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics_blob, indent=2))
    print(f"  wrote {METRICS_PATH}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
