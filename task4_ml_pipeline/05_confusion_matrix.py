"""
Course task 4.5 — Confusion-matrix tutorial.

Re-fits Random Forest on the pass/fail target, then:
    1. Prints the raw confusion matrix.
    2. Manually extracts TP / FP / TN / FN.
    3. Computes accuracy / precision / recall / F1 by hand (no sklearn metrics).
    4. Saves a labelled heatmap to outputs/plots/05_confusion_matrix_explained.png.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "student_performance.csv"
PLOTS = ROOT / "outputs" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

FEATURES = ["G1", "G2", "studytime", "failures", "absences"]
RANDOM_STATE = 42


def main() -> None:
    t0 = time.time()
    print("=== 05_confusion_matrix ===")
    df = pd.read_csv(RAW)
    df["passed"] = (df["G3"] >= 10).astype(int)
    X = df[FEATURES].to_numpy()
    y = df["passed"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print("\nRaw confusion matrix:")
    print(pd.DataFrame(
        cm,
        index=["actual fail", "actual pass"],
        columns=["pred fail", "pred pass"],
    ))

    tn, fp, fn, tp = cm.ravel()
    print("\nManual extraction:")
    print(f"  TP (true pass)   = {tp}   # correctly predicted pass")
    print(f"  TN (true fail)   = {tn}   # correctly predicted fail")
    print(f"  FP (false pass)  = {fp}   # predicted pass but actually fail")
    print(f"  FN (false fail)  = {fn}   # predicted fail but actually pass")

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    print("\nManual metrics (NOT using sklearn):")
    print(f"  accuracy  = (TP+TN)/(TP+TN+FP+FN) = {accuracy:.3f}")
    print(f"  precision = TP/(TP+FP)            = {precision:.3f}")
    print(f"  recall    = TP/(TP+FN)            = {recall:.3f}")
    print(f"  F1        = 2PR/(P+R)             = {f1:.3f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["pred fail", "pred pass"],
                yticklabels=["actual fail", "actual pass"], ax=ax)
    ax.set_title(f"Confusion matrix — Random Forest\nacc={accuracy:.3f}  prec={precision:.3f}  rec={recall:.3f}  F1={f1:.3f}")
    out = PLOTS / "05_confusion_matrix_explained.png"
    fig.savefig(out, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"\n  saved -> {out}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
