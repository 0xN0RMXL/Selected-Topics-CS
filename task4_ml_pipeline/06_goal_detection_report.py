"""
Course task 4.6 — Final goal-detection report.

Reads outputs/metrics.json (populated by scripts 01, 03, and 04) and writes a
markdown report to outputs/06_goal_report.md answering the course question:

    "Detect which goal will be: prediction / classification / decision tree / KNN."
"""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "outputs" / "metrics.json"
REPORT_PATH = ROOT / "outputs" / "06_goal_report.md"


def fmt(x: float, n: int = 3) -> str:
    return f"{x:.{n}f}"


def main() -> None:
    t0 = time.time()
    print("=== 06_goal_detection_report ===")
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"{METRICS_PATH} is missing — run scripts 01, 03, 04 first."
        )

    metrics = json.loads(METRICS_PATH.read_text())
    reg = metrics.get("regression", {})
    cls = metrics.get("classification", {})

    best_deg = reg.get("best_degree", "?")
    best_r2 = reg.get("best_test_r2", float("nan"))

    leaderboard = cls.get("leaderboard", [])
    by_name = {row["name"]: row for row in leaderboard}
    dt = by_name.get("Decision Tree", {})
    knn_row = next((r for r in leaderboard if r["name"].startswith("KNN")), {})

    best_k = cls.get("best_knn_k", "?")

    # Pick the actual best classifier from the leaderboard. The leaderboard is
    # sorted by F1 descending in 04_classification_models.py, so leaderboard[0]
    # is always the winner. Falls back to an empty dict if the leaderboard is
    # missing entirely.
    best_clf = leaderboard[0] if leaderboard else {}
    best_clf_name = best_clf.get("name", "?")
    best_clf_f1 = best_clf.get("f1", float("nan"))
    best_clf_auc = best_clf.get("roc_auc", float("nan"))

    rows = [
        ("Regression / Prediction (predict numeric G3)",
         "Yes",
         "G3 is continuous numeric (0..20)",
         f"Polynomial deg-{best_deg} (test R²={fmt(best_r2)})"),
        ("Classification (pass/fail from G3 ≥ 10)",
         "Yes",
         "Derived binary label is balanced and clinically useful",
         f"{best_clf_name} (F1={fmt(best_clf_f1)})"),
        ("Decision Tree",
         "Yes / partial",
         "Explainable, handles mixed feature types, max_depth=5 keeps it readable",
         f"DecisionTreeClassifier max_depth=5 (F1={fmt(dt.get('f1', float('nan')))})"),
        ("KNN",
         "Yes (after scaling)",
         "Small dataset (~395 rows), low dimensionality, instance-based fits well",
         f"k = {best_k} (F1={fmt(knn_row.get('f1', float('nan')))})"),
        ("Clustering (K-Means)",
         "Optional",
         "No labels needed; useful for student-segmentation / EDA",
         "k = 2 via elbow (not run by default)"),
    ]

    md: list[str] = []
    md.append("# Goal Detection Report — Student Performance Dataset\n")
    md.append("This report is generated automatically from `outputs/metrics.json` by ")
    md.append("`task4_ml_pipeline/06_goal_detection_report.py`. It answers the course ")
    md.append("question: *given this dataset, which ML goal applies — prediction, ")
    md.append("classification, decision tree, KNN, or clustering?*\n\n")

    md.append("## Summary table\n\n")
    md.append("| Goal | Suitable? | Why | Best model in our experiments |\n")
    md.append("|------|-----------|-----|-------------------------------|\n")
    for goal, ok, why, best in rows:
        md.append(f"| {goal} | {ok} | {why} | {best} |\n")

    md.append("\n## Full classification leaderboard\n\n")
    if leaderboard:
        md.append("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |\n")
        md.append("|-------|----------|-----------|--------|----|---------|\n")
        for r in leaderboard:
            md.append(
                f"| {r['name']} | {fmt(r['accuracy'])} | {fmt(r['precision'])} | "
                f"{fmt(r['recall'])} | {fmt(r['f1'])} | {fmt(r['roc_auc'])} |\n"
            )

    md.append("\n## Regression leaderboard (single-feature polynomials, G1 → G3)\n\n")
    sf = reg.get("single_feature_leaderboard", [])
    if sf:
        md.append("| Degree | Train R² | Test R² | Test RMSE | Test MAE |\n")
        md.append("|--------|---------:|--------:|----------:|---------:|\n")
        for r in sf:
            md.append(
                f"| {r['degree']} | {fmt(r['train_r2'])} | {fmt(r['test_r2'])} | "
                f"{fmt(r['test_rmse'])} | {fmt(r['test_mae'])} |\n"
            )

    md.append("\n## Recommendation\n\n")
    md.append(
        "The Student Performance dataset supports **both regression and classification** goals. "
        "If the question is *what numeric grade will the student score?*, use the polynomial "
        f"regression of degree **{best_deg}** (test R² = {fmt(best_r2)}). If the question is "
        f"*will the student pass?*, use the **{best_clf_name}** classifier "
        f"(F1 = {fmt(best_clf_f1)}, ROC-AUC = {fmt(best_clf_auc)}) — "
        "this is the leaderboard winner across this run; the report picks it dynamically so the "
        "recommendation tracks whichever model actually wins on your machine. "
        "The **Decision Tree** is the right choice when explainability matters more than peak accuracy. "
        "**KNN** (k = "
        f"{best_k}) is competitive on this small dataset once features are standardised, "
        "but it is slower at inference and sensitive to feature scale, so prefer it when interpretability "
        "is not required and the dataset stays small.\n"
    )

    REPORT_PATH.write_text("".join(md))
    print(f"  wrote {REPORT_PATH}")
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
