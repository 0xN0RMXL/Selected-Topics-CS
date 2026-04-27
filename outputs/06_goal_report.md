# Goal Detection Report — Student Performance Dataset
This report is generated automatically from `outputs/metrics.json` by `task4_ml_pipeline/06_goal_detection_report.py`. It answers the course question: *given this dataset, which ML goal applies — prediction, classification, decision tree, KNN, or clustering?*

## Summary table

| Goal | Suitable? | Why | Best model in our experiments |
|------|-----------|-----|-------------------------------|
| Regression / Prediction (predict numeric G3) | Yes | G3 is continuous numeric (0..20) | Polynomial deg-1 (test R²=0.699) |
| Classification (pass/fail from G3 ≥ 10) | Yes | Derived binary label is balanced and clinically useful | KNN (k=15) (F1=0.935) |
| Decision Tree | Yes / partial | Explainable, handles mixed feature types, max_depth=5 keeps it readable | DecisionTreeClassifier max_depth=5 (F1=0.932) |
| KNN | Yes (after scaling) | Small dataset (~395 rows), low dimensionality, instance-based fits well | k = 15 (F1=0.935) |
| Clustering (K-Means) | Optional | No labels needed; useful for student-segmentation / EDA | k = 2 via elbow (not run by default) |

## Full classification leaderboard

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| KNN (k=15) | 0.911 | 0.926 | 0.943 | 0.935 | 0.944 |
| Decision Tree | 0.911 | 0.960 | 0.906 | 0.932 | 0.946 |
| Logistic Regression | 0.886 | 0.940 | 0.887 | 0.913 | 0.955 |
| Random Forest | 0.886 | 0.940 | 0.887 | 0.913 | 0.968 |

## Regression leaderboard (single-feature polynomials, G1 → G3)

| Degree | Train R² | Test R² | Test RMSE | Test MAE |
|--------|---------:|--------:|----------:|---------:|
| 1 | 0.627 | 0.699 | 2.482 | 1.855 |
| 4 | 0.628 | 0.699 | 2.483 | 1.867 |
| 2 | 0.627 | 0.699 | 2.485 | 1.859 |
| 3 | 0.628 | 0.696 | 2.497 | 1.866 |

## Recommendation

The Student Performance dataset supports **both regression and classification** goals. If the question is *what numeric grade will the student score?*, use the polynomial regression of degree **1** (test R² = 0.699). If the question is *will the student pass?*, use the **KNN (k=15)** classifier (F1 = 0.935, ROC-AUC = 0.944) — this is the leaderboard winner across this run; the report picks it dynamically so the recommendation tracks whichever model actually wins on your machine. The **Decision Tree** is the right choice when explainability matters more than peak accuracy. **KNN** (k = 15) is competitive on this small dataset once features are standardised, but it is slower at inference and sensitive to feature scale, so prefer it when interpretability is not required and the dataset stays small.
