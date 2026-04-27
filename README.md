# Selected Topics in Computer Science — Full Project

> Mansoura University · Faculty of Computer & Information Sciences · 4-IS · 2026
>
> Course: **Selected Topics in Computer Science**
>
> Sections covered: Python intro (Py-Slides 1/2, Python 3 students), Intro to AI, SEC4 (file handling), SEC5 (ML review), SEC6 (data distribution & matplotlib), SEC7 (linear regression), SEC8 (classification & prediction), Ensemble Learning.

This repository is one self-contained Python project that fulfils every lab task assigned in the course:

| # | Task | What it does |
|---|------|--------------|
| 1 | Grades program | Asks the student for `n` subjects + grades, prints average + verbal grade (Excellent / Very Good / Good / Pass / Fail), best subject, worst subject. |
| 2 | File handling (4 codes) | Reads the same dataset from CSV, whitespace-delimited TXT, Excel `.xlsx`, and SQLite — each via a different pandas import path from SEC4. |
| 3 | Database connection | Connects Python to a real **MySQL** server and (as a fallback) **SQLite**, with a single shared public API. |
| 4 | Clean dataset + ML pipeline | Cleans the **UCI Student Performance** dataset, then runs visualization, polynomial regression of degrees 1-4, classification with Logistic Regression / KNN / Decision Tree / Random Forest, confusion-matrix tutorial, and a final markdown "goal-detection" report. |

---

## Table of contents

* [`tools/make_sample_data.py`](tools/make_sample_data.py) — generates `data/students_grades.{csv,txt,xlsx,db}` and downloads `data/student_performance.csv` from UCI.
* **Task 1** — [`task1_grades/grades_program.py`](task1_grades/grades_program.py)
* **Task 2 — File handling**
  * [`task2_file_handling/read_csv.py`](task2_file_handling/read_csv.py)
  * [`task2_file_handling/read_txt.py`](task2_file_handling/read_txt.py)
  * [`task2_file_handling/read_excel.py`](task2_file_handling/read_excel.py)
  * [`task2_file_handling/read_sql.py`](task2_file_handling/read_sql.py)
* **Task 3 — Database connection**
  * [`task3_database/mysql_connect.py`](task3_database/mysql_connect.py)
  * [`task3_database/sqlite_connect.py`](task3_database/sqlite_connect.py)
* **Task 4 — Clean dataset + ML pipeline**
  * [`task4_ml_pipeline/01_clean_dataset.py`](task4_ml_pipeline/01_clean_dataset.py)
  * [`task4_ml_pipeline/02_visualization.py`](task4_ml_pipeline/02_visualization.py)
  * [`task4_ml_pipeline/03_linear_regression_degrees.py`](task4_ml_pipeline/03_linear_regression_degrees.py)
  * [`task4_ml_pipeline/04_classification_models.py`](task4_ml_pipeline/04_classification_models.py)
  * [`task4_ml_pipeline/05_confusion_matrix.py`](task4_ml_pipeline/05_confusion_matrix.py)
  * [`task4_ml_pipeline/06_goal_detection_report.py`](task4_ml_pipeline/06_goal_detection_report.py)

Outputs land under [`outputs/plots/`](outputs/plots) and [`outputs/06_goal_report.md`](outputs/06_goal_report.md).

---

## Install

Requires **Python 3.11 or 3.12**.

### Linux / macOS

```bash
git clone https://github.com/0xN0RMXL/Selected-Topics-CS.git
cd Selected-Topics-CS
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
git clone https://github.com/0xN0RMXL/Selected-Topics-CS.git
cd Selected-Topics-CS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If you want the MySQL backend for Task 3, also install MySQL Server 8 from <https://dev.mysql.com/downloads/installer/>. Otherwise you can stay with the SQLite fallback (zero config).

---

## Run everything in order

```bash
# 0) Build the sample data files + download the UCI dataset
python tools/make_sample_data.py

# 1) Grades program (interactive)
python task1_grades/grades_program.py
# or non-interactive demo:
python task1_grades/grades_program.py --demo

# 2) File handling — 4 codes
python task2_file_handling/read_csv.py
python task2_file_handling/read_txt.py
python task2_file_handling/read_excel.py
python task2_file_handling/read_sql.py

# 3) Database connection
python task3_database/sqlite_connect.py     # zero config, works out of the box
python task3_database/mysql_connect.py      # needs MySQL + .env (see below)

# 4) ML pipeline (run in this order)
python task4_ml_pipeline/01_clean_dataset.py
python task4_ml_pipeline/02_visualization.py
python task4_ml_pipeline/03_linear_regression_degrees.py
python task4_ml_pipeline/04_classification_models.py
python task4_ml_pipeline/05_confusion_matrix.py
python task4_ml_pipeline/06_goal_detection_report.py
```

---

## Setting up MySQL (Task 3, optional)

1. Start MySQL Server, then in MySQL Workbench (or the `mysql` CLI) run:

   ```sql
   CREATE DATABASE selected_topics;
   CREATE USER 'devin_user'@'localhost' IDENTIFIED BY 'StrongPassHere!';
   GRANT ALL ON selected_topics.* TO 'devin_user'@'localhost';
   FLUSH PRIVILEGES;
   ```

2. Copy `.env.example` to `.env` and fill in the same values:

   ```dotenv
   DB_HOST=127.0.0.1
   DB_PORT=3306
   DB_USER=devin_user
   DB_PASSWORD=StrongPassHere!
   DB_NAME=selected_topics
   ```

3. Run `python task3_database/mysql_connect.py`. The script auto-creates the `grades` table, seeds it from `data/students_grades.csv`, and prints sample queries.

`.env` is git-ignored. Never commit real credentials.

---

## Expected outputs

After running everything you will have:

* `data/student_performance_clean.csv` — cleaned dataset.
* `outputs/plots/02_*.png` — histogram, boxplot, bar, pie, scatter, heatmap, pairplot.
* `outputs/plots/03_polyfit_degrees.png` — polynomial fits of degree 1..4 overlaid on the G1 vs G3 scatter.
* `outputs/plots/04_confusion_matrices.png` — 2x2 grid of confusion matrices for Logistic / KNN / Decision Tree / Random Forest.
* `outputs/plots/04_decision_tree.png` — full visual decision tree.
* `outputs/plots/05_confusion_matrix_explained.png` — annotated CM with manually-computed accuracy/precision/recall/F1.
* `outputs/06_goal_report.md` — the final markdown report answering "which ML goal applies?".
* `outputs/metrics.json` — machine-readable metrics emitted by 01/03/04 and consumed by 06.

These are the artifacts you submit to your professor.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'pandas'` | The venv is not active. Re-run `source .venv/bin/activate` (Linux) or `.\.venv\Scripts\Activate.ps1` (Windows). |
| `mysql.connector.errors.ProgrammingError: 1045 (28000): Access denied` | Wrong user/password in `.env`, or the user lacks privileges. Re-run the `GRANT` statement. |
| `urllib.error.URLError` while downloading the UCI dataset | No internet — the script auto-falls-back to a synthetic dataset with the same schema. You can also drop a real `student-mat.csv` into `data/student_performance.csv` manually. |
| Plots open in a window then disappear | They are also saved to `outputs/plots/*.png`. We never rely on `plt.show()` for the deliverables. |
| Decision tree image too small | Increase `figsize=(20, 12)` in `04_classification_models.py`. |

---

## License & attribution

Dataset: [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, 2008).

Course slides © Aalaa Galal, Information Systems Department, Mansoura University, 2026.

Code: free to reuse for educational purposes.
