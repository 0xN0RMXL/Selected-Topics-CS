"""
Generates the sample data files used by Tasks 2, 3, and 4.

Course task: Selected Topics in CS — supporting tool.
Run once before any other script:

    python tools/make_sample_data.py
"""
from __future__ import annotations

import io
import os
import random
import sqlite3
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

SUBJECTS = ["Math", "Physics", "AI", "Databases", "English", "Networks", "OS", "DataMining"]
FIRST_NAMES = [
    "Omar", "Sara", "Ahmed", "Mona", "Youssef", "Aya", "Hassan", "Lina",
    "Khaled", "Nour", "Tarek", "Salma", "Mahmoud", "Hana", "Adel", "Dina",
]
LAST_NAMES = ["Ali", "Hassan", "Ibrahim", "Mostafa", "Saleh", "Galal", "Fathy", "Said"]


def build_grades_dataframe(n_rows: int = 50, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    np.random.seed(seed)
    rows = []
    for sid in range(1, n_rows + 1):
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        subject = rng.choice(SUBJECTS)
        grade = round(float(np.clip(np.random.normal(loc=78, scale=12), 35, 100)), 2)
        rows.append({"ID": sid, "Name": name, "Subject": subject, "Grade": grade})
    return pd.DataFrame(rows)


def write_csv(df: pd.DataFrame) -> Path:
    p = DATA / "students_grades.csv"
    df.to_csv(p, index=False)
    return p


def write_txt_whitespace(df: pd.DataFrame) -> Path:
    """Whitespace-delimited, NO header, name-column has no spaces (so whitespace split works)."""
    p = DATA / "students_grades.txt"
    safe = df.copy()
    safe["Name"] = safe["Name"].str.replace(" ", "_", regex=False)
    safe.to_csv(p, sep=" ", header=False, index=False)
    return p


def write_xlsx(df: pd.DataFrame) -> Path:
    p = DATA / "students_grades.xlsx"
    df.to_excel(p, sheet_name="Grades", index=False, engine="openpyxl")
    return p


def write_sqlite(df: pd.DataFrame) -> Path:
    p = DATA / "students_grades.db"
    if p.exists():
        p.unlink()
    with sqlite3.connect(p) as conn:
        df.rename(columns={"ID": "id", "Name": "name", "Subject": "subject", "Grade": "grade"}).to_sql(
            "grades", conn, index=False, if_exists="replace"
        )
    return p


def download_student_performance() -> Path:
    """Download the UCI Student Performance dataset (student-mat.csv).

    Falls back to a synthetic dataset if there is no internet.
    """
    target = DATA / "student_performance.csv"
    if target.exists():
        print(f"  [skip] {target} already exists")
        return target

    url = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
    try:
        print(f"  downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
        outer = zipfile.ZipFile(io.BytesIO(data))
        # Outer zip contains another zip "student.zip"
        inner_name = next(n for n in outer.namelist() if n.endswith("student.zip"))
        inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
        with inner.open("student-mat.csv") as fh:
            df = pd.read_csv(fh, sep=";")
        df.to_csv(target, index=False)
        print(f"  saved real UCI dataset -> {target} ({len(df)} rows)")
        return target
    except Exception as exc:  # pragma: no cover
        print(f"  [warn] download failed ({exc!r}); generating synthetic fallback")

    # Synthetic fallback with the same key columns.
    rng = np.random.default_rng(42)
    n = 395
    df = pd.DataFrame({
        "school": rng.choice(["GP", "MS"], size=n, p=[0.88, 0.12]),
        "sex": rng.choice(["F", "M"], size=n),
        "age": rng.integers(15, 22, size=n),
        "address": rng.choice(["U", "R"], size=n, p=[0.78, 0.22]),
        "internet": rng.choice(["yes", "no"], size=n, p=[0.83, 0.17]),
        "romantic": rng.choice(["yes", "no"], size=n, p=[0.33, 0.67]),
        "studytime": rng.integers(1, 5, size=n),
        "failures": rng.choice([0, 1, 2, 3], size=n, p=[0.78, 0.12, 0.06, 0.04]),
        "absences": rng.integers(0, 30, size=n),
        "Walc": rng.integers(1, 6, size=n),
    })
    base = (
        4
        + 1.6 * df["studytime"]
        - 1.7 * df["failures"]
        - 0.05 * df["absences"]
        + rng.normal(0, 2.0, size=n)
        + np.where(df["internet"] == "yes", 0.7, 0)
    )
    df["G1"] = np.clip(np.round(base + rng.normal(0, 1.5, size=n)), 0, 20).astype(int)
    df["G2"] = np.clip(np.round(df["G1"] + rng.normal(0, 1.2, size=n)), 0, 20).astype(int)
    df["G3"] = np.clip(np.round(df["G2"] + rng.normal(0, 1.0, size=n)), 0, 20).astype(int)
    df.to_csv(target, index=False)
    print(f"  saved synthetic dataset -> {target} ({len(df)} rows)")
    return target


def main() -> None:
    t0 = time.time()
    print("=== make_sample_data ===")
    grades_df = build_grades_dataframe()
    print(f"  built grades dataframe: {grades_df.shape}")

    csv_path = write_csv(grades_df)
    print(f"  wrote {csv_path}")
    txt_path = write_txt_whitespace(grades_df)
    print(f"  wrote {txt_path}")
    xlsx_path = write_xlsx(grades_df)
    print(f"  wrote {xlsx_path}")
    db_path = write_sqlite(grades_df)
    print(f"  wrote {db_path}")

    download_student_performance()

    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    sys.exit(main() or 0)
