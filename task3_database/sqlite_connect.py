"""
Course task 3 — Database connection (SQLite fallback).

Public API mirrors task3_database/mysql_connect.py so callers can swap backends
without code changes:

    get_connection() -> sqlite3.Connection
    init_schema(conn) -> None
    seed_from_csv(conn, csv_path) -> int
    fetch_grades(limit: int = 10) -> pd.DataFrame
    top_students_per_subject(conn) -> pd.DataFrame

Run:
    python task3_database/sqlite_connect.py
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "students_grades.db"
CSV_PATH = ROOT / "data" / "students_grades.csv"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_schema(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    try:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS grades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                subject TEXT NOT NULL,
                grade REAL NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        cur.close()


def seed_from_csv(conn: sqlite3.Connection, csv_path: Path = CSV_PATH) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {csv_path}).")

    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM grades")
        existing = cur.fetchone()[0]
        if existing > 0:
            print(f"  [skip] grades table already has {existing} rows")
            return 0

        df = pd.read_csv(csv_path)
        rows = df[["Name", "Subject", "Grade"]].itertuples(index=False, name=None)
        cur.executemany("INSERT INTO grades(name, subject, grade) VALUES (?, ?, ?)", rows)
        conn.commit()
        return cur.rowcount
    finally:
        cur.close()


def fetch_grades(limit: int = 10) -> pd.DataFrame:
    conn = get_connection()
    try:
        return pd.read_sql_query(f"SELECT * FROM grades LIMIT {int(limit)}", conn)
    finally:
        conn.close()


def top_students_per_subject(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT subject, name, grade
        FROM (
            SELECT subject, name, grade,
                   ROW_NUMBER() OVER (PARTITION BY subject ORDER BY grade DESC) AS rn
            FROM grades
        ) WHERE rn <= 3
        ORDER BY subject, grade DESC
        """,
        conn,
    )


def main() -> None:
    t0 = time.time()
    print("=== sqlite_connect ===")
    print(f"  using {DB_PATH}")
    conn = get_connection()
    try:
        init_schema(conn)
        inserted = seed_from_csv(conn)
        if inserted:
            print(f"  inserted {inserted} rows")

        print("\nFirst 10 rows:")
        print(fetch_grades(10))

        print("\nMean grade per subject:")
        print(pd.read_sql_query(
            "SELECT subject, ROUND(AVG(grade), 2) AS mean_grade FROM grades GROUP BY subject ORDER BY mean_grade DESC",
            conn,
        ))

        print("\nTop 3 students per subject:")
        print(top_students_per_subject(conn))
    finally:
        conn.close()
    print(f"=== done in {time.time() - t0:.2f} s ===")


if __name__ == "__main__":
    main()
