"""
Course task 3 — Database connection (MySQL backend).

Reads connection params from .env (DB_HOST, DB_PORT, DB_USER, DB_PASSWORD,
DB_NAME). Provides the same public API as sqlite_connect.py:

    get_connection() -> mysql.connector.connection.MySQLConnection
    init_schema(conn) -> None
    seed_from_csv(conn, csv_path) -> int
    fetch_grades(limit: int = 10) -> pd.DataFrame
    top_students_per_subject(conn) -> pd.DataFrame

Run:
    python task3_database/mysql_connect.py

If your machine has no MySQL server available, use the SQLite fallback:
    python task3_database/sqlite_connect.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
CSV_PATH = ROOT / "data" / "students_grades.csv"


def _load_env() -> None:
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH)


def get_connection():
    """Open a MySQL connection using credentials from .env / environment."""
    import mysql.connector  # imported lazily so the module imports without a server

    _load_env()
    cfg = {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.getenv("DB_USER", "root"),
        "password": os.getenv("DB_PASSWORD", ""),
        "database": os.getenv("DB_NAME", "selected_topics"),
        "autocommit": False,
    }
    return mysql.connector.connect(**cfg)


def init_schema(conn) -> None:
    cur = conn.cursor()
    try:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS grades (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                subject VARCHAR(50) NOT NULL,
                grade FLOAT NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
        conn.commit()
    finally:
        cur.close()


def seed_from_csv(conn, csv_path: Path = CSV_PATH) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"Run tools/make_sample_data.py first (missing {csv_path}).")

    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM grades")
        (existing,) = cur.fetchone()
        if existing > 0:
            print(f"  [skip] grades table already has {existing} rows")
            return 0

        df = pd.read_csv(csv_path)
        rows = list(df[["Name", "Subject", "Grade"]].itertuples(index=False, name=None))
        cur.executemany(
            "INSERT INTO grades(name, subject, grade) VALUES (%s, %s, %s)", rows
        )
        conn.commit()
        return cur.rowcount
    finally:
        cur.close()


def fetch_grades(limit: int = 10) -> pd.DataFrame:
    conn = get_connection()
    try:
        return pd.read_sql(f"SELECT * FROM grades LIMIT {int(limit)}", conn)
    finally:
        conn.close()


def top_students_per_subject(conn) -> pd.DataFrame:
    # MySQL 8+ supports window functions; fall back to a self-join otherwise.
    return pd.read_sql(
        """
        SELECT subject, name, grade
        FROM (
            SELECT subject, name, grade,
                   ROW_NUMBER() OVER (PARTITION BY subject ORDER BY grade DESC) AS rn
            FROM grades
        ) ranked
        WHERE rn <= 3
        ORDER BY subject, grade DESC
        """,
        conn,
    )


def main() -> int:
    t0 = time.time()
    print("=== mysql_connect ===")
    try:
        conn = get_connection()
    except Exception as exc:
        print(f"  [error] could not connect to MySQL: {exc!r}")
        print("  -> Make sure MySQL is running and .env is filled in.")
        print("  -> Or use the offline fallback: python task3_database/sqlite_connect.py")
        return 1

    try:
        init_schema(conn)
        inserted = seed_from_csv(conn)
        if inserted:
            print(f"  inserted {inserted} rows")

        print("\nFirst 10 rows:")
        print(fetch_grades(10))

        print("\nMean grade per subject:")
        print(pd.read_sql(
            "SELECT subject, ROUND(AVG(grade), 2) AS mean_grade FROM grades GROUP BY subject ORDER BY mean_grade DESC",
            conn,
        ))

        print("\nTop 3 students per subject:")
        print(top_students_per_subject(conn))
    finally:
        conn.close()

    print(f"=== done in {time.time() - t0:.2f} s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
