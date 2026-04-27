"""
Course task 1 — Grades program (Section 3 lab task).

Asks the user how many subjects to enter, then for each subject the name and
grade out of 100. Computes the average, the Egyptian-university verbal grade
(Excellent / Very Good / Good / Pass / Fail), and the best & worst subjects
(supports ties).

Run interactively:
    python task1_grades/grades_program.py

Or with hard-coded sample data:
    python task1_grades/grades_program.py --demo
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Tuple

DEMO_SUBJECTS: List[Tuple[str, float]] = [
    ("Math", 92),
    ("Physics", 78),
    ("AI", 88),
    ("Databases", 95),
    ("English", 70),
]


def verbal_grade(avg: float) -> str:
    if avg >= 85:
        return "Excellent (امتياز)"
    if avg >= 75:
        return "Very Good (جيد جدًا)"
    if avg >= 65:
        return "Good (جيد)"
    if avg >= 50:
        return "Pass (مقبول)"
    return "Fail (راسب)"


def _read_int(prompt: str, *, min_value: int = 0) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print("  please enter an integer.")
            continue
        if value < min_value:
            print(f"  please enter an integer >= {min_value}.")
            continue
        return value


def _read_grade(prompt: str) -> float:
    while True:
        raw = input(prompt).strip()
        try:
            value = float(raw)
        except ValueError:
            print("  please enter a number (grades are 0..100).")
            continue
        if value < 0 or value > 100:
            print("  grade must be between 0 and 100.")
            continue
        return value


def collect_subjects_interactively() -> List[Tuple[str, float]]:
    n = _read_int("How many subjects are allowed? ", min_value=0)
    subjects: List[Tuple[str, float]] = []
    for i in range(1, n + 1):
        name = ""
        while not name:
            name = input(f"  [{i}/{n}] subject name: ").strip()
            if not name:
                print("    name cannot be empty.")
        grade = _read_grade(f"        grade for {name} (0-100): ")
        subjects.append((name, grade))
    return subjects


def find_extremes(subjects: List[Tuple[str, float]]) -> tuple[list[Tuple[str, float]], list[Tuple[str, float]]]:
    if not subjects:
        return [], []
    best = max(g for _, g in subjects)
    worst = min(g for _, g in subjects)
    bests = [(n, g) for n, g in subjects if g == best]
    worsts = [(n, g) for n, g in subjects if g == worst]
    return bests, worsts


def report(subjects: List[Tuple[str, float]]) -> None:
    if not subjects:
        print("\nNo subjects entered — nothing to compute.")
        return

    avg = sum(g for _, g in subjects) / len(subjects)
    bests, worsts = find_extremes(subjects)

    print("\n========= Result =========")
    print(f"Subjects entered : {len(subjects)}")
    for name, grade in subjects:
        print(f"  - {name:20s} {grade:6.2f}")
    print(f"Average grade    : {avg:.2f}")
    print(f"Verbal grade     : {verbal_grade(avg)}")

    if len(bests) == 1:
        n, g = bests[0]
        print(f"Best subject     : {n} ({g:.2f})")
    else:
        print("Best subjects (tie):")
        for n, g in bests:
            print(f"  - {n} ({g:.2f})")

    if len(worsts) == 1:
        n, g = worsts[0]
        print(f"Worst subject    : {n} ({g:.2f})")
    else:
        print("Worst subjects (tie):")
        for n, g in worsts:
            print(f"  - {n} ({g:.2f})")
    print("==========================")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute student grades & verbal grade.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with hard-coded sample subjects instead of asking the user.",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=== grades_program ===")
    if args.demo:
        print("  running in --demo mode")
        subjects = list(DEMO_SUBJECTS)
    else:
        subjects = collect_subjects_interactively()

    report(subjects)
    print(f"=== done in {time.time() - t0:.2f} s ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
