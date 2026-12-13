#!/usr/bin/env python3
"""Summarise logs/mini-swe-results.ndjson: last record per model and task wins."""
from __future__ import annotations

import json
import os
import sys
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "logs", "mini-swe-results.ndjson")

TASK_ORDER = ["median", "splitpath", "csvline", "roman", "wordfreq"]


def load(path):
    best = {}
    if not os.path.exists(path):
        return best
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            best[(r["model"], r["task"])] = r
    return best


def main():
    best = load(SRC)
    models = sorted({m for m, _ in best})
    tasks = [t for t in TASK_ORDER if any((m, t) in best for m in models)]
    tasks += [t for t in sorted({t for _, t in best}) if t not in tasks]

    rows = []
    for m in models:
        mine = [best[(m, t)] for t in tasks if (m, t) in best]
        if not mine:
            continue
        passed = [r["task"] for r in mine if r["passed"]]
        rows.append({
            "model": m,
            "pass": len(passed),
            "n": len(mine),
            "passed_tasks": passed,
            "steps": sum(r["steps"] for r in mine),
            "wall": sum(r["wall_s"] for r in mine),
            "decode": sum(r["decode_tok_s"] for r in mine) / len(mine),
            "tokens": sum(r["completion_tokens"] for r in mine),
        })
    rows.sort(key=lambda r: (-r["pass"], r["wall"]))

    print("| rank | model | pass | tasks | steps | wall s | decode tok/s |")
    print("|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        print(f"| {i} | {r['model']} | {r['pass']}/{r['n']} | "
              f"{', '.join(r['passed_tasks']) or '-'} | {r['steps']} | "
              f"{round(r['wall'])} | {round(r['decode'], 1)} |")

    print("\nPer task (P = pass, - = fail, . = not run):\n")
    print("| model | " + " | ".join(tasks) + " |")
    print("|---|" + "---|" * len(tasks))
    for r in rows:
        cells = []
        for t in tasks:
            rec = best.get((r["model"], t))
            cells.append("." if rec is None else ("P" if rec["passed"] else "-"))
        print(f"| {r['model']} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
