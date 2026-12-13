#!/usr/bin/env python3
"""Summarise logs/leetcode-runs.ndjson. Last record per model and task wins."""
from __future__ import annotations

import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "logs", "leetcode-runs.ndjson")


def load(path):
    best = {}
    if not os.path.exists(path):
        return best, []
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
    order = []
    for m, t in best:
        if m not in order:
            order.append(m)
    return best, order


def main():
    best, model_order = load(SRC)
    if not best:
        print("no records yet")
        return 1
    tasks = []
    for _, t in best:
        if t not in tasks:
            tasks.append(t)

    rows = []
    for m in model_order:
        mine = [best[(m, t)] for t in tasks if (m, t) in best]
        if not mine:
            continue
        passed = [r["task"] for r in mine if r["passed"]]
        fails = collections.Counter(r.get("fail") for r in mine if not r["passed"])
        rows.append({
            "model": m, "pass": len(passed), "n": len(mine),
            "steps": sum(r["steps"] for r in mine),
            "wall": sum(r["wall_s"] for r in mine),
            "decode": sum(r["decode_tok_s"] for r in mine) / len(mine),
            "tokens": sum(r["completion_tokens"] for r in mine),
            "fails": dict(fails),
        })
    rows.sort(key=lambda r: (-r["pass"], r["wall"]))

    print("| rank | model | pass | steps | wall s | decode tok/s | tokens |")
    print("|---|---|---|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        print(f"| {i} | {r['model']} | {r['pass']}/{r['n']} | {r['steps']} | "
              f"{round(r['wall'])} | {round(r['decode'], 1)} | {r['tokens']} |")

    print("\nFailure classes:\n")
    print("| model | " + " | ".join(sorted({k for r in rows for k in r["fails"]})) + " |")
    keys = sorted({k for r in rows for k in r["fails"]})
    print("|---|" + "---|" * len(keys))
    for r in rows:
        print(f"| {r['model']} | " + " | ".join(str(r["fails"].get(k, 0)) for k in keys) + " |")

    print("\nPer problem (P = pass, - = fail):\n")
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
