#!/usr/bin/env python3
"""Build a fixed LeetCode task set from newfacade/LeetCodeDataset.

Selects Hard problems deterministically, then keeps only problems whose
reference solution passes the dataset's own hidden tests. The result is
written to tools/leetcode/tasks.json and never changes after that.

  python tools/leetcode/build_tasks.py --count 20
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "datasets", "leetcode")
OUT = os.path.join(HERE, "tasks.json")
SPLITS = ["LeetCodeDataset-train.jsonl", "LeetCodeDataset-test.jsonl"]


def load_rows() -> list[dict]:
    rows = []
    for name in SPLITS:
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}; run: hf download newfacade/LeetCodeDataset --repo-type dataset --local-dir datasets/leetcode")
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def count_asserts(test_src: str) -> int:
    tree = ast.parse(test_src)
    fn = next((n_ for n_ in tree.body if isinstance(n_, ast.FunctionDef) and n_.name == "check"), None)
    if fn is None:
        raise ValueError("test has no check()")
    return sum(1 for n_ in fn.body if isinstance(n_, ast.Assert))


def first_asserts(test_src: str, n: int = 3) -> str:
    """Return a check(candidate) function holding only the first n asserts."""
    tree = ast.parse(test_src)
    fn = next((n_ for n_ in tree.body if isinstance(n_, ast.FunctionDef) and n_.name == "check"), None)
    if fn is None:
        raise ValueError("test has no check()")
    asserts = [n_ for n_ in fn.body if isinstance(n_, ast.Assert)]
    if not asserts:
        raise ValueError("check() has no asserts")
    fn.body = asserts[:n]
    for node in ast.walk(fn):
        if isinstance(node, ast.FunctionDef) and node is not fn:
            node.returns = None
    return ast.unparse(fn) + "\n"


def run_reference(row: dict, timeout: int = 25) -> tuple[bool, str]:
    d = tempfile.mkdtemp(prefix="lref-")
    try:
        with open(os.path.join(d, "solution.py"), "w", encoding="utf-8") as f:
            f.write(row["prompt"] + "\n" + row["completion"])
        with open(os.path.join(d, "tests.py"), "w", encoding="utf-8") as f:
            f.write(row["test"])
        runner = (
            "import sys, math\n"
            "sys.path.insert(0, '.')\n"
            "import solution\n"
            "ns = {'math': math}\n"
            "exec(compile(open('tests.py', encoding='utf-8').read(), 'tests.py', 'exec'), ns)\n"
            f"cand = eval({row['entry_point']!r}, vars(solution))\n"
            "ns['check'](cand)\n"
            "print('PASS')\n"
        )
        with open(os.path.join(d, "run.py"), "w", encoding="utf-8") as f:
            f.write(runner)
        p = subprocess.run([sys.executable, "-E", "-s", "run.py"], cwd=d,
                           capture_output=True, text=True, timeout=timeout, errors="replace")
        return p.returncode == 0, (p.stdout + p.stderr).strip()[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool", type=int, default=60)
    ap.add_argument("--min-asserts", type=int, default=30)
    ap.add_argument("--difficulty", default="Hard")
    a = ap.parse_args()

    rows = load_rows()
    pool = [r for r in rows if r.get("difficulty") == a.difficulty]
    random.Random(a.seed).shuffle(pool)
    pool = pool[: a.pool]

    kept, rejected = [], []
    for r in pool:
        if len(kept) >= a.count:
            break
        try:
            visible = first_asserts(r["test"], 3)
            n_asserts = count_asserts(r["test"])
        except Exception as e:
            rejected.append((r["task_id"], f"assert parse: {e}"))
            continue
        if n_asserts < a.min_asserts:
            rejected.append((r["task_id"], f"only {n_asserts} asserts"))
            continue
        ok, msg = run_reference(r)
        if not ok:
            rejected.append((r["task_id"], msg))
            continue
        kept.append({
            "task_id": r["task_id"],
            "question_id": r.get("question_id"),
            "difficulty": r["difficulty"],
            "tags": r.get("tags", []),
            "entry_point": r["entry_point"],
            "preamble": r["prompt"],
            "starter_code": r["starter_code"],
            "description": r["problem_description"],
            "test": r["test"],
            "visible_check": visible,
            "visible_cases": len(r.get("input_output") or []),
            "asserts": n_asserts,
        })

    if len(kept) < a.count:
        raise SystemExit(f"only {len(kept)} calibrated problems, need {a.count}; raise --pool")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=1)

    print(f"selseed {a.seed}: kept {len(kept)} of {len(pool)} candidates, rejected {len(rejected)}")
    for t in kept:
        print(f"  {t['task_id']:52s} asserts={t['asserts']:3d}")
    if rejected:
        print("rejected:")
        for tid, why in rejected[:10]:
            print(f"  {tid}: {why.replace(chr(10), ' | ')[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
