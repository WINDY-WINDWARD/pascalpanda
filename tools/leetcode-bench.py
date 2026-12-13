#!/usr/bin/env python3
"""LeetCode agent bench: iterative coding loop with hidden tests.

Each model solves 20 calibrated Hard problems. Per problem it gets a workspace
with the starter solution and a visible check of 3 cases. It can run shell
commands, write files, and finish. The full test suite stays hidden and runs
only at scoring time. Step cap defaults to 60.

  python tools/leetcode-bench.py --list
  python tools/leetcode-bench.py --models gemma-4-12b --tasks trapping-rain-water --steps 8
  python tools/leetcode-bench.py --models all --steps 60
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TASKS_PATH = os.path.join(HERE, "leetcode", "tasks.json")
B11981 = os.path.join(ROOT, "bin", "llama-b11981", "llama-server.exe")
B13019 = os.path.join(ROOT, "bin", "llama-b13019-mix", "llama-server.exe")
DSPARK = os.path.join(ROOT, "models", "inkling-2-mini", "dspark-Inkling-2-Mini-Q8_0.gguf")
OUTDIR = os.path.join(ROOT, "logs", "leetcode")
RESULT = os.path.join(ROOT, "logs", "leetcode-runs.ndjson")

INK_CPU = (r"blk\.(0|1|2|3|4|5|18|19|20|21|22|23)"
           r"\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU")

COMMON = ["-c", "32768", "-fa", "on", "-b", "2048", "-t", "8", "-tb", "8",
          "--parallel", "1", "--jinja", "--cache-ram", "0",
          "--temp", "0", "--top-p", "1", "--top-k", "0", "--min-p", "0"]

MODELS = {
    "gemma-4-12b": dict(exe=B11981, ub=256,
                        file="culturerevolt/gemma-4-12b-heretic-abliterated-GGUF/gemma-4-12b-heretic-Q4_K_M.gguf",
                        args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "qwen3.8-27b": dict(exe=B11981, ub=256,
                        file="DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ2_M.gguf",
                        args=["-ngl", "42", "-ctk", "q4_0", "-ctv", "q4_0"]),
    "qwen3.8-4b": dict(exe=B11981, ub=256,
                       file="empero-ai/Qwen3.8-4B-Distill-GGUF/Qwen3.8-4B-Q4_K_M.gguf",
                       args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "ornith-9b": dict(exe=B11981, ub=256,
                      file="models/ornith-9b/Ornith-1.5-9B-uncensored.Q4_K_M.gguf",
                      args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "gemma-e2b": dict(exe=B11981, ub=256,
                      file="models/gemma-4-E2B-heretic/gemma-4-E2B-it-heretic-ara-Q4_K_M.gguf",
                      args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "inkling-q3": dict(exe=B13019, ub=128,
                       file="models/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf",
                       args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0",
                             "-lm", "none", "-ot", INK_CPU,
                             "-md", DSPARK, "-ngld", "99",
                             "--spec-type", "draft-dspark", "--spec-draft-n-max", "3"]),
}

SYSTEM = """You are a coding agent solving one LeetCode problem.

The current directory holds:
- solution.py: the starter code. Edit this file.
- check_examples.py: three visible tests. Run it to check your work.
- PROBLEM.md: the problem statement.

Reply with exactly one action and nothing else.

Run a shell command:
<action tool="bash">python check_examples.py</action>

Write a file (the body is the whole file):
<action tool="write" path="solution.py">
class Solution:
    def method(self):
        ...
</action>

Stop when done:
<action tool="finish"></action>

Rules:
- Keep the class name, method name, and signature.
- solution.py already imports common modules and defines ListNode and TreeNode.
  You may write only the class, or the whole file.
- Iterate: run check_examples.py after each edit and fix the failure.
- The real tests are hidden. Do not search for them.
- One action per reply."""

ACTION_RE = re.compile(r'<action\s+tool="(\w+)"(?:\s+path="([^"]*)")?\s*>(.*?)</action>', re.S)
OPEN_RE = re.compile(r'<action\s+tool="(\w+)"(?:\s+path="([^"]*)")?\s*>(.*)', re.S)
FENCE_RE = re.compile(r"^```(?:python|py)?\s*\n(.*?)\n```\s*$", re.S)

BODY = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"}}


def http_json(url, payload=None, timeout=3600):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port, proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("health timeout")


def parse_action(content):
    m = ACTION_RE.search(content)
    if m:
        return m.group(1), m.group(2), m.group(3)
    m = OPEN_RE.search(content)
    if m:
        body = m.group(3)
        end = body.find("</action>")
        if end >= 0:
            body = body[:end]
        return m.group(1), m.group(2), body
    return None


def strip_fence(text):
    m = FENCE_RE.match(text.strip())
    return m.group(1) if m else text


def ensure_preamble(body, preamble):
    if "class Solution" in body and "from typing import" not in body:
        return preamble + "\n" + body
    return body


def run_bash(cmd, cwd, timeout=20):
    try:
        p = subprocess.run(["bash", "-lc", cmd], cwd=cwd, capture_output=True,
                           text=True, timeout=timeout, errors="replace")
        out = (p.stdout or "") + (p.stderr or "")
        return f"exit={p.returncode}\n{out.strip()[:1600]}"
    except subprocess.TimeoutExpired:
        return f"exit=timeout after {timeout}s"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def make_workspace(task, model):
    base = os.path.join(tempfile.gettempdir(), "opencode", "leetcode")
    ws = os.path.join(base, f"{model}-{task['task_id']}-{int(time.time())}")
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws)
    with open(os.path.join(ws, "solution.py"), "w", encoding="utf-8") as f:
        f.write(task["preamble"] + "\n" + task["starter_code"] + "\n")
    check = (
        "import sys, math\n"
        "sys.path.insert(0, '.')\n"
        "import solution\n"
        "ns = {'math': math}\n"
        "exec(" + repr(task["visible_check"]) + ", ns)\n"
        f"cand = eval({task['entry_point']!r}, vars(solution))\n"
        "ns['check'](cand)\n"
        "print('visible OK')\n"
    )
    with open(os.path.join(ws, "check_examples.py"), "w", encoding="utf-8") as f:
        f.write(check)
    with open(os.path.join(ws, "PROBLEM.md"), "w", encoding="utf-8") as f:
        f.write(task["description"])
        f.write("\n\nStarter code:\n\n```python\n" + task["starter_code"] + "\n```\n")
    return ws


def score(task, ws):
    tests = os.path.join(ws, "tests.py")
    runner = os.path.join(ws, "run_hidden.py")
    with open(tests, "w", encoding="utf-8") as f:
        f.write(task["test"])
    with open(runner, "w", encoding="utf-8") as f:
        f.write(
            "import sys, math\n"
            "sys.path.insert(0, '.')\n"
            "import solution\n"
            "ns = {'math': math}\n"
            "exec(compile(open('tests.py', encoding='utf-8').read(), 'tests.py', 'exec'), ns)\n"
            f"cand = eval({task['entry_point']!r}, vars(solution))\n"
            "ns['check'](cand)\n"
            "print('PASS')\n"
        )
    try:
        src = open(os.path.join(ws, "solution.py"), encoding="utf-8", errors="replace").read()
        if "class Solution" in src and "from typing import" not in src:
            with open(os.path.join(ws, "solution.py"), "w", encoding="utf-8") as f:
                f.write(task["preamble"] + "\n" + src)
        p = subprocess.run([sys.executable, "-E", "-s", "run_hidden.py"], cwd=ws,
                           capture_output=True, text=True, timeout=30, errors="replace")
        out = ((p.stdout or "") + (p.stderr or "")).strip()
        if p.returncode == 0:
            return True, "PASS", ""
        kind = "wrong_answer"
        if "SyntaxError" in out or "IndentationError" in out:
            kind = "syntax"
        elif "Timeout" in out:
            kind = "timeout"
        elif "NameError" in out:
            kind = "name_error"
        elif "RecursionError" in out:
            kind = "recursion"
        elif "MemoryError" in out:
            kind = "memory"
        elif "Traceback" not in out:
            kind = "error"
        return False, kind, out[-400:]
    except subprocess.TimeoutExpired:
        return False, "timeout", "hidden tests exceeded 30s"
    finally:
        for p in (tests, runner):
            try:
                os.remove(p)
            except OSError:
                pass


def trim(messages, keep=10):
    if len(messages) <= 2 + keep:
        return messages
    return [messages[0], messages[1]] + messages[-keep:]


def run_task(port, model, task, steps, max_tokens, log_dir, task_seconds):
    ws = make_workspace(task, model)
    n_completion = 0
    decode_samples = []
    transcript = []
    t0 = time.time()
    used = 0
    body_user = (
        "Solve this problem.\n\n" + task["description"] +
        "\n\nStarter code:\n\n```python\n" + task["starter_code"] + "\n```\n\n"
        "The file solution.py already has the starter. Write it, run check_examples.py, fix it, then finish."
    )
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": body_user}]
    nudges = 0
    for step in range(1, steps + 1):
        used = step
        if time.time() - t0 > task_seconds:
            transcript.append(f"### stop: wall cap {task_seconds}s at step {step}")
            break
        payload = {"messages": trim(messages), "max_tokens": max_tokens, "temperature": 0,
                   "top_p": 1, "top_k": 0, "min_p": 0, "cache_prompt": True, "stream": False}
        payload.update(BODY)
        try:
            r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload)
        except Exception as e:
            transcript.append(f"### step {step}\nrequest error: {e}")
            break
        tm = r.get("timings", {})
        n_completion += tm.get("predicted_n") or 0
        if tm.get("predicted_per_second"):
            decode_samples.append(tm["predicted_per_second"])
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        if not content.strip() and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
        messages.append({"role": "assistant", "content": content})
        transcript.append(f"### step {step} model\n{content[:3000]}")

        m = parse_action(content)
        obs = None
        if m:
            tool, path, body_txt = m
            if tool == "bash":
                obs = run_bash(body_txt.strip(), ws)
            elif tool == "write":
                if not path:
                    obs = "error: write needs a path"
                else:
                    target = os.path.normpath(os.path.join(ws, path))
                    if not target.startswith(os.path.normpath(ws)):
                        obs = "error: path outside workspace"
                    else:
                        os.makedirs(os.path.dirname(target) or ws, exist_ok=True)
                        text = strip_fence(body_txt.lstrip("\n"))
                        if os.path.basename(target) == "solution.py":
                            text = ensure_preamble(text, task["preamble"])
                        with open(target, "w", encoding="utf-8") as f:
                            f.write(text)
                        obs = f"wrote {path} ({len(text)} bytes)"
            elif tool == "finish":
                transcript.append("### finish")
                break
            else:
                obs = f"error: unknown tool {tool}"
        else:
            nudges += 1
            obs = ('error: no action tag found. Reply with exactly one '
                   '<action tool="bash|write|finish"> block.')

        transcript.append(f"### step {step} observation\n{obs}")
        messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

    passed, kind, tail = score(task, ws)
    wall = round(time.time() - t0, 1)
    rec = {"model": model, "task": task["task_id"], "difficulty": task["difficulty"],
           "asserts": task["asserts"], "passed": passed, "fail": None if passed else kind,
           "steps": used, "wall_s": wall, "completion_tokens": n_completion,
           "decode_tok_s": round(sum(decode_samples) / len(decode_samples), 2) if decode_samples else 0}
    with open(os.path.join(log_dir, f"{model}__{task['task_id']}.md"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(transcript))
        f.write("\n\n### hidden test\n" + (tail or "PASS"))
    shutil.rmtree(ws, ignore_errors=True)
    return rec


def load_done():
    done = set()
    if os.path.exists(RESULT):
        with open(RESULT, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["model"], r["task"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--task-seconds", type=int, default=1500)
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    tasks_all = json.load(open(TASKS_PATH, encoding="utf-8"))
    if a.list:
        for k, v in MODELS.items():
            print(f"{k:14s} {os.path.basename(v['file'])}")
        print(f"tasks: {len(tasks_all)}")
        for t in tasks_all:
            print(f"  {t['task_id']:52s} asserts={t['asserts']}")
        return

    names = list(MODELS) if a.models == "all" else [x.strip() for x in a.models.split(",") if x.strip()]
    if a.tasks == "all":
        tasks = tasks_all
    else:
        wanted = {x.strip() for x in a.tasks.split(",") if x.strip()}
        tasks = [t for t in tasks_all if t["task_id"] in wanted]
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
    done = set() if a.force else load_done()
    started = time.time()
    rows = []

    for model in names:
        if model not in MODELS:
            print(f"unknown model {model}", file=sys.stderr)
            continue
        m = MODELS[model]
        path = m["file"] if os.path.isabs(m["file"]) else os.path.join(ROOT, m["file"])
        if not os.path.exists(path):
            print(f"skip {model}: missing {path}")
            continue
        pending = [t for t in tasks if (model, t["task_id"]) not in done]
        if not pending:
            print(f"{model}: all tasks already done")
            continue
        args = [m["exe"], "-m", path] + COMMON + ["-ub", str(m["ub"])] + m["args"]
        args += ["--host", "127.0.0.1", "--port", str(a.port)]
        log_path = os.path.join(OUTDIR, f"server-{model}.log")
        print(f"\n=== {model} === pending {len(pending)}")
        logf = open(log_path, "w", encoding="utf-8", errors="replace")
        logf.write(" ".join(args) + "\n")
        proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            load_s = wait_health(a.port, proc)
            print(json.dumps({"model": model, "load_s": round(load_s, 1)}))
            try:
                http_json(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "Say OK."}],
                           "max_tokens": 4, "temperature": 0, **BODY}, timeout=300)
            except Exception:
                pass
            for task in pending:
                if (time.time() - started) / 3600.0 > a.max_hours:
                    print(json.dumps({"note": f"max-hours {a.max_hours} reached"}))
                    break
                t_start = time.time()
                try:
                    rec = run_task(a.port, model, task, a.steps, a.max_tokens, OUTDIR, a.task_seconds)
                except Exception as e:
                    rec = {"model": model, "task": task["task_id"], "difficulty": task["difficulty"],
                           "asserts": task["asserts"], "passed": False, "fail": "harness_error",
                           "steps": 0, "wall_s": round(time.time() - t_start, 1),
                           "completion_tokens": 0, "decode_tok_s": 0,
                           "error": f"{type(e).__name__}: {e}"}
                rows.append(rec)
                with open(RESULT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec))
        except Exception as e:
            print(json.dumps({"model": model, "error": f"{type(e).__name__}: {e}"}))
        finally:
            try:
                proc.terminate(); proc.wait(timeout=30)
            except Exception:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            logf.close()

    print("\n| model | passed | steps | wall s | decode tok/s |")
    print("|---|---|---|---|---|")
    for model in names:
        mine = [r for r in rows if r["model"] == model]
        if not mine:
            continue
        p = sum(1 for r in mine if r["passed"])
        print(f"| {model} | {p}/{len(mine)} | {sum(r['steps'] for r in mine)} | "
              f"{round(sum(r['wall_s'] for r in mine))} | "
              f"{round(sum(r['decode_tok_s'] for r in mine) / len(mine), 1)} |")


if __name__ == "__main__":
    main()
