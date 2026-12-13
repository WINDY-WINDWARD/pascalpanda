#!/usr/bin/env python3
"""Mini SWE bench: a small agentic coding test with no Docker.

Each model gets a system prompt, a task spec, and two tools: run a shell
command, or write a file. Hidden tests score the result. One llama-server per
model, all tasks in sequence.

  python tools/mini-swe-bench.py --list
  python tools/mini-swe-bench.py --models ornith-9b --tasks median --steps 4
  python tools/mini-swe-bench.py --models all --steps 6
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
sys.path.insert(0, os.path.join(HERE, "mini-swe"))
from tasks import TASKS  # noqa: E402

B11981 = os.path.join(ROOT, "bin", "llama-b11981", "llama-server.exe")
B13019 = os.path.join(ROOT, "bin", "llama-b13019-mix", "llama-server.exe")
OUTDIR = os.path.join(ROOT, "logs", "mini-swe")
RESULT = os.path.join(ROOT, "logs", "mini-swe-results.ndjson")

INK_CPU = (r"blk\.(0|1|2|3|4|5|18|19|20|21|22|23)"
           r"\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU")

COMMON = ["-c", "32768", "-fa", "on", "-b", "2048", "-t", "8", "-tb", "8",
          "--parallel", "1", "--jinja", "--cache-ram", "0",
          "--temp", "0", "--top-p", "1", "--top-k", "0", "--min-p", "0",
          "--reasoning-budget", "256"]

MODELS = {
    "gemma-4-12b": dict(exe=B11981, ub=256, ctx=32768,
                        file="culturerevolt/gemma-4-12b-heretic-abliterated-GGUF/gemma-4-12b-heretic-Q4_K_M.gguf",
                        args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "qwen3.8-27b": dict(exe=B11981, ub=256, ctx=32768,
                        file="DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ2_M.gguf",
                        args=["-ngl", "42", "-ctk", "q4_0", "-ctv", "q4_0"]),
    "qwen3.8-4b": dict(exe=B11981, ub=256, ctx=32768,
                       file="empero-ai/Qwen3.8-4B-Distill-GGUF/Qwen3.8-4B-Q4_K_M.gguf",
                       args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "ornith-9b": dict(exe=B11981, ub=256, ctx=32768,
                      file="models/ornith-9b/Ornith-1.5-9B-uncensored.Q4_K_M.gguf",
                      args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "gemma-e2b": dict(exe=B11981, ub=256, ctx=32768,
                      file="models/gemma-4-E2B-heretic/gemma-4-E2B-it-heretic-ara-Q4_K_M.gguf",
                      args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0"]),
    "inkling-q3": dict(exe=B13019, ub=128, ctx=32768,
                       file="models/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf",
                       args=["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0",
                             "-lm", "none", "-ot", INK_CPU]),
}

SYSTEM = """You are a coding agent. You work in one directory and solve the task with tools.

Reply with exactly one action and nothing else.

Run a shell command:
<action tool="bash">ls -la</action>

Write or overwrite a file (the body is the whole file):
<action tool="write" path="solution.py">
def f(x):
    return x
</action>

Stop when the task is done:
<action tool="finish"></action>

Rules:
- Use relative paths only.
- The tests are hidden. Do not try to find them.
- Do not ask questions. Act.
- One action per reply."""

ACTION_RE = re.compile(r'<action\s+tool="(\w+)"(?:\s+path="([^"]*)")?\s*>(.*?)</action>', re.S)
OPEN_RE = re.compile(r'<action\s+tool="(\w+)"(?:\s+path="([^"]*)")?\s*>(.*)', re.S)
FENCE_RE = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.S)


def parse_action(content):
    """Accept a closed action, or an action cut off by the token limit."""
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


BODY = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"}}


def http_json(url, payload=None, timeout=1800):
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


def run_bash(cmd, cwd, timeout=60):
    try:
        p = subprocess.run(["bash", "-lc", cmd], cwd=cwd, capture_output=True,
                           text=True, timeout=timeout, errors="replace")
        out = (p.stdout or "") + (p.stderr or "")
        return f"exit={p.returncode}\n{out.strip()[:1400]}"
    except subprocess.TimeoutExpired:
        return "exit=timeout after 60s"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def new_workspace(task_id, model):
    base = os.path.join(tempfile.gettempdir(), "opencode", "mini-swe")
    ws = os.path.join(base, f"{model}-{task_id}-{int(time.time())}")
    shutil.rmtree(ws, ignore_errors=True)
    os.makedirs(ws)
    return ws


def evaluate(task_id, ws):
    test_path = os.path.join(ws, "tests.py")
    try:
        with open(test_path, "w", encoding="utf-8") as f:
            f.write(TASKS[task_id]["tests"])
        p = subprocess.run(["python", "tests.py"], cwd=ws, capture_output=True,
                           text=True, timeout=90, errors="replace")
        out = ((p.stdout or "") + (p.stderr or "")).strip()
        return p.returncode == 0, out[-900:]
    except subprocess.TimeoutExpired:
        return False, "tests timed out"
    finally:
        try:
            os.remove(test_path)
        except OSError:
            pass


def run_task(port, model, task_id, steps, max_tokens, log_dir):
    t = TASKS[task_id]
    ws = new_workspace(task_id, model)
    for name, body in t["seed"].items():
        path = os.path.join(ws, name)
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": t["spec"]}]
    transcript = []
    n_completion = 0
    decode_samples = []
    t0 = time.time()
    nudges = 0
    used = 0
    for step in range(1, steps + 1):
        used = step
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "top_p": 1, "top_k": 0, "min_p": 0, "cache_prompt": True,
                "stream": False}
        body.update(BODY)
        try:
            r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body)
        except Exception as e:
            transcript.append(f"### step {step}\nrequest error: {e}")
            break
        tm = r.get("timings", {})
        n_completion += tm.get("predicted_n") or 0
        if tm.get("predicted_per_second"):
            decode_samples.append(tm["predicted_per_second"])
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        content = (msg.get("content") or "")
        if not content.strip() and msg.get("reasoning_content"):
            content = msg["reasoning_content"]
        messages.append({"role": "assistant", "content": content})
        transcript.append(f"### step {step} model\n{content[:2400]}")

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
                        with open(target, "w", encoding="utf-8") as f:
                            f.write(body_txt.lstrip("\n"))
                        obs = f"wrote {path} ({len(body_txt)} bytes)"
            elif tool == "finish":
                transcript.append("### finish")
                break
            else:
                obs = f"error: unknown tool {tool}"
        else:
            fm = FENCE_RE.search(content)
            if fm and nudges == 0:
                nudges += 1
                obs = run_bash(fm.group(1).strip(), ws)
            else:
                obs = ("error: no action tag found. Reply with one "
                       '<action tool="bash">...</action> block.')
        transcript.append(f"### step {step} observation\n{obs}")
        messages.append({"role": "user", "content": f"OBSERVATION:\n{obs}"})

    passed, test_out = evaluate(task_id, ws)
    wall = round(time.time() - t0, 1)
    rec = {"model": model, "task": task_id, "passed": passed, "steps": used,
           "wall_s": wall, "completion_tokens": n_completion,
           "decode_tok_s": round(sum(decode_samples) / len(decode_samples), 2) if decode_samples else 0,
           "test_out": test_out[-200:]}
    safe = f"{model}__{task_id}.md"
    with open(os.path.join(log_dir, safe), "w", encoding="utf-8") as f:
        f.write("\n\n".join(transcript))
        f.write("\n\n### tests\n" + test_out)
    shutil.rmtree(ws, ignore_errors=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=1200)
    ap.add_argument("--port", type=int, default=8198)
    ap.add_argument("--task-timeout", type=int, default=300)
    a = ap.parse_args()

    if a.list:
        for k, v in MODELS.items():
            print(f"{k:14s} {os.path.basename(v['file'])}")
        print("tasks:", ", ".join(TASKS))
        return

    names = list(MODELS) if a.models == "all" else [x.strip() for x in a.models.split(",") if x.strip()]
    tasks = list(TASKS) if a.tasks == "all" else [x.strip() for x in a.tasks.split(",") if x.strip()]
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(os.path.dirname(RESULT), exist_ok=True)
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
        args = [m["exe"], "-m", path] + ["-c", str(m["ctx"]), "-ub", str(m["ub"])] + COMMON + m["args"]
        args += ["--host", "127.0.0.1", "--port", str(a.port)]
        log_path = os.path.join(OUTDIR, f"server-{model}.log")
        print(f"\n=== {model} ===")
        logf = open(log_path, "w", encoding="utf-8", errors="replace")
        logf.write(" ".join(args) + "\n")
        proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            load_s = wait_health(a.port, proc)
            print(json.dumps({"model": model, "load_s": round(load_s, 1)}))
            # warmup so the first task does not pay allocator costs
            try:
                http_json(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "Say OK."}],
                           "max_tokens": 4, "temperature": 0, **BODY})
            except Exception:
                pass
            for task in tasks:
                t_start = time.time()
                try:
                    rec = run_task(a.port, model, task, a.steps, a.max_tokens, OUTDIR)
                except Exception as e:
                    rec = {"model": model, "task": task, "passed": False, "steps": 0,
                           "wall_s": round(time.time() - t_start, 1),
                           "completion_tokens": 0, "decode_tok_s": 0,
                           "test_out": f"harness error: {type(e).__name__}: {e}"}
                rows.append(rec)
                with open(RESULT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps({k: v for k, v in rec.items() if k != "test_out"}))
                if time.time() - t_start > a.task_timeout:
                    print(json.dumps({"model": model, "task": task, "note": "task over time cap"}))
        except Exception as e:
            print(json.dumps({"model": model, "error": f"{type(e).__name__}: {e}"}))
        finally:
            try:
                proc.terminate(); proc.wait(timeout=30)
            except Exception:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            logf.close()

    # summary
    print("\n| model | passed | tasks | steps | wall s | decode tok/s |")
    print("|---|---|---|---|---|---|")
    for model in names:
        mine = [r for r in rows if r["model"] == model]
        if not mine:
            continue
        p = sum(1 for r in mine if r["passed"])
        print(f"| {model} | {p}/{len(mine)} | "
              f"{','.join(r['task'] for r in mine if r['passed']) or '-'} | "
              f"{sum(r['steps'] for r in mine)} | {round(sum(r['wall_s'] for r in mine))} | "
              f"{round(sum(r['decode_tok_s'] for r in mine) / len(mine), 1)} |")


if __name__ == "__main__":
    main()
