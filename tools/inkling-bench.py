#!/usr/bin/env python3
"""Depth sweep for Inkling-2-Mini on llama-server.

One server start per config, several prompt depths per server. Uses the
`timings` block of the OpenAI response and samples VRAM.

  python tools/inkling-bench.py --list
  python tools/inkling-bench.py --run q3_sel --depths 8000,32000
  python tools/inkling-bench.py --run q3_sel,q2_full --depths 8000 --n-predict 96
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "bin", "llama-b13019-mix", "llama-server.exe")
LOGDIR = os.path.join(ROOT, "logs", "inkling")
OUT = os.path.join(ROOT, "logs", "inkling-runs.ndjson")

Q4 = os.path.join(ROOT, "lmstudio-community", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-Q4_K_M.gguf")
Q3 = os.path.join(ROOT, "models", "inkling-2-mini", "Inkling-2-Mini-UD-Q3_K_XL.gguf")
Q2 = os.path.join(ROOT, "models", "inkling-2-mini", "Inkling-2-Mini-UD-Q2_K_XL.gguf")
DSPARK = os.path.join(ROOT, "models", "inkling-2-mini", "dspark-Inkling-2-Mini-Q8_0.gguf")

def ot(layers):
    return r"blk\.(" + "|".join(str(x) for x in layers) + r")\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"

NONLOOP = [0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 22, 23]

BASE = ["-ngl", "99", "-fit", "off", "-fa", "on", "-b", "2048", "-t", "8", "-tb", "8",
        "--parallel", "1", "--jinja", "--cache-ram", "0",
        "--temp", "0", "--top-p", "1", "--top-k", "0", "--min-p", "0"]

# name -> model, ctx, ub, ctk/ctv, cpu expert layers, load mode, extra args, body extras
CFG = {
    "q4_sel":        dict(model=Q4, ctx=32768, ub=64, kv="q8_0", cpu=NONLOOP),
    "q4_sel32":      dict(model=Q4, ctx=131072, ub=64, kv="q4_0", cpu=NONLOOP + [6, 7]),
    "q3_sel":        dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=NONLOOP),
    "q3_sel_u64":    dict(model=Q3, ctx=32768, ub=64, kv="q8_0", cpu=NONLOOP),
    "q3_sel_u256":   dict(model=Q3, ctx=32768, ub=256, kv="q8_0", cpu=NONLOOP),
    "q3_sel_none":   dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=NONLOOP,
                          body={"chat_template_kwargs": {"reasoning_effort": "none"}}),
    "q3_sel_dsp3":   dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=NONLOOP,
                          extra=["-md", DSPARK, "-ngld", "99", "--spec-type", "draft-dspark", "--spec-draft-n-max", "3"]),
    "q3_sel_dsp5":   dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=NONLOOP,
                          extra=["-md", DSPARK, "-ngld", "99", "--spec-type", "draft-dspark", "--spec-draft-n-max", "5"]),
    "q3_sel128":     dict(model=Q3, ctx=131072, ub=64, kv="q4_0", cpu=NONLOOP),
    "q3_sel128_q8":  dict(model=Q3, ctx=131072, ub=64, kv="q8_0", cpu=NONLOOP),
    "q3_sel64":      dict(model=Q3, ctx=65536, ub=128, kv="q8_0", cpu=NONLOOP),
    "q2_full":       dict(model=Q2, ctx=32768, ub=64, kv="q8_0", cpu=[]),
    "q2_full_u128":  dict(model=Q2, ctx=32768, ub=128, kv="q8_0", cpu=[]),
    "q2_full128":    dict(model=Q2, ctx=131072, ub=64, kv="q4_0", cpu=[]),
    "q3_gpuall":     dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=None,
                          extra=["-cmoe", "--moe-cache-mib", "7000", "--moe-cache-cpu-share", "0"]),
    "q3_gpuall6":    dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=None,
                          extra=["-cmoe", "--moe-cache-mib", "6000", "--moe-cache-cpu-share", "0"]),
    "q3_cmoe":       dict(model=Q3, ctx=32768, ub=128, kv="q8_0", cpu=None,
                          extra=["-cmoe"]),
    # Corrected configs: looped core 6-17 experts on GPU, plus --no-op-offload.
    "q3_p512":       dict(model=Q3, ctx=32768, ub=512, kv="q8_0", cpu=NONLOOP,
                          extra=["--no-op-offload"]),
    "q3_p256":       dict(model=Q3, ctx=32768, ub=256, kv="q8_0", cpu=NONLOOP,
                          extra=["--no-op-offload"]),
    "q3_p512_dsp3":  dict(model=Q3, ctx=32768, ub=512, kv="q8_0", cpu=NONLOOP,
                          extra=["--no-op-offload", "-md", DSPARK, "-ngld", "99",
                                 "--spec-type", "draft-dspark", "--spec-draft-n-max", "3"]),
    "q3_p512_t6":    dict(model=Q3, ctx=32768, ub=512, kv="q8_0", cpu=NONLOOP,
                          extra=["--no-op-offload", "-t", "6", "-tb", "6"]),
    # Cache path done correctly: locked host memory, batch <= 32, no op offload.
    "q3_cache32":    dict(model=Q3, ctx=32768, ub=32, kv="q8_0", cpu=None,
                          extra=["-cmoe", "--moe-cache-mib", "7000", "--moe-cache-cpu-share", "0",
                                 "--load-mode", "none", "--no-op-offload"]),
}

PARA = ("Record {i}: the coolant loop at station {i} held 412 litres at 71 degrees. "
        "Technician {n} logged a pressure drop of 0.3 bar across the filter bank and "
        "replaced the element at 14:20. The pump ran again at 15:05 without alarm. ")


def http_json(url, payload=None, timeout=7200):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_health(port, proc, timeout=1800):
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


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                if out.strip():
                    self.peak = max(self.peak, int(out.splitlines()[0].strip()))
            except Exception:
                pass
            self.stop.wait(0.4)


def read_buffers(log_path):
    pat = re.compile(r"(CUDA0|CPU) (model|KV|compute) buffer size\s*=\s*([\d.]+)\s*(MiB|GiB)")
    buf = {}
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                dev, kind, val, unit = m.groups()
                mib = float(val) * (1024 if unit == "GiB" else 1)
                buf[f"{dev}_{kind}"] = round(buf.get(f"{dev}_{kind}", 0) + mib, 1)
    return buf


def build_args(name, c):
    args = [EXE, "-m", c["model"], "-c", str(c["ctx"]),
            "-ctk", c["kv"], "-ctv", c["kv"], "-ub", str(c["ub"])]
    if c.get("cpu") is not None:
        args += ["-lm", "none"] if c["cpu"] else ["-lm", "mmap"]
    if c.get("cpu"):
        args += ["-ot", ot(c["cpu"])]
    args += BASE + c.get("extra", []) + ["--host", "127.0.0.1", "--port", str(c.get("port", 8199))]
    return args


def measure(port, depth_tokens, n_predict, extra_body, sampler, label):
    probe = "".join(PARA.format(i=i, n=i % 97) for i in range(8))
    per = max(1.0, len(http_json(f"http://127.0.0.1:{port}/tokenize", {"content": probe},
                                 timeout=180)["tokens"]) / 8.0)
    n = max(1, int(round(depth_tokens / per)))
    text, got = "", 0
    for _ in range(5):
        text = "".join(PARA.format(i=i, n=i % 97) for i in range(n))
        got = len(http_json(f"http://127.0.0.1:{port}/tokenize", {"content": text},
                            timeout=180)["tokens"])
        if abs(got - depth_tokens) <= max(64, depth_tokens * 0.02):
            break
        n = max(1, int(round(n * depth_tokens / max(1, got))))
    if sampler is None:
        sampler = Sampler()
    sampler.peak = 0
    sampler.stop.clear()
    if not sampler.is_alive():
        sampler.start()
    body = {"messages": [{"role": "user", "content": text + "\n\nSummarise the records above."}],
            "max_tokens": n_predict, "temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0,
            "cache_prompt": False, "stream": False}
    body.update(extra_body or {})
    t0 = time.time()
    r = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", body)
    wall = round(time.time() - t0, 1)
    sampler.stop.set()
    tm = r.get("timings", {})
    msg = (r.get("choices") or [{}])[0].get("message") or {}
    rec = {"run": label, "depth_tokens": got, "wall_s": wall,
           "prefill_tok_s": round(tm.get("prompt_per_second", 0), 2),
           "decode_tok_s": round(tm.get("predicted_per_second", 0), 2),
           "predicted_n": tm.get("predicted_n"),
           "peak_vram_mib": sampler.peak,
           "content_chars": len(msg.get("content") or ""),
           "reason_chars": len(msg.get("reasoning_content") or "")}
    if tm.get("draft_n"):
        rec["draft_n"] = tm["draft_n"]
        rec["accept_pct"] = round(100.0 * tm.get("draft_n_accepted", 0) / tm["draft_n"], 1)
    rec["head"] = ((msg.get("content") or "")[:80]).replace("\n", " ")
    print(json.dumps(rec))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--depths", default="8000")
    ap.add_argument("--n-predict", type=int, default=96)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--reuse", action="store_true", help="do not restart servers named in --run")
    a = ap.parse_args()
    if a.list:
        for k, v in CFG.items():
            print(f"{k:16s} {os.path.basename(v['model']):34s} ctx={v['ctx']:<7} ub={v['ub']:<4} "
                  f"kv={v['kv']:<5} cpu_layers={len(v['cpu']) if v['cpu'] is not None else 'cmoe'}")
        return
    names = [n.strip() for n in a.run.split(",") if n.strip()]
    if not names:
        ap.error("--run NAME[,NAME]")
    depths = [int(x) for x in a.depths.split(",") if x.strip()]
    os.makedirs(LOGDIR, exist_ok=True)
    rows = []
    for name in names:
        c = CFG[name]
        c["port"] = a.port
        args = build_args(name, c)
        log_path = os.path.join(LOGDIR, f"{name}.log")
        print(f"\n=== {name} ===")
        print(" ".join(f'"{x}"' if " " in x else x for x in args[1:]))
        logf = open(log_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            load_s = wait_health(a.port, proc)
            base = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.splitlines()[0].strip()
            print(json.dumps({"run": name, "load_s": round(load_s, 1), "vram_after_load_mib": int(base)}))
            # warmup: touch every expert, settle the allocator
            wt = "".join(PARA.format(i=i, n=i % 97) for i in range(60))
            t0 = time.time()
            http_json(f"http://127.0.0.1:{a.port}/v1/chat/completions",
                      {"messages": [{"role": "user", "content": wt + "\n\nOne line."}],
                       "max_tokens": 16, "temperature": 0, "cache_prompt": False, "stream": False})
            print(json.dumps({"run": name, "warmup_s": round(time.time() - t0, 1)}))
            for d in depths:
                rows.append(measure(a.port, d, a.n_predict, c.get("body"), None, f"{name}"))
        except Exception as e:
            print(json.dumps({"run": name, "error": f"{type(e).__name__}: {e}"}))
            rows.append({"run": name, "error": str(e)})
        finally:
            try:
                proc.terminate(); proc.wait(timeout=30)
            except Exception:
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
            logf.close()
            buf = read_buffers(log_path)
            print(json.dumps({"run": name, "buffers": buf}))
            for r in rows:
                if r.get("run") == name:
                    r["buffers"] = buf
    with open(OUT, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("\n| run | depth | prefill tok/s | decode tok/s | peak VRAM | note |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']} | {r.get('depth_tokens','')} | {r.get('prefill_tok_s','')} | "
              f"{r.get('decode_tok_s','')} | {r.get('peak_vram_mib','')} | "
              f"{(r.get('error') or r.get('head') or '')[:40]} |")


if __name__ == "__main__":
    main()
