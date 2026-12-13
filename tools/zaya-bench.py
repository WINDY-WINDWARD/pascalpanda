#!/usr/bin/env python3
"""Measure ZAYA1.5-8B on llama-server: load check, prefill, decode, VRAM.

  python logs/zaya-bench.py --name q5-131k --ctx 131072 --depth 120000 --kv q8_0 --load-only
  python logs/zaya-bench.py --name q5-131k --ctx 131072 --depth 120000 --kv q8_0 --out logs/zaya-q5-131k.json
"""
import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request

import psutil

SENTENCES = [
    "Memory bandwidth, not arithmetic, sets the pace of single stream token generation on older graphics cards.",
    "The cache hierarchy decides how much of each weight read survives the trip from VRAM to the arithmetic units.",
    "A dense model reads every parameter once per forward pass, so file size maps almost directly to milliseconds.",
    "Quantization trades numerical range for fewer bytes, and the loss shows up first in long reasoning traces.",
    "Speculative decoding pays only when the draft head guesses tokens the target model would also choose.",
    "Context length grows the cache linearly, while attention cost grows with depth on every generated token.",
    "Prefill is compute bound and decode is bandwidth bound, which is why the two numbers move independently.",
    "Pascal silicon lacks tensor cores, so integer dot product instructions carry the matrix multiplication load.",
    "A clean desktop leaves more room for weights, because every resident window costs dedicated video memory.",
    "Measure at depth, not at the first token, because the cache read dominates once the window fills.",
    "Prompt caching turns a repeated question into a cheap request and leaves only new tokens to process.",
    "Thermal headroom and power limits shift clocks, so record the same configuration twice before trusting a delta.",
]
SUFFIX = "\n\nQuestion: Based on the above background, write a concise summary of the key benchmark objectives.\n"


def http_json(url, obj=None, timeout=30):
    data = None if obj is None else json.dumps(obj).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def build_filler(chars):
    parts = []
    total = 0
    i = 0
    while total < chars:
        s = f"{SENTENCES[i % len(SENTENCES)]} [{i + 1}] "
        parts.append(s)
        total += len(s)
        i += 1
    return "".join(parts)[:chars]


def tokenize(base, text):
    return len(http_json(base + "/tokenize", {"content": text}, timeout=300)["tokens"])


def build_prompt(base, target_tokens):
    suffix_tokens = tokenize(base, SUFFIX)
    want = target_tokens - suffix_tokens
    chars = int(want * 4.6)
    best = None
    for _ in range(8):
        text = build_filler(chars) + SUFFIX
        n = tokenize(base, text)
        if best is None or abs(n - target_tokens) < abs(best[0] - target_tokens):
            best = (n, text)
        if abs(n - target_tokens) <= 32:
            break
        chars = max(0, int(chars * want / max(1, n - suffix_tokens)))
    return best


def gpu_mem():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout.strip()
    used, free = [int(x) for x in out.split(",")]
    return used, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="models/zaya15/Zaya1.5-8B-Diffusion-Q5_K_M.gguf")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--kv", default="q8_0", help="KV cache type, or 'f16'")
    ap.add_argument("--ub", type=int, default=512)
    ap.add_argument("--b", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--port", type=int, default=8083)
    ap.add_argument("--exe", default="bin/llama-b13019-mix/llama-server.exe")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    ap.add_argument("--load-only", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = os.path.join(root, args.exe)
    model = os.path.join(root, args.model)
    log_path = os.path.join(root, "logs", f"zaya-{args.name}.log")
    base = f"http://127.0.0.1:{args.port}"

    cmd = [
        exe, "-m", model, "-ngl", "99",
        "-c", str(args.ctx), "-fa", "on",
        "-ub", str(args.ub), "-b", str(args.b),
        "-ctk", args.kv, "-ctv", args.kv,
        "-t", "8", "-tb", "8", "--parallel", "1", "--jinja",
        "--host", "127.0.0.1", "--port", str(args.port),
    ] + list(args.extra)

    print("START", " ".join(cmd), flush=True)
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 600
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print("SERVER EXITED", proc.returncode, flush=True)
                print(open(log_path, encoding="utf-8", errors="replace").read()[-3000:], flush=True)
                return 2
            try:
                r = http_json(base + "/completion", {"prompt": "hi", "n_predict": 1, "temperature": 0}, timeout=20)
                if "timings" in r:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(3)
        if not ready:
            print("SERVER NOT READY", flush=True)
            print(open(log_path, encoding="utf-8", errors="replace").read()[-2000:], flush=True)
            return 3

        used, free = gpu_mem()
        vm = psutil.virtual_memory()
        print(f"LOADED vram_used={used} vram_free={free} ram_avail={vm.available/2**30:.1f}GiB", flush=True)

        if args.load_only:
            print("LOAD-ONLY OK", flush=True)
            return 0

        if args.depth <= 0:
            args.depth = min(args.ctx - args.gen - 32, 8000)

        n, text = build_prompt(base, args.depth)
        print(f"PROMPT tokens={n} chars={len(text)}", flush=True)
        if n > args.ctx - args.gen - 16:
            print("ABORT: prompt too long", flush=True)
            return 5

        samples = []
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                try:
                    samples.append((gpu_mem()[0], psutil.virtual_memory().available))
                except Exception:
                    pass
                stop.wait(5)

        th = threading.Thread(target=sample, daemon=True)
        th.start()
        t0 = time.time()
        resp = http_json(base + "/completion", {
            "prompt": text, "n_predict": args.gen, "temperature": 0,
            "stream": False, "cache_prompt": False, "ignore_eos": True,
        }, timeout=10800)
        wall = time.time() - t0
        stop.set()
        th.join(timeout=10)

        tm = resp.get("timings", {})
        record = {
            "name": args.name, "ctx": args.ctx, "kv": args.kv, "ub": args.ub, "b": args.b,
            "depth": args.depth, "prompt_tokens": tm.get("prompt_n"),
            "prompt_tok_s": tm.get("prompt_per_second"),
            "decode_tok_s": tm.get("predicted_per_second"),
            "predicted_n": tm.get("predicted_n"), "wall_s": wall,
            "peak_vram_mb": max((u for u, _ in samples), default=used),
            "min_ram_avail_gib": min((a for _, a in samples), default=vm.available) / 2**30,
            "vram_after_load": used, "vram_free_after_load": free,
        }
        print("RESULT " + json.dumps(record), flush=True)
        if args.out:
            with open(os.path.join(root, args.out), "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
        return 0
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
