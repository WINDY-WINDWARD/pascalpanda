#!/usr/bin/env python3
"""Compare CUDA and Vulkan llama.cpp on the models already on disk.

  python logs/vulkan-vs-cuda.py
  python logs/vulkan-vs-cuda.py --only gemma,qwen4
"""
import argparse
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA = os.path.join(ROOT, "bin", "llama-b13019-mix", "llama-bench.exe")
CUDA_OFFICIAL = os.path.join(ROOT, "bin", "llama-cuda12977", "llama-bench.exe")
VULKAN = os.path.join(ROOT, "bin", "llama-vulkan", "llama-bench.exe")

BACKENDS = {
    "cuda_custom": CUDA,
    "cuda_official": CUDA_OFFICIAL,
    "vulkan": VULKAN,
}

# name -> (model path, extra args)
CASES = {
    "zaya": (
        "models/zaya15/Zaya1.5-8B-Diffusion-Q5_K_M.gguf",
        ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0"],
    ),
    "gemma": (
        "culturerevolt/gemma-4-12b-heretic-abliterated-GGUF/gemma-4-12b-heretic-Q4_K_M.gguf",
        ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0"],
    ),
    "qwen4": (
        "models/qwen4-35b/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        ["-ngl", "99", "-ncmoe", "20", "-ctk", "q4_0", "-ctv", "q4_0",
         "-lm", "mmap", "-lzm", "on", "-ot", "per_layer_token_embd=CPU"],
    ),
    "qwen38": (
        "DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF/"
        "Qwen3.8-27B-TurboFCFusion-735-882-Here-Uncen-NEO-CODER-MAX-MTP-IQ2_M.gguf",
        ["-ngl", "42", "-ctk", "q4_0", "-ctv", "q4_0"],
    ),
    "inkling": (
        "models/inkling-2-mini/Inkling-2-Mini-UD-Q3_K_XL.gguf",
        ["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0",
         "-ot", r"blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"],
    ),
}

PAT = re.compile(r"([0-9]+(?:\.[0-9]+)?)")


def extract(line):
    """Pull the t/s value from a llama-bench row without relying on the ± glyph."""
    cells = [c.strip() for c in line.split("|") if c.strip() != ""]
    if len(cells) < 3:
        return None
    m = PAT.match(cells[-1])
    return float(m.group(1)) if m else None


def run(exe, model, extra, prompt, gen):
    cmd = [exe, "-m", model, "-p", str(prompt), "-n", str(gen), "-r", "2", "-fa", "1", "-t", "8"] + extra
    try:
        out = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=3600,
        ).stdout
    except subprocess.TimeoutExpired:
        return None, None, "timeout"
    pp = tg = None
    for line in out.splitlines():
        if "pp" + str(prompt) in line:
            val = extract(line)
            if val is not None:
                pp = val
        if ("tg" + str(gen)) in line:
            val = extract(line)
            if val is not None:
                tg = val
    if pp is None and tg is None:
        tail = "\n".join(out.strip().splitlines()[-4:])
        return None, None, tail[:300]
    return pp, tg, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--backends", default="cuda_official,vulkan")
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--out", default="logs/vulkan-vs-cuda.json")
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(CASES)
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for b in backends:
        if b not in BACKENDS:
            ap.error(f"unknown backend '{b}', known: {list(BACKENDS)}")
    rows = []
    for name in names:
        rel, extra = CASES[name]
        model = os.path.join(ROOT, rel)
        if not os.path.exists(model):
            print(f"{name}: missing {rel}", flush=True)
            continue
        row = {"name": name}
        for backend in backends:
            exe = BACKENDS[backend]
            if not os.path.exists(exe):
                print(f"{name:8s} {backend:14s} missing {exe}", flush=True)
                continue
            pp, tg, err = run(exe, model, extra, args.prompt, args.gen)
            row[f"{backend}_pp"] = pp
            row[f"{backend}_tg"] = tg
            if err:
                row[f"{backend}_err"] = err
            print(f"{name:8s} {backend:14s} pp={pp} tg={tg}" + (f"  ERR {err}" if err else ""), flush=True)
        rows.append(row)

    print()
    head = f"{'model':10s}"
    for b in backends:
        head += f" {b[:10] + ' tg':>13s}"
    if "cuda_official" in backends and "vulkan" in backends:
        head += f" {'vk/cuda':>8s}"
    print(head)
    for r in rows:
        line = f"{r['name']:10s}"
        for b in backends:
            v = r.get(f"{b}_tg")
            line += f" {v if v else 0:13.2f}"
        if "cuda_official" in backends and "vulkan" in backends:
            c, v = r.get("cuda_official_tg"), r.get("vulkan_tg")
            line += f" {(v / c if c and v else 0):8.2f}"
        print(line)

    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
