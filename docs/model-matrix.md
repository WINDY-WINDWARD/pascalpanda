# Optimisation matrix across the models in this directory

Hardware: GTX 1080 Ti 11 GB, sm_61, Ryzen 7 2700, 24 GB RAM.
Runtime: llama.cpp b11981 for the baselines, fork build for split-K tests.
All runs: `-ngl 99 -fa on -b 2048 -ub 512 -t 8 -tb 8 --parallel 1 --jinja`.

## Which optimisation applies to which model

| Optimisation | Qwen3.8-27B | Crow-9B (Qwen3.5-9B) | Gemma-4-E4B |
|---|---|---|---|
| Explicit `-ngl 99` (never rely on auto-fit) | yes | yes | yes |
| `-fa on` with `q4_0` KV | required | required | required |
| `q4_0` KV cache | yes, mandatory at 128k | yes | yes |
| Split-KV kernel (D=256, q4_0, decode) | **yes, 2.4x at depth** | engages, but neutral | **no**, head_dim is 512 |
| Reasoning effort + budget + hand-off message | yes | yes | no thinking mode |
| `-ub 512` to keep the compute buffer small | yes | yes | yes |

## Measured throughput

| Model | Weights | VRAM at 128k | Prefill 4.8k | Decode 4.8k | Prefill 97k | Decode 97k |
|---|---|---|---|---|---|---|
| Qwen3.8-27B IQ2_XXS | 6.77 GiB | 10909 MiB | 190-215 tok/s | 11.9 tok/s | 41.5 tok/s | 3.2 tok/s |
| Crow-9B Q4_K_M | 5.24 GiB | 7914 MiB | 831 tok/s | 33.6 tok/s | 245 tok/s | **13.4 tok/s** |
| Gemma-4-E4B Q4_K_M | 4.97 GiB | 5335 MiB | 1117 tok/s | 35.5 tok/s | not measured | not measured |

Crow-9B is the only model that meets the original target of 10+ tok/s at 128k depth.
Its per-token time at depth is 74.6 ms, of which about 63 ms is weight reading, so
attention is a small share. That is why split-K does not help it:

| Crow-9B at 4.8k depth | Decode |
|---|---|
| split-K off | 27.84 tok/s |
| split-K on | 27.66 tok/s |

## Reasoning-on developer benchmark

Four coding prompts (Python parse, JS refactor, SQL, debugging), thinking enabled,
`max_tokens 2048`, with `--reasoning-budget-message` supplying a hand-off
instruction when the budget is reached.

| Model | Effort | Answers OK | Reasoning chars | Wall time per prompt | tok/s |
|---|---|---|---|---|---|
| Qwen3.8-27B | medium | 4/4 | 612-1266 | 32.6-57.7 s | 6.3-7.4 |
| Crow-9B | high | 4/4 | 2743-5284 | 36.2-57.8 s | 21.9-27.6 |

## The empty-answer bug and its fix

With thinking enabled and `--reasoning-budget N` but no budget message, Qwen3.8
returns an empty `content` field: the budget cut ends the thinking block and the
model emits nothing. A 37-minute OpenCode run produced zero files this way.

Fix, applied server-side and effective for both Qwen models:

```
--reasoning on
--reasoning-effort medium        (or high / xhigh)
--reasoning-budget 2048
--reasoning-budget-message "I have thought enough. Stop reasoning and write the final answer now."
```

After the fix, 8/8 developer prompts across both models returned a real answer.

Note: `Start-Process -ArgumentList` splits unquoted multi-word arguments. The
message must be passed as one quoted string or the server exits with
`error: invalid argument: have`.

## Practical recommendation for developer work with high reasoning

| Task | Model | Setting | Expected speed |
|---|---|---|---|
| Daily editing, refactors, tests | **Crow-9B** | `--reasoning-effort high`, budget 2048 | 22-28 tok/s, 13.4 at full depth |
| Hard reasoning, single hard bug | Qwen3.8-27B | `--reasoning-effort medium`, budget 2048 | 6-7 tok/s |
| Fast, no reasoning needed | Gemma-4-E4B | no thinking mode | 35 tok/s |

Latency in a harness is dominated by prompt prefill, not generation. A 20k-token
agent prompt costs about 5.5 minutes of prefill on the 27B at long context and
about 25 seconds on the 9B at 831 tok/s. That, more than decode speed, decides
whether the setup feels usable.
