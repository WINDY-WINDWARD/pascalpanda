# Mini SWE Bench Results

A small agentic coding test. No Docker, no network, no task download.

## Method

Each model runs as a llama-server instance. The harness gives the model a task
spec and three tools:

- `bash` runs one shell command in the workspace.
- `write` writes one whole file.
- `finish` stops the task.

The model gets 6 steps and 1200 tokens per step. Sampling is temperature 0.
Thinking is disabled through `chat_template_kwargs`, with a 256-token reasoning
budget as a fallback.

The tests are hidden. The harness copies them into the workspace only at
scoring time, runs `python tests.py`, and deletes them again. A task passes when
that command exits 0.

Every model uses the same server flags, except for the offload flags its size
needs:

```
-c 32768 -fa on -b 2048 -t 8 -tb 8 --parallel 1 --jinja
--temp 0 --top-p 1 --top-k 0 --min-p 0 --reasoning-budget 256
```

Tools: `tools/mini-swe-bench.py`, `tools/mini-swe/tasks.py`,
`tools/mini-swe-summary.py`. Raw records: `logs/mini-swe-results.ndjson`.
Transcripts: `logs/mini-swe/<model>__<task>.md`.

## Tasks

| Task | What the model must produce |
|---|---|
| median | Fix a buggy `median()`: float result, mean of two middles, `ValueError` on empty |
| splitpath | `split_path()` that splits on `/` and `\`, drops empty segments, keeps `C:` |
| csvline | `parse_line()` for CSV with quoted commas and doubled quotes, no `csv` module |
| roman | `to_roman()` and `from_roman()` for 1..3999, reject non-canonical input |
| wordfreq | `top_k()` with lower-casing, punctuation strip, count then alphabetical order |

The hidden tests were validated against reference solutions before any model
ran.

## Ranking

Quality first, wall time second.

| Rank | Model | Pass | Tasks passed | Steps | Wall s | Decode tok/s |
|---|---|---|---|---|---|---|
| 1 | gemma-4-12b | 5/5 | median, splitpath, csvline, roman, wordfreq | 11 | 70 | 26.1 |
| 2 | gemma-e2b | 3/5 | median, csvline, wordfreq | 16 | 203 | 46.7 |
| 3 | inkling-q3 | 3/5 | splitpath, roman, wordfreq | 30 | 427 | 10.5 |
| 4 | qwen3.8-27b | 3/5 | median, splitpath, wordfreq | 21 | 553 | 3.0 |
| 5 | ornith-9b | 2/5 | median, splitpath | 30 | 131 | 37.4 |
| 6 | qwen3.8-4b | 1/5 | splitpath | 17 | 125 | 52.3 |

Per task:

| Model | median | splitpath | csvline | roman | wordfreq |
|---|---|---|---|---|---|
| gemma-4-12b | P | P | P | P | P |
| gemma-e2b | P | - | P | - | P |
| inkling-q3 | - | P | - | P | P |
| qwen3.8-27b | P | P | - | - | P |
| ornith-9b | P | P | - | - | - |
| qwen3.8-4b | - | P | - | - | - |

## Findings

1. **Gemma 4 12B wins outright.** It passes all five tasks, uses the fewest
   steps, and finishes in 70 seconds. Use it as the local coding model.
2. **Quantization cost is visible.** Qwen3.8-27B at IQ2_M passes 3 of 5 and
   decodes at 3.0 tok/s. Gemma 4 12B at Q4_K_M passes 5 of 5 at 26 tok/s. The
   larger model at 2-bit loses on this test.
3. **Speed does not predict quality.** Qwen3.8-4B is the fastest model at
   52 tok/s and ranks last at 1 of 5. Gemma E2B beats it by two tasks.
4. **The 3/5 group is a tie on quality.** E2B, Inkling Q3 and Qwen3.8-27B all
   pass three tasks, but they pass different tasks. Wall time sets the order.
5. **Roman is the discriminator.** Only Gemma 4 12B and Inkling Q3 handle
   canonical validation plus round-trip conversion.
6. **Inkling is slow per token.** It reaches 10.5 tok/s with 12 expert layers
   in RAM. That costs 427 seconds for the same set that Gemma finishes in 70.

## Limits

- Five tasks and one trial per model. A one-task gap is inside noise.
- Temperature 0 makes each run deterministic for a given build, but not across
  builds.
- Hidden tests check behavior only. They do not grade code style.
- The first matrix run used a 450-token step cap. Long file writes were cut off
  and scored as failures. The harness now accepts an action that the token limit
  cut, and the cap is 1200. The `roman` task was re-run on all models with the
  new cap. The table above uses the re-run.

## Reproduce

```bash
python tools/mini-swe-bench.py --models all --steps 6 --max-tokens 1200
python tools/mini-swe-summary.py
```
