# Workflow test: Qwen3.8-27B builds a web page through OpenCode

Model: `Qwen3.8-27B-UD-IQ2_XXS` (2.06 bpw), llama.cpp b11981, 128k context, q4_0 KV,
`-ngl 99`, GTX 1080 Ti. Harness: OpenCode 2.1.3 with a custom OpenAI-compatible
provider pointing at the local server.

## Setup

`opencode.json` in the test directory:

- `package: @opencode/ai/providers/openai-compatible`, `baseURL: http://127.0.0.1:8080/v1`
- `chat_template_kwargs.enable_thinking = false`
- sampling: `temperature 0.7`, `top_p 0.8`, `presence_penalty 1.5`, `top_k 20`, `min_p 0`
- permissions: edit allowed, shell denied

## Thinking settings (the first blocker)

Qwen3.8-27B ships with `reasoning_effort = "xhigh"` by default. Three server
configurations were measured with a trivial prompt:

| Server configuration | Result |
|---|---|
| default (xhigh, budget -1) | never finished a page task, 37 min, **0 files** |
| `--reasoning-effort low --reasoning-budget 1024` | thinking capped at 42 chars, but **content empty** (2 completion tokens) |
| `chat_template_kwargs.enable_thinking = false` | correct answer in 2 completion tokens, and tool calls still work |

Conclusion: on this model and template, a capped thinking budget produces an
empty final answer, so the harness must run with thinking off. Sampling follows
the model card's non-thinking recommendation.

## Run results

| Run | Configuration | Wall time | Outcome |
|---|---|---|---|
| 1 | thinking on, defaults | 37 min | nothing produced, looped in thinking |
| 2 | thinking off, no stop instruction | 25 min (watchdog) | `index.html` produced, one self-found bug fixed, then looped re-verifying with the browser |
| 3 | thinking off, explicit "write once then stop" | 15 min (watchdog) | stalled during prompt processing, no file |

Server-side totals for run 2: 52 requests, 29,343 output tokens,
1,552.8 s of decode = **18.9 tok/s average**, 467.2 s of prefill over
20,796 tokens = **44.5 tok/s** (prefill degrades with depth).

Run 3's stall is explained by the log: the agent prompt is ~20k tokens, so one
turn costs about 5.5 minutes of prefill at 60 tok/s before the first token.

## Artifact evaluation

`index.html`: 11,486 bytes, 352 lines, single file, no external requests.

Requirements coverage, by static inspection:

| Requirement | Status |
|---|---|
| 4+ pets with name, age, breed, bio | pass (4 pets) |
| Inline SVG portraits | pass, but weak: four near-identical blobs differentiated only by background colour and minor path tweaks |
| Card stack with pointer drag | **broken** |
| Like / Nope buttons | pass |
| Match animation | pass |
| Arrow keys | pass |
| Empty state + restart | pass |
| Dark theme, rounded cards, shadows, transitions | pass, competently done with CSS variables |

### The bug it shipped

```js
let currentDragCard = null;      // declared
...
function onPointerDown(e) {
  dragging = true;
  pointerStart = { x: e.clientX, y: e.clientY };
  currentDragCard.style.transition = "none";   // dereferences null
```

`currentDragCard` is never assigned anywhere in the file. The first
`pointerdown` throws `TypeError`, so drag-to-swipe does not work at all.
The model's own browser test used `ArrowRight` only, so it never exercised
the pointer path and reported no errors.

## What this says about the model

Strengths: it followed a written spec closely, produced a single self-contained
file, chose sensible structure (CSS variables, card factory, z-index stacking),
and it spontaneously reviewed its own output and fixed a real ordering bug
(`matchedPet()` after `cards.shift()`).

Weaknesses: artwork quality is superficial, the pointer path was never
exercised, and it enters long verification loops with no self-termination. With
the xhigh default and a thinking budget it produces nothing at all.

## Cost of the harness, not the model

The dominant latency is prefill of the agent's system prompt, not generation.
At 60 tok/s prefill, each fresh turn pays minutes before the first token. A
smaller harness prompt or prompt caching across turns matters more than decode
speed for this workload.
