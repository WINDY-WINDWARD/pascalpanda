# Contributors

PascalPanda is maintained by [@WINDY-WINDWARD](https://github.com/WINDY-WINDWARD).

## What helps most

The measurements cover one card, one operating system and one release. These
gaps are the most useful work you can do:

| Task | Why it matters |
|---|---|
| Repeat the sweep on another Pascal card | Proves the result is not one card |
| Repeat it on Linux | Proves the result is not one driver stack |
| Repeat it on a newer llama.cpp release | Shows whether the gap closes |
| Test another architecture at depth | The 5x figure is short context only |
| Test the prefill gap | No one has found its cause |

A single reproducible number is worth more than a long report.

## Report a result

Open an issue with this template:

```text
Card:            GTX 1080 Ti, 11 GB, sm_61
Driver:          582.78
OS:              Windows 11
llama.cpp:       b12977
Build:           official CUDA 12.4 / official Vulkan
Model:           Zaya1.5-8B-Diffusion-Q5_K_M.gguf
Quant:           Q5_K_M
Flags:           -ngl 99 -p 512 -n 128 -r 3 -fa 1 -t 8
CUDA:            pp512 2757, tg128 13.41
Vulkan:          pp512  460, tg128 64.31
Peak VRAM:       9,048 MiB
Notes:
```

Paste the raw `llama-bench` table. Do not retype the numbers.

## Pull requests

1. Open an issue first for anything larger than a fix.
2. Read [AGENTS.md](AGENTS.md). The same rules apply to people.
3. Work in a branch. Do not push to the default branch.
4. Run the checks in `AGENTS.md` under "Definition of done".
5. Keep the diff small. One change per pull request.
6. Write the pull request body in ASD-STE100 Simplified Technical English.

## What this project does not accept

| Item | Reason |
|---|---|
| Model weights or `.gguf` files | Size, and licence of each model |
| llama.cpp binaries or build output | Size, and the release changes |
| Log files | Large, and often contain a local path |
| API keys, tokens or LAN keys | Never in git |
| A benchmark result with no raw output | A claim is not evidence |
| A change that loads two models at once | The card has 11 GB |

## Style

All documentation and all output use ASD-STE100 Simplified Technical English.

- Descriptive sentences: 25 words or fewer.
- Procedural sentences: 20 words or fewer.
- Active voice. Name the actor.
- No semicolons.
- No marketing words: robust, seamless, powerful, blazing.

## Credit

| Work | Author |
|---|---|
| Inference engine | [llama.cpp](https://github.com/ggml-org/llama.cpp) contributors |
| ZAYA1.5 models | [Zyphra](https://huggingface.co/Zyphra) |
| Panda icon | [Twemoji](https://github.com/jdecked/twemoji), CC-BY 4.0 |
| Backend measurements | WINDY-WINDWARD |

## Licence

Contributions are accepted under the MIT licence in [LICENSE](LICENSE).
