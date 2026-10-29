# Split-KV attention: interface contract

Frozen interface between the standalone kernel lab (`splitk-lab/`) and the
llama.cpp integration (`src/jtrefon-turboq`). Both sides must match exactly.

## Scope

D = 256, K and V both q4_0, FP32 accumulation, single query token (decode),
causal mask, GQA with `n_q_heads` divisible by `n_kv_heads`.

## Cache layout

`k_cache` and `v_cache` are the llama.cpp ggml tensors after the `permute`
that `ggml_cuda_flash_attn_ext` already applies: row-major by KV head, then by
sequence position, then by block:

```
index(head, pos, block) = ((head * n_kv) + pos) * (D / 32) + block
```

Each element is a `block_q4_0` (2 bytes scale `d` as `half`, 16 bytes of
packed nibbles), 32 values per block. `D / 32 = 8` blocks per row.

## Partial pass

One CTA per (query head, split). Split `s` owns the KV range
`[s * chunk, min((s + 1) * chunk, n_kv))` where
`chunk = ceil(n_kv / n_splits)`.

```cpp
void splitk_partial_launch(
    const float  * q,             // [n_q_heads][D], FP32, already scaled
    const void   * k_cache,       // q4_0, layout above
    const void   * v_cache,       // q4_0, layout above
    float2       * partial_stats, // [n_splits][n_q_heads]  -> (running max, running sum)
    float        * partial_acc,   // [n_splits][n_q_heads][D]
    int n_q_heads, int n_kv_heads, int D,
    int n_kv, int n_splits,
    cudaStream_t stream);
```

Rules:

- KV head for query head `h` is `h / (n_q_heads / n_kv_heads)`.
- Online softmax with the standard rescaling. `partial_stats` holds
  `(m_i, l_i)` after the split completes, `partial_acc` holds `exp(m_i)`-scaled
  accumulators.
- Empty split (`start >= n_kv`): write `m = -inf`, `l = 0`, zeros.
- Partials are stored as `float`, never `half`.
- Must be safe for `n_kv` not divisible by `n_splits`.

## Merge pass

```cpp
void splitk_merge_launch(
    const float2 * partial_stats,
    const float  * partial_acc,
    float        * out,           // [n_q_heads][D], FP32
    int n_q_heads, int D, int n_splits,
    cudaStream_t stream);
```

Stable reduction: `M = max_i m_i`, `L = sum_i l_i * exp(m_i - M)`,
`out = sum_i acc_i * exp(m_i - M) / L`.

## Scratch

`partial_stats`: `n_splits * n_q_heads * 2` floats.
`partial_acc`:   `n_splits * n_q_heads * D` floats.

At `n_splits = 16`, `n_q_heads = 24`, `D = 256`: 394 KB per layer. Reused per
layer through `ctx.pool()`.

## Integration contract

- New files: `ggml/src/ggml-cuda/fattn-splitk.cu` and `.cuh`.
- Entry point: early return inside `ggml_cuda_flash_attn_ext` in `fattn.cu`
  when `getenv("GGML_FATTN_SPLITK")` is set and all hold:
  `D == 256`, `K->type == GGML_TYPE_Q4_0`, `V->type == GGML_TYPE_Q4_0`,
  `n_kv > 8192`, `Q->ne[1] == 1` (decode), `dst` FP32.
- Any condition failing falls through to the existing vec path, unchanged.
- Scratch from `ctx.pool()`; on allocation failure fall through to vec.
- Default is off. No behaviour change without the environment variable.
