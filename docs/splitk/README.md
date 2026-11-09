# Split-KV experiment archive

Source checkout removed on 2026-11-10 to reclaim disk space.

- Upstream: `jtrefon/llama.cpp-turboq-mtp`
- HEAD at removal: `4efd34b` (branch `master`, in sync with origin)

## Contents

- `v2-experiment.patch` — diff of the 4 modified files:
  - `common/CMakeLists.txt`
  - `ggml/src/ggml-cuda/CMakeLists.txt`
  - `ggml/src/ggml-cuda/fattn.cu`
  - `src/CMakeLists.txt`
- `untracked/` — the 4 new files, kept with their original relative paths:
  - `ggml/src/ggml-cuda/fattn-splitk.cu`
  - `ggml/src/ggml-cuda/fattn-splitk.cuh`
  - `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iso3-iso3.cu`
  - `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-planar3-planar3.cu`

## Restore

1. Clone `https://github.com/jtrefon/llama.cpp-turboq-mtp` and check out `4efd34b`.
2. Apply the patch: `git apply v2-experiment.patch`.
3. Copy the files in `untracked/` into the clone at the same relative paths.
4. Build with CMake and CUDA. See `docs/splitk-interface.md` for the kernel contract.
