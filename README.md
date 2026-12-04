# Qwen4-35B-A3B — Fastest Day-0 Recipes for Mac Studio & NVIDIA DGX Spark

Measured, zero-contention Day-0 serving recipes for **`Qwen/Qwen4-35B-A3B`** (35B MoE, 3B active, + 20B n-gram embedding table, 131K context, Thinking ON & OFF, tool calling verified).

We benchmarked `oMLX 0.8.5`, `llama.cpp` (Metal & CUDA SM121), `mlx-lm` PR `#2140`, and `lmsysorg/sglang:qwen4` (NVFP4 & FP8 ± NEXTN MTP) across a **Mac Studio M4 Max (128 GB)** and a **single NVIDIA DGX Spark GB10 (128 GB)**. This repo publishes the **two clear winners** — one per machine — including the Day-0 fixes required to make them run cleanly.

![Mac Studio Qwen4-35B-A3B Speed Ladder](assets/mac-speed.png)

---

## Verified Decode Speeds (131K Context, Single-Server Zero-Contention)

### Winner #1 — Mac Studio M4 Max (128 GB): `oMLX 0.8.5` + MTP

| Engine & Quant | Weights | Thinking ON | Thinking OFF | Tool Probe |
|---|---:|---:|---:|:---:|
| **`oMLX 0.8.5` · `oQ4e-mtp` (4-bit + MTP)** | **35.2 GB** | **173.8 tok/s** *(peak 198.0)* | **170.7 tok/s** | **PASS** |
| **`oMLX 0.8.5` · `oQ6e-mtp` (6-bit + MTP)** | **48.7 GB** | **158.4 tok/s** | **159.3 tok/s** | **PASS** |
| `llama.cpp` Metal · `Q4_K_M + MTP Q4` | 35.8 GB | 102.9 tok/s | 105.9 tok/s | PASS |
| `llama.cpp` Metal · `Q4_K_M` (no MTP) | 35.2 GB | 80.5 tok/s | 84.3 tok/s | PASS |
| `mlx-lm` PR `#2140` · `oQ4e` (no MTP) | 35.2 GB | 67.5 tok/s | 67.3 tok/s | FAIL |
| `mlx-lm` PR `#2140` · `oQ6e` (no MTP) | 48.7 GB | 59.6 tok/s | 61.7 tok/s | FAIL |

**Real-world visual build check:** `oMLX 0.8.5` (`oQ6e-mtp`, `xhigh` thinking, uncapped) built our Classic Voxel Pagoda Three.js scene (`SHA-256: ff77a19d`) on the **first try untouched with 0 JS/WebGL errors** in **7m 40s** (58,156 tokens @ **127.5 tok/s**).

**Two Day-0 gotchas fixed in [`mac-studio-omlx/setup_and_serve.sh`](mac-studio-omlx/setup_and_serve.sh):**
1. **Missing `xgrammar` in Homebrew `omlx 0.8.5`:** Qwen4's remote tokenizer code imports `xgrammar`, causing `HTTP 409 Conflict` on every request until you run:
   ```bash
   /opt/homebrew/Cellar/omlx/0.8.5/libexec/bin/python -m pip install xgrammar
   ```
2. **Per-model settings required in `~/.omlx/model_settings.json`:** Both `"trust_remote_code": true` and `"mtp_enabled": true` must be enabled per Qwen4 model entry (`oQ4e-mtp`, `oQ6e-mtp`) or requests fail with `HTTP 409`.

---

### Winner #2 — NVIDIA DGX Spark GB10 (128 GB, Single Node): `llama.cpp` CUDA SM121 + `draft-mtp`

| Engine & Quant | Weights | Thinking ON | Thinking OFF | Tool Probe |
|---|---:|---:|---:|:---:|
| **`llama.cpp` CUDA · `Q4_K_M + MTP Q8`** | **~36 GB** | **85.8 tok/s** | **88.7 tok/s** | **PASS** |
| **`llama.cpp` CUDA · `Q6_K + MTP Q8`** | **~51 GB** | **77.7 tok/s** | **77.7 tok/s** | **PASS** |
| **`llama.cpp` CUDA · `Q8_0 + MTP Q8`** | **~60 GB** | **68.0 tok/s** | **67.8 tok/s** | **PASS** |
| `llama.cpp` CUDA · `Q4_K_M` (no MTP) | ~35 GB | 59.9 tok/s | 61.4 tok/s | PASS |
| `SGLang :qwen4` · `NVFP4 + NEXTN MTP` | 44 GB | 57.7 tok/s | 59.1 tok/s | PASS |
| `SGLang :qwen4` · `FP8 + NEXTN MTP` | 57 GB | 56.4 tok/s | 59.3 tok/s | PASS |
| `SGLang :qwen4` · `NVFP4` (no MTP) | 44 GB | 30.1 tok/s | 30.4 tok/s | PASS |

**Why `llama.cpp` CUDA SM121 won Day-0 on Spark:**
- Even at full **`Q8_0`**, `llama.cpp` + `draft-mtp` (**68.0 tok/s ON**) beats `SGLang :qwen4` with NEXTN MTP on both **NVFP4** (`57.7`) and **FP8** (`56.4`), starts in seconds (no 8–10 minute cold FlashInfer/CUTLASS JIT compile), and passes tool calling out of the box.
- Enabling the separate MTP draft model (`--spec-type draft-mtp --spec-draft-model mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 3`) adds **+43% decode speed** on Spark.

See [`dgx-spark-llamacpp/build_and_serve.sh`](dgx-spark-llamacpp/build_and_serve.sh) for the complete SM121 build + download + serve script.

---

## Honest Notes & Limitations

- **`mlx-lm` PR `#2140` (`jundot/mlx-lm@qwen4-moe`):** Runs cleanly once `xgrammar` is installed, but currently has no MTP acceleration and failed our OpenAI tool-call probe — use `oMLX 0.8.5` on Apple Silicon instead.
- **`SGLang` (`lmsysorg/sglang:qwen4`):** Works with `NEXTN` MTP (`--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`), nearly doubling NVFP4 speed (`30.1` → `57.7 tok/s` ON), and needs a persistent JIT cache (`-v $HOME/.cache/sglang-jit:/root/.cache`) to avoid 8–10m SM121 cold compiles. Better suited for high-concurrency batching than single-user speed.
- **`vLLM` & `TensorFold`:** As of Dec 3, 2026 (`Day 0`), official vLLM Qwen4 PR `#71659` is still open and TensorFold `1.3.8` does not yet ship official Qwen4 support.

---

## Credits

- **Model weights:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- **Apple Silicon engine & oQe MLX quants:** Jundot & [oMLX 0.8.5](https://github.com/jundot/omlx), [`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp), [`mlx-community/Qwen4-35B-A3B-oQ6e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ6e-mtp)
- **GGUF weights & CUDA/Metal engine:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (PR `#33626`, commit `59b7165`) & [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
- **Additional baselines tested:** `SGLang` (`lmsysorg/sglang:qwen4`, PR `#55182`) & `RadixArk/Qwen4-35B-A3B-NVFP4`

Benchmarked & published by [Raul Wesche / wesche.com/lab](https://wesche.com/lab).
