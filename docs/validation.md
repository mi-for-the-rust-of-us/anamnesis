# Validation & tested models

<!-- Last updated: 2026-12-19, anamnesis v0.7.12 + Phase 7.13 (unreleased) -->

The evidence behind anamnesis's correctness, performance, and robustness claims —
the per-scheme cross-validation tables, the conversion / parsing benchmarks, the
peak-heap assertions, and the untrusted-input hardening timeline. The
[README](../README.md) carries the summary; this is the detail.

> **Validation provenance (v0.6.4):** "Cross-validated" below means the expected
> output comes from the **canonical library's own code** — `bitsandbytes`
> (`dequantize_4bit` / `int8_vectorwise_dequant`), AutoAWQ (`unpack_awq` +
> `reverse_awq_order`), GPTQModel (`dequantize_weight` + its v1→v2 zero-point
> conversion), PyTorch's native fp8 cast, and `gguf-py`'s `dequantize` — never a
> hand-rolled reimplementation of the formula. v0.6.4 adopted this rule after
> dogfooding in candle-mi exposed a circularly-validated nibble-order bug (full
> post-mortem: `docs/dogfooding-feedbacks/bnb-nibble-order-and-circular-fixture-validation.md`,
> internal, not tracked in the repo) and fixed three real defects (BnB nibble
> order, BnB double-quant `nested_offset`, AWQ GEMM interleave). The "vs PyTorch"
> speed columns are historical CPU-PyTorch timings (pre-v0.6.4 baselines); they
> document throughput, not correctness.

## Contents

- [Dequantization](#dequantization) — FP8 · GPTQ · AWQ · BitsAndBytes · NVIDIA NVFP4 · GGUF block-quant
- [Quantization (Lethe)](#quantization-lethe--phase-5)
- [Format conversion pipeline](#format-conversion-pipeline-phase-6-v060)
- [Whole-model throughput](#whole-model-throughput-phase-7--72) — thread scaling · vs `gguf-py`
- [Parsing & inspection](#parsing--inspection)
- [Performance & peak-heap validation](#performance--peak-heap-validation-phase-65)
- [Robustness hardening timeline](#robustness-hardening-timeline)

## Dequantization

### FP8

Cross-validated against PyTorch's native fp8→f32 cast on 7 real FP8 models from 5 quantization tools. Bit-exact output (0 ULP difference). Auto-vectorized: SSE2 on any x86-64, AVX2 with `target-cpu=native`.

| Model | Quantizer | Scheme | Scales | vs PyTorch (AVX2) |
|---|---|---|---|---|
| EXAONE-4.0-1.2B-FP8 | LG AI | Fine-grained | BF16 | 6.0x faster |
| Qwen3-1.7B-FP8 | Qwen | Fine-grained | BF16 | 3.9x faster |
| Qwen3-4B-Instruct-2507-FP8 | Qwen | Fine-grained | F16 | 3.0x faster |
| Ministral-3-3B-Instruct-2512 | Mistral | Per-tensor | BF16 | 9.7x faster |
| Llama-3.2-1B-Instruct-FP8 | RedHat | Per-tensor | BF16 | 3.9x faster |
| Llama-3.2-1B-Instruct-FP8-dynamic | RedHat | Per-channel | BF16 | 2.7x faster |
| Llama-3.1-8B-Instruct-FP8 | NVIDIA | Per-tensor | F32 | 6.3x faster |

### GPTQ

Cross-validated against GPTQModel's own dequant pipeline (`TorchLinear.dequantize_weight` + its loader-side v1→v2 zero-point conversion) on 4 real GPTQ models from 2 quantizers (AutoGPTQ, GPTQModel). Bit-exact output (0 ULP difference). Loop fission for full AVX2 vectorization. `remember` emits the standard `nn.Linear` `[out_features, in_features]` orientation (transposed from the GEMM-native packed layout, the same `.T` GPTQModel's `dequantize_model` applies) — pinned by the orientation contract tests in `tests/remember_orientation.rs` (v0.6.5).

| Model | Quantizer | Bits | vs PyTorch (AVX2) |
|---|---|---|---|
| Falcon3-1B-Instruct-GPTQ-Int4 | AutoGPTQ | 4 | 6.5x faster |
| Llama-3.2-1B-Instruct-GPTQ | AutoGPTQ | 4 | 12.2x faster |
| Falcon3-1B-Instruct-GPTQ-Int8 | AutoGPTQ | 8 | 7.0x faster |
| Llama-3.2-1B-gptqmodel-8bit | GPTQModel | 8 | 7.9x faster |

### AWQ

Cross-validated against AutoAWQ's own unpack + reorder (`packing_utils.unpack_awq` + `reverse_awq_order`, including the GEMM nibble interleave `[0, 2, 4, 6, 1, 3, 5, 7]`) on 2 real AWQ models. Bit-exact output (0 ULP difference). 4-bit only — AutoAWQ's GEMM format defines no other width, so anamnesis rejects the rest rather than guess an interleave. Loop fission for full AVX2 vectorization. `remember` emits the standard `nn.Linear` `[out_features, in_features]` orientation (transposed from the GEMM-native packed layout) — pinned by the orientation contract tests in `tests/remember_orientation.rs` (v0.6.5).

| Model | Quantizer | Bits | vs PyTorch (AVX2) |
|---|---|---|---|
| llama-3.2-1b-instruct-awq | AutoAWQ | 4 | 5.7x faster |
| Falcon3-1B-Instruct-AWQ | AutoAWQ | 4 | 4.7x faster |

### BitsAndBytes

Cross-validated against real `bitsandbytes` (`functional.dequantize_4bit` / `int8_vectorwise_dequant`) on 7 real BitsAndBytes models across 4 architecture families (NF4, FP4, double-quant incl. the `nested_offset` absmax recovery, INT8). Bit-exact output (0 ULP difference). Loop fission for AVX2 on NF4/FP4; single-pass AVX2 on INT8 (`vpmovsxbd` → `vcvtdq2ps` → `vmulps`).

| Model | Format | Elements | vs PyTorch (AVX2) |
|---|---|---|---|
| Llama-3.2-1B-Instruct-bnb-nf4 | NF4 | 4,096 | 21.8x faster |
| Llama-3.2-1B-BNB-FP4 | FP4 | 4,096 | 18.0x faster |
| Llama-3.2-1B-Instruct-bnb-nf4-double-quant | NF4 double-quant | 4,096 | 54.0x faster |
| Llama-3.2-1B-BNB-INT8 | INT8 | 65,536 | 1.2x faster |

> **Note:** INT8 speedup is modest because the operation is trivially simple (`i8→f32→multiply`). Both PyTorch and anamnesis are near memory bandwidth limits at ~0.7–0.8 ns/element. The AVX2 hot loop is fully vectorized — the 1.2× reflects the inherent ceiling, not a missed optimization.

### NVIDIA NVFP4 (ModelOpt safetensors)

Behind the `nvfp4` feature (Phase 7.10). Cross-validated against NVIDIA's own `modelopt` (`NVFP4QTensor.dequantize`, 0.47.0; the checkpoint was written by 0.37.0, whose `dequantize` is identical apart from the import path of its unused GPU fast path) on a real layer: the first 16 rows of `model.layers.0.self_attn.q_proj` of `nvidia/Llama-3.1-8B-Instruct-NVFP4`, kept in its original layout. Bit-exact at `F32` and 0 `ULP` at `BF16`, through the kernel and through the public `parse_bytes` → `remember` path. The `F32` comparison was checked to have teeth: multiplying the value by the block scale before the per-tensor scale instead of after, swapping the nibble order, or storing `-0.0` for the "negative zero" code each fail it.

| Model | Tensor | Elements | vs `modelopt` (one thread) |
|---|---|---|---|
| Llama-3.1-8B-Instruct-NVFP4 | `q_proj`, rows 0–15 | 65,536 | 21x faster (15.1 µs against 317.7 µs, medians) |

> **Note:** measured in WSL2 for both sides, 20 warm-up and 200 timed calls (`bench_nvfp4_kernel` in `tests/cross_validation_nvfp4.rs` against `tests/fixtures/nvfp4_reference/time_modelopt.py`). As a check against the model's actual weights rather than against `modelopt`, the whole `q_proj` (4096 × 4096) dequantised by `amn remember` tracks the original `BF16` Llama-3.1-8B-Instruct tensor with a least-squares scale of 0.997 and a correlation of 0.9960; the remaining 9 % relative error is what 4-bit `E2M1` costs. Without the `nvfp4` feature such a checkpoint is still recognised and refused by name; until Phase 7.10 it was misread as fine-grained `FP8`.

### GGUF block-quant

Cross-validated, as of Phase 4.5, against the `gguf` Python package (`ggml-org` reference, mirrors `ggml-quants.c`) on **22 block-quant kernels** from 4 real models (bartowski SmolLM2-135M-Instruct, TheBloke TinyLlama-1.1B-Chat, bartowski Mistral-7B-Instruct-v0.3, bartowski Qwen2.5-0.5B-Instruct) plus 3 synthetic fixtures (`TQ1_0` / `TQ2_0` / `MXFP4` — only ~15 BitNet-derivative GGUFs ship the `TQ*` types on HuggingFace, and mainstream `MXFP4` only ships inside the 11 GB `gpt-oss-20b` upload, so a deterministic random tensor is the practical fixture source). Bit-exact output (0 ULP difference). Feature-gated behind `gguf`.

**Phase 7.10 added `NVFP4`, `Q1_0` and `Q2_0`, so 25 of 25 production block types are cross-validated.** Upstream `ggml` introduced the three in 2026 ([issue #15](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/15)). `gguf-py` cannot quantise any of them and, at `37b53fd`, could not dequantise `Q1_0` or `Q2_0` (it can since `1b6935b`, and agrees with the C), so their goldens come from ggml's own C (`quantize_row_*_ref` and `dequantize_row_*` at llama.cpp `37b53fd`, through `tests/fixtures/gguf_reference/ggml_ref/`): synthetic fixtures for all three, plus a slice of a real `NVFP4` tensor from `distaste447/zeta-2.1-NVFP-GGUF`, the file the issue was found on. Where `gguf-py` does implement a type, it and the C must agree before a fixture is written. The generator now applies that check to **every** fixture, and regenerating the 22 earlier ones reproduced each byte for byte with every golden equal to ggml's C: an independent confirmation of each `GGUF` kernel shipped since v0.4.

**Phase 7.11 added `F8_E4M3` (`ggml_type` 43, llama.cpp `1b6935b`), so 26 of 26 production quantised types are cross-validated.** One `OCP` `E4M3FN` byte per element with no scale, so the fixture is exhaustive: all 256 codes, tiled to 1061 elements to cover both the kernel's 256-element runs and its ragged tail. The golden is ggml's own `dequantize_row_f8_e4m3`, and `gguf-py`'s dequantisation agrees with it bit for bit. anamnesis matches at 0 `ULP` in `BF16` and bit for bit in `F32`; the one bit that differs is the sign of `NaN` (ggml returns a positive `NaN` for both `NaN` codes, anamnesis keeps the sign, as its safetensors `FP8` path does), which `OCP` leaves to the implementation and the comparison does not count. The C harness moved to `1b6935b` for this, and all 27 `GGUF` goldens that predate it were re-checked there: the 25 with a local source regenerated byte for byte, and the two `zeta-2.1` ones were checked from their committed bytes. Planting a one-bit error in either of the kernel's two loops fails the test on exactly the elements that loop writes (1024 and 37). Real weights are covered too: the 256 × 256 slice of `RedHatAI/Llama-3.2-1B-Instruct-FP8` `layers.0.mlp.down_proj` that the `FP8` suite already carries, a per-tensor-scaled `FP8` weight of exactly the kind llama.cpp's converter keeps as `F8_E4M3`, matches ggml's C at 0 `ULP`.

A preserved `FP8` weight carries a per-tensor scale too: llama.cpp's converter keeps it as `F8_E4M3` and writes the checkpoint's `weight_scale` beside it as `<stem>.scale`, one value or one per expert, the layout `NVFP4` uses. `remember` and `convert` fold it under the same rule. That fold is cross-validated on a second fixture: all 256 codes over three experts of 427 elements each (no expert boundary falls on the kernel's 256-element runs), golden = ggml's C decode times each expert's `f32` scale, through `convert_bytes`, exact at `F32` and `BF16` apart from `NaN` sign. Applying the first scale to every expert fails it on 840 of 1281 values. The same fold on the real Llama slice with its own `weight_scale` matches two independent references at once: ggml's C decode times the scale, and `PyTorch`'s `weight.float() * scale.float()` from the `FP8` suite, which agree bit for bit.

`NVFP4` has a second, per-tensor scale stored as a separate `<stem>.scale` tensor, which `remember` and `convert` fold into the weight (and, since Phase 7.11, so does a scaled `F8_E4M3` weight; see below). That fold is cross-validated too: the real slice times its tensor's scale, through `convert_bytes`, matches `gguf-py`'s dequantisation times the same `f32` scale at 0 `ULP`. On the whole `zeta-2.1` model the folded weights track zed-industries' original `BF16` checkpoint with a least-squares scale of 0.995 to 0.998 and a correlation of 0.9955, the gap being 4-bit `E2M1` quantisation itself.

**Phase 7.13 added `PTQ1_0` (`ggml_type` 143, llama.cpp `dc93509`), so 27 of 27 production quantised types are cross-validated.** `TQ1_0`'s base-3 packing in 128-element blocks of 28 bytes, ternary weights with one `f16` scale (1.75 bpw), found by the weekly drift job the day after upstream merged it. `prism-ml/Ternary-Bonsai-2-27B-gguf` already ships one, so the type has three fixtures, each with a job: a slice of that model's `output.weight` (revision `839bd57`, written by Prism's fork before the merge, and every one of its `qs` and `qh` bytes is one a `PTQ1_0` encoder writes, so the file is consistent with the merged layout, not only decodable); a seeded synthetic slice, on which ggml's C quantiser and `gguf-py`'s write the same bytes; and an exhaustive table, every `qs` and `qh` byte value under 15 scales no quantiser writes (`±0`, subnormals, `±1`, `±max`, `±inf`, three `NaN`s), 16 384 elements. All three match ggml's own `dequantize_row_ptq1_0` at 0 `ULP` in `BF16` and bit for bit in `F32`, and `gguf-py` agrees with the C on all three. The tests have teeth: swapping the kernel's two `qs` chunks, emitting the digits byte by byte, or swapping the two `qh` bytes fails all three fixtures, and writing a zero digit as `+0.0` instead of `0 × d` fails only the exhaustive one (on 2 701 elements), which is why it exists. The C harness moved to `dc93509` for this, and every `GGUF` golden that predates it was re-checked there: all 31 re-decoded by the C equal their committed `F32` bit for bit, and a full regeneration reproduced every one it can reach (all but the two `zeta-2.1` ones, whose model is not kept locally) byte for byte.

**Since v0.7.3 this is verified at full `f32` width, which it never was before.** Every earlier GGUF cross-validation rounded the reference to `BF16` before comparing, discarding 16 mantissa bits: a kernel could have associated its arithmetic differently from `gguf-py` (`(d·sc)·q` against `d·(sc·q)`, or a contraction on a `d·q - dmin·m` line) and every fixture would still have passed. The fixtures now carry an `f32` golden alongside the `BF16` one, and **all 27 kernels match it exactly, with no tolerance** (`F8_E4M3` apart from the sign of `NaN`, as above) — so the "0 ULP" claim is now against the reference *as the reference computes it*, not merely against the reference rounded to the width anamnesis happened to emit.

The comparison was shown to have teeth rather than assumed to: **76.5 %** of the 1 441 792 reference values (1 102 549 of them) carry mantissa bits `BF16` cannot represent, and flipping a single mantissa bit in one golden fails exactly one element of 65 536 at 1 `ULP` while the `BF16` comparison stays green. Both goldens come from `gguf-py`; the `BF16` one is never derived by rounding the `f32` one in Rust, which would compare anamnesis against its own arithmetic.

| Kernel | Fixture | anamnesis (µs) | `gguf-py` (µs) | Speedup |
|---|---|---:|---:|---:|
| Q4_0 | SmolLM2-135M | 19.3 | 237.7 | 12.3× |
| Q4_1 | SmolLM2-135M | 21.0 | 245.6 | 11.7× |
| Q5_0 | TinyLlama-1.1B | 11.7 | 412.2 | 35.2× |
| Q5_1 | SmolLM2-135M | 19.9 | 414.1 | 20.8× |
| Q8_0 | SmolLM2-135M | 12.5 | 88.9 | 7.1× |
| IQ4_NL | SmolLM2-135M | 22.0 | 412.6 | 18.8× |
| Q2_K | TinyLlama-1.1B | 35.5 | 288.8 | 8.1× |
| Q3_K | SmolLM2-135M | 21.0 | 431.9 | 20.6× |
| Q4_K | SmolLM2-135M | 17.2 | 282.0 | 16.4× |
| Q5_K | SmolLM2-135M | 14.5 | 422.1 | 29.1× |
| Q6_K | SmolLM2-135M | 11.4 | 380.4 | 33.4× |
| IQ4_XS | SmolLM2-135M | 25.2 | 514.5 | 20.4× |
| IQ2_XXS | Mistral-7B-v0.3 | 141.6 | 640.9 | 4.5× |
| IQ2_XS | Mistral-7B-v0.3 | 156.7 | 659.5 | 4.2× |
| IQ2_S | Qwen2.5-0.5B | 147.4 | 650.6 | 4.4× |
| IQ3_XXS | Mistral-7B-v0.3 | 151.1 | 672.2 | 4.4× |
| IQ3_S | Mistral-7B-v0.3 | 49.7 | 685.2 | 13.8× |
| IQ1_S | Mistral-7B-v0.3 | 34.9 | 462.4 | 13.2× |
| IQ1_M | Mistral-7B-v0.3 | 39.5 | 570.8 | 14.5× |
| TQ1_0 | synthetic | 10.6 | 261.5 | 24.7× |
| TQ2_0 | synthetic | 8.8 | 205.4 | 23.3× |
| MXFP4 | synthetic | 15.2 | 429.5 | 28.3× |
| NVFP4 | zeta-2.1 (real) | 16.6 | 486.1 | 29.3× |
| NVFP4 | synthetic | 16.6 | 471.5 | 28.4× |
| Q1_0 | synthetic | 14.6 | 89.0 | 6.1× |
| Q2_0 | synthetic | 14.5 | 328.9 | 22.7× |
| F8_E4M3 | Llama-3.2-1B-Instruct-FP8 (real) | 27.4 | 1322.3 | 48.3× |
| PTQ1_0 | Ternary-Bonsai-2-27B (real) | 10.4 | 501.9 | 48.3× |
| PTQ1_0 | synthetic | 10.5 | 293.7 | 28.0× |

> **How these were measured (2026-12-19).** Both sides dequantise the same 65,536-element fixture with one protocol: 20 warm-up calls, then 200 timed calls in one process, repeated in five passes per side, alternating; the table gives each side's **best-of-5 median** (the lowest of the five per-pass medians). anamnesis: release build, `target-cpu=native`, `BF16` output (`tests/bench_gguf_table_adhoc.rs`). `gguf-py`: llama.cpp `dc93509`, NumPy 2.5.5, Python 3.14, `float32` output, which is wider (`tests/fixtures/gguf_reference/time_gguf_py.py`). One after the other on an x86-64 Windows machine (Ryzen 9 5950X, RAM at its rated 3200 MT/s), idle but for desktop applications:
>
> ```text
> $env:RUSTFLAGS = "-C target-cpu=native"
> cargo test --release --features gguf --test bench_gguf_table_adhoc -- --ignored --nocapture
> $env:RUSTFLAGS = $null
> python tests/fixtures/gguf_reference/time_gguf_py.py
> ```
>
> **These replace an older table that could not be reproduced.** Its figures were single cold calls timed inside the cross-validation tests, which run in parallel threads by default, so a kernel could be timed while its neighbours competed for the same cores; several moved by 2× or more against today's numbers in both directions. `Q8_1` and `Q8_K` are internal `llama.cpp` activation quant types, not shipped as model weights, and are covered by unit tests only. The `IQ2_*` and `IQ3_XXS` kernels are the slowest relative to `gguf-py` (4.2× to 4.5×): their pass 1 is a lattice-codebook gather with per-element sign handling, the case the auto-vectoriser cannot remove ([Experiment 10](perf-experiments.md)).
>
> **Re-measured in full for Phase 7.11 (2026-11-07), not patched.** Adding the `F8_E4M3` row alone would have put two sessions in one table, and today's controls did not reproduce the 2026-10-01 figures (`Q8_0` 11.8 µs against 17.7, `IQ1_M` 36.9 against 27.3 on anamnesis's side). A paired check (`benches/ab.rs`, 10 runs, on the real fixture bytes) put both kernels at or below v0.7.10's time (`IQ1_M` -4.46 %, `Q8_0` -0.45 %), so the drift is the session, not the code. Best-of-5 replaced the single pass because one pass can land in a state where the first few fixtures of the process run about 2× slow (two passes in five on the day), which moved with the code around the loop, not with time or input alignment. `gguf-py` gained `Q1_0` and `Q2_0` dequantisers between `37b53fd` and `1b6935b`, so those rows now have a ratio; both agree with ggml's C. The `F8_E4M3` row is real weights, the per-tensor-scaled `FP8` slice llama.cpp's converter keeps as `F8_E4M3`, timed without the fold.
>
> **Re-measured in full again for Phase 7.13 (2026-12-19), for the same reason.** Against 2026-11-07, 26 of the 27 earlier rows were slower on anamnesis's side, by a median of +6.4 %, and `gguf-py`'s rows moved by a median of +5.9 %: two unrelated implementations shifting together is the machine, not the code, and the paired check of Phase 7.13 ([Experiment 22](perf-experiments.md)) found no change of even 1 % on `Q4_K`, `NVFP4`, `Q1_0`, `Q2_0` or `F8_E4M3` against v0.7.12. The exception is `Q5_K`, 26 % faster than its 2026-11-07 figure, whose five passes ranged from 14.5 to 20.9 µs, so the earlier 19.6 µs is within its own spread. The process-start effect described above recurred: `bonsai2_ptq1_0`, now the first fixture of each pass, ran at 39.8 and 41.5 µs in two passes of five and at 10.4 to 10.6 µs in the other three. The two `PTQ1_0` rows take anamnesis the same time on real and synthetic bytes (10.4 and 10.5 µs), while `gguf-py` takes 501.9 µs on the real slice against 293.7 µs on the synthetic one.

> **Limitations (peak heap):** Whole-model dequantisation via `ParsedModel::remember` or `amn remember model.gguf -o out.safetensors` retains every dequantised tensor in heap memory simultaneously until the underlying `safetensors::serialize_to_file` call returns. Peak heap is `O(total_BF16_output_size)` ≈ `2 × n_parameters` bytes — comfortable for **≤7 B** models on a 32 GB system, **tight at 13 B**, **OOMs at 70 B+**. The single-tensor kernel `dequantize_gguf_blocks_to_bf16` is already streaming (O(one block)); the orchestrator-level streaming output path is planned for Phase 10 — see [ROADMAP.md](../ROADMAP.md).

## Quantization (Lethe — Phase 5)

The inverse direction. Phase 5 ships the `lethe` namespace alongside `remember`: `encode_bnb4` / `encode_bnb4_double_quant` / `encode_bnb_int8` plus the bit-exact `round_trip` validation harness. Cross-validated against real `bitsandbytes` on **7 fixtures across 4 architecture families** (Llama 3.2 / Qwen3 / Qwen2.5 / Phi-3.5): every fixture round-trips **byte-exact** (0 byte diffs) against the original `bitsandbytes`-quantised on-disk bytes — including the high-nibble-first packing order and the double-quant `nested_offset` (both fixed in v0.6.4).

| Fixture | Format | Elements | Byte-exact round-trip | vs PyTorch quantize (CPU) |
|---|---|---|---|---|
| Llama-3.2-1B-Instruct-bnb-nf4 | NF4 plain | 4,096 | ✓ 0 / 2048 | 0.22× (slower) |
| Llama-3.2-1B-BNB-FP4 | FP4 plain | 4,096 | ✓ 0 / 2048 | 0.24× (slower) |
| Llama-3.2-1B-Instruct-bnb-nf4-double-quant | NF4 double-quant | 4,096 | ✓ 0 / 2048 | 0.22× (slower) |
| Llama-3.2-1B-BNB-INT8 | INT8 | 65,536 | ✓ 0 / 65536 | 0.03× (32× slower) |
| ema1234/qwen_mcqa_bnb_fp4 | FP4 plain (Qwen3) | 4,096 | ✓ 0 / 2048 | 0.20× (slower) |
| unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit | NF4 double-quant (Qwen2.5) | 4,096 | ✓ 0 / 2048 | 0.18× (slower) |
| unsloth/Phi-3.5-mini-instruct-bnb-4bit | NF4 double-quant (Phi-3.5) | 4,096 | ✓ 0 / 2048 | 0.18× (slower) |

> **Sign-of-zero preservation finding (FP4):** The on-disk `bitsandbytes` Python `FP4` `quant_map` stores `+0.0` at *both* index 0 *and* index 8 — collapsing the `±0` pair. A naive `decode → encode` round-trip would be mathematically impossible under that codebook. Phase 5 introduces a narrow, principled tweak in `dequantize_bnb4_to_bf16`: when a codebook entry is exactly `+0.0` AND the nibble has its high bit set (`nibble & 0x8 != 0`), the emitted `BF16` is `-0.0`. This recovers the sign information `bitsandbytes`' Python decode discards. Arithmetically invisible (both are IEEE 754 zero), affects `0.2 %` of `FP4` elements, no-op for `NF4`. The encoder mirrors the rule with `apply_sign_magnitude_encode_correction`. Confirmed to generalise: the Qwen3 FP4 fixture shows the same `+0.0` / `+0.0` codebook collapse and round-trips byte-exact under the rule.

> **Ecosystem finding (NF4 double-quant):** `hf-fm inspect` HTTP-range probes during cross-architecture candidate selection revealed that **every** non-Llama BnB-NF4 model checked uses double-quant — bitsandbytes' default. Plain NF4 is effectively a Llama-fixture-only phenomenon. Without `encode_bnb4_double_quant` (Step 1c), anamnesis would only encode a tiny corner of real-world BnB-4bit models. Promoted from deferred polish to required Step 1c gate on `v0.5.0`.

> **On the "slower than PyTorch" column:** The encode kernels are 4–6× slower than PyTorch's broadcast-vectorised quantize on `BnB4`, 32× slower on `INT8`. This is expected — PyTorch encode uses a single broadcast tensor op (`(blocks.unsqueeze(-1) - codebook).abs().argmin(dim=-1)`) that vectorises across the whole tensor; the Rust encode loop is currently scalar per element. **Phase 7 (CPU SIMD pass) is the natural target** — this table makes the gap visible. The same loop-fission + `target-cpu=native` infrastructure that gave the decode path its 18–54× wins is the candidate retrofit on the encode side.

## Format conversion pipeline (Phase 6, v0.6.0)

`amn convert <input> --to <target>` routes any v0.6.0-available format pair through a single dispatch. Targets at v0.6.0: `safetensors` (alias `bf16`), `gguf` (unquantised passthrough), `bnb-nf4`. Quantised GGUF targets (`gguf-q4km`, …) land in Phase 6.14 / 7.5 through the same dispatch.

End-to-end runtime, **release build, `target-cpu=native`, single 4096×4096 tensor (32 MiB BF16 or 64 MiB F32) on CPU**, vs the closest Python equivalents (best-of-5 median, PyTorch 2.10.0 with the CPU device, NumPy 2.4, safetensors-py 0.7, gguf-py 0.18, bitsandbytes 0.49.1's CPU kernel):

| Conversion | anamnesis | Python ecosystem default | PyTorch-CPU equivalent |
|---|---:|---:|---:|
| `npz → safetensors` | **11.2 ms** | 75.7 ms (numpy + safetensors-py) — **6.75× faster** | 92.5 ms (torch.from_numpy + safetensors.torch) — **8.24× faster** |
| `pth → safetensors` | **5.7 ms** | — | 29.6 ms (torch.load + safetensors.torch) — **5.18× faster** |
| `safetensors-BF16 → GGUF` | **13.6 ms** | 15.1 ms (gguf-py) — **1.11× faster** | 29.6 ms (safetensors.torch.load + gguf-py) — **2.17× faster** |
| `safetensors-BF16 → BnB-NF4` | **141 ms** | 376.8 ms (bitsandbytes CPU) — **2.67× faster** | — *(bitsandbytes is the PyTorch-native path)* |

> **What "PyTorch-CPU equivalent" means here:** the two non-PyTorch baselines (NPZ via NumPy, GGUF via gguf-py) get a second row that routes the data through `torch.from_numpy` / `safetensors.torch.load_file` before the writer step — the way Python practitioners typically pipeline these formats when they already work in PyTorch tensors. The PyTorch row is consistently 1.2–1.6× slower than the ecosystem default because the extra `torch.from_numpy` / `tensor.numpy()` hop is non-zero work, not because PyTorch is inefficient. We report both so the table is honest about Python's choice space, not just the fastest available Python path.

> **Methodology:** Each row's number is the median of 5 release-mode runs at the same 4096×4096 shape both sides agree on, captured in the `tests/fixtures/convert_reference/*.timing.json` sidecars and re-validated by `t14_perf_vs_python_size_matched` in [`tests/cross_validation_convert.rs`](../tests/cross_validation_convert.rs). Run `cargo test --release --all-features --test cross_validation_convert -- --ignored --nocapture t14` to reproduce on your own machine, and re-generate the sidecars via `tests/fixtures/convert_reference/generate_convert_timings.py`. The 13 byte-exact round-trip tests in the same file (default, not `--ignored`) exercise every conversion pair at small synthetic fixtures so the correctness suite stays fast.

> **Limitations:** The single-tensor `O(input size)` shape of the perf measurement applies only to the convert primitive itself, not to whole-model conversion. Multi-shard models retain every dequantised tensor in heap until `safetensors::serialize_to_file` returns — same constraint as `ParsedModel::remember`, see the GGUF block-quant peak-heap note above. Phase 10 (streaming output) is the planned remedy.

## Whole-model throughput (Phase 7 / 7.2)

The convert table above measures the **convert primitive on one tensor**, and says so in its
Limitations note. This section covers the other axis: **whole-model** dequantisation, where
multi-threading applies and where the comparison against the Python stack is most meaningful.

Release build, `target-cpu=native`, best-of-5 median, AMD Ryzen 9 5950X / Windows 11. Method and
full discussion in [`perf-experiments.md`](perf-experiments.md) Experiment 12.

### Thread scaling — the `GGUF` reader stage (`convert::read_hub`)

| Model | 1 thread | 4 threads (default) | 16 threads |
|---|---:|---:|---:|
| `SmolLM2-135M-Instruct-Q4_K_M` (100.6 MiB) | 103.88 ms | **54.70 ms — 1.90×** | 59.45 ms — 1.75× |
| `tinyllama-1.1b-chat-v1.0.Q5_0` (731.5 MiB) | 694.57 ms | **355.76 ms — 1.95×** | 319.71 ms — 2.17× |

Output is **byte-identical at every thread count** — asserted across `{1, 2, 4, 8, 16}` and the
hardware-resolved default, on 269 MB and 2.2 GB outputs, before any timing is reported.

**Why ~1.9× and not the ~3–4× the safetensors path reaches:** the conversion hub owns one `Vec`
per tensor, which is structurally the `Vec`-per-task case Experiment 11 measured a 2.2× ceiling
for (versus 2.9× for pre-allocated disjoint slices). The reader lands exactly there. Going faster
means redesigning `Hub` toward one contiguous model-wide buffer — a memory-layout change with an
API blast radius — so it is recorded as the known ceiling, not attempted.

**End-to-end `convert()` gains less again — 1.19–1.36× — and that is Amdahl, not a defect.**
Writing the multi-`GiB` output file is ~60 % of the wall clock and is inherently sequential. Quote
the reader figure for the reader and the end-to-end figure for `convert()`; they answer different
questions.

### Whole-model `GGUF` dequantisation vs `gguf-py`

Same fixtures, against [`gguf-py`](https://pypi.org/project/gguf/) 0.18.0 — the only
general-purpose `GGUF` dequantiser on PyPI, `NumPy`-vectorised rather than naive Python loops, and
the library anamnesis is cross-validated against:

| Model | `gguf-py` | anamnesis 1 thread | anamnesis 4 threads |
|---|---:|---:|---:|
| `SmolLM2-135M-Instruct-Q4_K_M` | 2894.6 ms | 103.9 ms — **27.9×** | 54.7 ms — **52.9×** |
| `tinyllama-1.1b-chat-v1.0.Q5_0` | 12031.4 ms | 694.6 ms — **17.3×** | 355.8 ms — **33.8×** |

> **This is not a like-for-like output, and the numbers should not be quoted without it.**
> `gguf-py` returns `float32`; anamnesis returns `BF16` — half the bytes, and the narrower type.
> What is verified is that anamnesis's `BF16` is bit-identical to `gguf-py`'s `float32`
> **correctly rounded to `BF16`** (0 ULP on every kernel; `gguf-py` implements all of them at llama.cpp `dc93509`, and `Q1_0` and `Q2_0`, which it lacked at `37b53fd`, also match ggml's own C), so the two agree on the values and
> differ only in delivered width; both do their block arithmetic in `f32` internally. Since that
> width difference is itself worth ~2× of memory traffic on a bandwidth-bound workload, halving
> `gguf-py`'s time as a generous correction still leaves ~8.7–14× and ~17–26×. The like-for-like
> threading row is the 1-thread column — `gguf-py` is single-threaded.

> **Methodology:** anamnesis numbers from the `#[ignore]`d `hub_scaling_bench` in
> [`src/convert.rs`](../src/convert.rs) (in-crate because `read_hub` is private) and
> [`tests/bench_gguf_convert_adhoc.rs`](../tests/bench_gguf_convert_adhoc.rs). The `gguf-py`
> baseline is regenerated by
> [`generate_gguf_dequant_timings.py`](../tests/fixtures/gguf_reference/generate_gguf_dequant_timings.py);
> its sidecar JSONs are committed, so the comparison prints without a Python environment. The
> models themselves are gitignored (~13 GiB).

## Parsing & inspection

Header-only **inspection** ships for every format — read the declared tensor metadata (names, shapes, dtypes, totals) without materialising tensor data, over any reader substrate (in-memory `Cursor`, an HTTP-range adapter, a custom transport). anamnesis takes on no network or TLS dependency; downstream crates plug in their own adapter. Reader requirement per format:

| Format | Path entry | Reader-generic entry | Reader bound |
|---|---|---|---|
| safetensors | `parse(path)` | `parse_safetensors_header_from_reader<R: Read>` | **`Read`** — layout is prefix-then-JSON, two contiguous reads, never seek-back |
| NPZ | `inspect_npz(path)` | `inspect_npz_from_reader<R: Read + Seek>` | **`Read + Seek`** — ZIP central directory lives at end-of-file |
| GGUF | `parse_gguf(path)` | `inspect_gguf_from_reader<R: Read + Seek>` · `parse_gguf_front_matter_from_reader<R: Read + Seek>` | **`Read + Seek`** — tensor offsets resolved against a captured stream length |
| `.pth` | `parse_pth(path)` | `inspect_pth_from_reader<R: Read + Seek>` · `parse_pth_front_matter_from_reader<R: Read + Seek>` | **`Read + Seek`** — ZIP central directory + seek-back to local headers |

GGUF and `.pth` each carry two reader-generic entry points because the two useful outputs differ in size, not in work: `inspect_gguf_from_reader` / `inspect_pth_from_reader` reduce to the aggregate `GgufInspectInfo` / `PthInspectInfo` summary (tensor count, totals, distinct dtypes, plus `GGUF` version/arch) for the cheap inspect-before-parse policy gate, while `parse_gguf_front_matter_from_reader` (v0.7.1) / `parse_pth_front_matter_from_reader` (v0.7.5) keep the whole `GgufFrontMatter` / `PthFrontMatter` — the full metadata table plus the per-tensor name/shape/dtype/offset (or byte-length, for `.pth`) list, the same detail `parse_gguf(path)` / `parse_pth(path).tensor_info()` expose over mmap. Each pair delegates to one internal core over the same bytes, so the two entry points are substrate- and limits-equivalent by construction. The full-detail variant is what lets a remote consumer render a complete tensor table without downloading the data segment.

See the rustdoc on each `*_from_reader` for the exact access pattern an adapter must satisfy.

### NPZ / NPY

Feature-gated behind `npz`. Custom NPY header parser with bulk `read_exact` — zero per-element deserialization for little-endian data on little-endian machines. Cross-validated byte-exact against NumPy on Gemma Scope 2B SAE weights.

| Metric | Value |
|---|---|
| Throughput (302 MB Gemma Scope, F32) | **3,586 MB/s** |
| Overhead vs raw I/O | 1.3x |
| vs `npyz` crate | **17.7x faster** |
| Supported dtypes | F16, BF16, F32, F64, Bool, U8–U64, I8–I64 |

BF16 support via JAX `V2` void-dtype convention. Big-endian NPY files handled with in-place byte-swap.

### PyTorch `.pth`

Feature-gated behind `pth`. Minimal pickle VM (~36 opcodes) with security allowlist. Memory-mapped I/O with zero-copy tensor access (`Cow::Borrowed` from mmap). Cross-validated byte-exact against PyTorch `torch.load()` on 3 [AlgZoo](https://github.com/alignment-research-center/alg-zoo) models (MIT-0 license).

| Model | Size | Tensors | vs `torch.load` |
|---|---|---|---|
| torchvision ResNet-18 | 45 MB | 102 | **11.2x faster** |
| torchvision ResNet-50 | 98 MB | 267 | **12.7x faster** |
| torchvision ViT-B/16 | 330 MB | 152 | **30.8x faster** |

Lossless `.pth` → `.safetensors` conversion preserving original dtypes (F16, BF16, F32, F64, I8–I64, U8, Bool), writing directly from mmap slices to the output file — zero intermediate copies. Handles both newer (`archive/` prefix) and older (`{model_name}/` prefix) PyTorch ZIP conventions; legacy (pre-1.6) raw-pickle files are rejected with a clear error.

**Inspection** (header-only, full 6 960-file [AlgZoo](https://github.com/alignment-research-center/alg-zoo) corpus; best-of-5 release-mode median per file, `target-cpu=native`, PyTorch 2.10.0+cu130):

| Substrate | Median per file | vs `torch.load` |
|---|---:|---:|
| `parse_pth(path).inspect()` (mmap) | 124.0 µs | **4.07x faster** |
| `inspect_pth_from_reader(File)` (reader) | 168.7 µs | **2.99x faster** |
| `torch.load(weights_only=True)` (PyTorch) | 504.3 µs | baseline |

PyTorch has no separate inspect-only primitive — `torch.load(weights_only=True)` fully materialises every tensor before the caller can iterate the `state_dict`, so the speedup is a **lower bound** that grows by orders of magnitude on larger models (the reader path stays bounded by `data.pkl` size while `torch.load` scales linearly in total tensor-data size). Per-family breakdown and full method: [`docs/perf-experiments.md`](perf-experiments.md) Experiment 6. A 300 MB torchvision `.pth` is inspectable through an HTTP-range adapter in well under 100 KiB of network transfer (ZIP central directory + the `data.pkl` entry only), instead of 300 MB.

### The `ZIP` container (`.npz` / `.pth`)

Both formats are `ZIP` archives, read by a vendored, read-only central-directory reader (v0.6.7, Phase 6.12). Since v0.7.12 it is cross-validated against a reference corpus written by the tools that produce real model files: Python's `zipfile` (stored, deflated, mixed, `force_zip64`, an archive comment, an empty archive, an unseekable stream), `numpy.savez` / `savez_compressed` and `torch.save`, plus four committed real fixtures and a 256-archive random sweep. For every entry the reader must report exactly what `zipfile` and the raw bytes say: name, method, both sizes, local-header offset, data offset, and a payload whose length and CRC-32 match.

The corpus covers layouts the previous oracle, the `zip` crate reading archives it had written itself, never produced: numpy's 20-byte `ZIP64` extra field in the local header only, data descriptors, and `torch.save`'s 64-byte data alignment with a `ZIP64` end record. The reader agreed with all of it unchanged. It runs as the `lib/zip_corpus` suite of `scripts/verify-claims`, and `python tests/fixtures/zip_reference/generate_zip.py --check` re-derives its manifest from the committed archives with nothing but the standard library.

## Performance & peak-heap validation (Phase 6.5)

Three dev-only validation tracks — none affect the published crate (its `include` allowlist leaves `tests/` out, and `benches/` is never built for a dependent). Each is a regression detector that catches drift before it reaches a release:

- **[Criterion runtime benchmarks](../benches/README.md)** — `benches/dequant.rs` covers 13 synthetic-layer-sized kernel groups at `4096 × 11008`: FP8, GPTQ, AWQ, BnB NF4, BnB INT8, GGUF Q4_K and FP8 fine-grained, whose range on the dev machine was **657 Melem/s → 2.01 Gelem/s**, since v0.7.10 GGUF NVFP4, Q1_0, Q2_0 and ModelOpt NVFP4, since v0.7.11 GGUF F8_E4M3, and since v0.7.13 GGUF PTQ1_0. `benches/parsing.rs` covers header-only parses for all four formats vs an `fs::read` baseline. `benches/convert.rs` (v0.7.2) covers the **whole-model threaded** paths — quantised `GGUF` → safetensors and `FP8` → `BF16` `remember` — each at **1 and 4 threads**, so a dispatch that silently serialises shows up as the two converging. Plus a real-world group on the Ollama-cached `llama3.2:1b` `Q8_0` slice (**3.92 Gelem/s**). Run with `cargo bench --features gptq,awq,bnb,gguf,npz,pth,nvfp4`.
- **[`dhat-rs` peak-heap assertions](../tests/peak_heap_README.md)** — three `#[ignore]`d test binaries that wrap the global allocator and assert observed peak heap stays within the documented ceiling. **Every kernel's observed scratch matches the documented `# Memory` claim to the byte**: GPTQ/AWQ at `3 × out_features × 4`, BnB-DQ at `num_blocks × 4 + block_size × 4`. Run with `cargo test --release --features gptq --test peak_heap_gptq -- --ignored --nocapture` (and similarly for `awq` / `bnb_dq`). The v0.6.7 vendored ZIP reader is pinned by `peak_heap_zip_metadata.rs` at **41 B/entry** under a 64 B/entry bound; the `zip` crate measured **337 B/entry** on the same archive before v0.7.12 removed it (8.07× resident reduction).
- **[Ollama cross-validation](../tests/cross_validation_ollama.rs)** — bit-exact `Q8_0` dequant against the `gguf-py` reference on a slice extracted from the local Ollama cache's `llama3.2:1b` blob. Result: **0 ULP mismatches**.

## Robustness hardening timeline

The untrusted-input hardening line, version by version. Every parser bounds its header-derived allocations against the [`candle #3533`](https://github.com/huggingface/candle/issues/3533) unguarded-allocation DoS class ([CWE-770](https://cwe.mitre.org/data/definitions/770.html) / [CWE-1284](https://cwe.mitre.org/data/definitions/1284.html) / [CWE-400](https://cwe.mitre.org/data/definitions/400.html)): a length / count / dimension field read from a file header is validated against an explicit cap *before* it reaches `vec!` / `Vec::with_capacity` / the pickle VM.

**v0.6.1** — GGUF and safetensors were already capped; v0.6.1 closes the NPZ `header_len` window (NPY v2/v3 decode it as a `u32`, reachable to 4 GiB) and the PyTorch `.pth` mmap-path `data.pkl` size gate (previously bounded only by file size), and adds NPZ array-byte and per-opcode pickle payload caps as defence in depth.

**v0.6.2** — a full pre-Phase-7 security audit (all four parsers plus the dequant/encode layers) adds a *container-size cross-check*: NPZ rejects a declared array size larger than the ZIP entry's own uncompressed `size()` before allocating, and the GGUF reader validates each variable-length read against the bytes physically remaining. A shared checked shape-product helper removes a debug-panic / release-wrap on adversarial shapes. Backing the audit is a coverage-guided [`cargo fuzz`](../fuzz/README.md) harness — one libFuzzer target per parser, dev-only, focused on the pickle VM — run with zero crashes.

**v0.6.3** — makes those fixed, server-scale caps *caller-configurable* (Phase 6.8). A new `ParseLimits` budget — `max_single_alloc`, `max_total_bytes`, `max_item_count`, `max_decompression_ratio` — threads through every parser via `parse_*_with_limits`, enforced fail-fast and tighten-only; `ParseLimits::default()` is unbounded, so default behaviour is byte-for-byte unchanged. Also drops the unused `zopfli` DEFLATE *compressor*.

**v0.6.6** — governs the `.pth` pickle VM's *working set* (Phase 6.11), closing a P0 an independent audit surfaced. The VM's value stack, memoised clones, and nesting depth were charged to nothing — so a small crafted pickle could amplify into multi-GiB heap ([CWE-1325](https://cwe.mitre.org/data/definitions/1325.html)) or a recursive-`Drop` stack overflow ([CWE-674](https://cwe.mitre.org/data/definitions/674.html)). Every value-creating opcode now flows through one `O(1)`-per-opcode accounting choke point: each pushed value and the deep size of each memo clone is charged to a permanent **512 MiB working-set floor** *and* the caller's `max_total_bytes`, and construction nesting is capped at a permanent **depth of 256**. Both floors are always-on (they bite even under `ParseLimits::default()`). A 385k-run RSS-limited `fuzz_pth` campaign runs clean. Bundled fix: BnB4 dequant/encode now reject an odd `block_size`.

**v0.6.7** — replaces the `zip` crate's container parser with a lean, vendored, **read-only** central-directory reader (Phase 6.12), closing a *bounded* metadata-amplification gap (`zip::ZipArchive::new` materialises **337 B/entry** vs the **~40 B/entry** anamnesis needs). The vendored reader owns just the container (EOCD + central directory + local-header offsets, full **ZIP64** support); `DEFLATE` `.npz` entries still inflate through `flate2` / `miniz_oxide`. Bounds-checked cursor reads, `checked_*` offset arithmetic, a permanent entry-count + per-name cap, a `data_start + size ≤ file_len` cross-check, a compression allowlist, and it honours the caller's `ParseLimits` ([CWE-770](https://cwe.mitre.org/data/definitions/770.html)). `DEFLATE` inflation on the `.pth` reader path is bounded with `Read::take(uncompressed_size)` ([CWE-409](https://cwe.mitre.org/data/definitions/409.html)). The `.pth` entry index moved to a sorted, `shrink_to_fit`-trimmed `Vec<(Box<str>, …)>` — **41 B/entry, 8.07× reduction**. `zip` left the runtime dependency tree (it stayed a dev-dependency, as fixture writer and differential oracle, until v0.7.12 replaced both and removed it); `fuzz_zip` landed.

**v0.6.8** — Python-readiness hardening (Phase 6.13), library-side. A **copy-based, mmap-free full-parse path** (`parse_bytes` / `parse_*_from_reader`) becomes the recommended entry point for untrusted input: owned `Vec<u8>`, no mmap, so a truncated or concurrently-written source is a clean `Err` instead of an uncatchable **`SIGBUS` / `SIGSEGV`** (an OS signal Python `try/except` cannot catch). `AnamnesisError` gains a finer taxonomy — `LimitExceeded { limit }` and `DisallowedGlobal { module, name }` split out of the formerly-opaque `Parse` — both reachable even under `ParseLimits::default()` (allowlist + permanent floors are always-on). Panic/abort-freedom is now a *tested* invariant — a stable-CI `catch_unwind` battery over every parse/inspect entry point plus owned-path `cargo fuzz` targets (~76 M executions, zero crashes) — and the Phase 8 PyO3 `cdylib` is pinned to a `panic = "unwind"` profile. The `NumPy` / `BF16` data-ownership contract is locked ([python-interop.md](python-interop.md)): returned arrays own their bytes by default (no use-after-free reachable from Python), `BF16` via `ml_dtypes.bfloat16` else raw bytes + dtype.

**v0.7.5**: reader-generic `.pth` front matter (Phase 7.5). `parse_pth_front_matter_from_reader[_with_limits]` returns the full per-tensor table (`PthFrontMatter`) from a `Read + Seek` source without touching tensor data, and the `_with_limits` form bounds the ZIP central-directory walk and the `data.pkl` size cap with the caller's `ParseLimits`. It shares one private core with `inspect_pth_from_reader`, so the two cannot drift, and ships with a `fuzz_pth_front_matter` target and extended `tests/no_panic.rs` coverage. Two consistency fixes rode along: a `.pth` tensor with a zero dimension after an overflowing one (`[2^33, 2^33, 0]`) no longer reports `usize::MAX` bytes, and the `InspectInfo` size estimate saturates instead of overflowing on an absurd declared shape (a debug panic and a silent release wrap, before).

**v0.7.6**: the summary `inspect` entry points run under a caller `ParseLimits` (Phase 7.6), through `InspectOptions::with_limits` and the `inspect_*_from_reader_with_options` family. They had been limit-free by design, which made the call a host is told to make *first* on an untrusted file the one call it could not tighten. `NPZ` was the sharpest case: no bounded alternative, and a hostile archive could force a million-entry central directory plus a million `NPY` header reads under the lone `ZIP_MAX_ENTRIES` floor. Format detection from bytes (`detect_format_from_bytes_with_limits`) is charged to the same budget, so `convert_bytes` has no untightenable step.

**v0.7.8**: a close-out sweep of cross-path inconsistencies. A `.pth` archive that repeats `data.pkl` or `byteorder` is rejected as `Parse` on every path; before, the parse paths kept the last copy and the reader-generic inspect paths the first, so a crafted archive could show the inspect-before-parse gate one pickle and hand `parse_pth` another. A repeated tensor-storage entry is likewise rejected. The `.pth` reader-generic paths now honour the caller's `max_decompression_ratio` (previously only the permanent `MAX_PKL_SIZE` cap bounded their `DEFLATE` inflation). `dequantize_bnb4_double_quant` rejects a weight buffer of the wrong length instead of silently ignoring an over-long tail. The `ollama:` resolver rejects a non-hexadecimal manifest digest and `..`-style spec components that could steer a path outside the model cache (defence in depth: the manifest is local). The `Parse` versus `Io` split is now a stated contract on `AnamnesisError` ([python-interop.md](python-interop.md#parse-versus-io-on-a-short-or-corrupt-input)), with three sites that broke it fixed. And a zero dimension after an overflowing one now counts as empty in `NPZ` and safetensors too, through one shared element-count helper, finishing what v0.7.5 fixed for `.pth`. The v0.7.8 fuzz campaign and the reviews after it then found three panics and one unbounded allocation, all reachable on hostile input: duplicate tensor names (from a `.pth` state dict, or from `remember` renaming a `GPTQ` `.qweight` onto an existing `.weight`) crashed the upstream `safetensors` serializer, and are now rejected before every write; `"gptq_bits": "0"` divided by zero in `remember`; and `.pth` error messages rendered attacker pickle values in full (a 64 MiB payload became a ~320 MiB string outside `ParseLimits`). Duplicate `NPZ` array names are rejected on every path, as `.pth` entries are, and the `ollama:` spec check also refuses a Windows drive prefix.

**v0.7.9**: the Phase 7.9 security audit found that `ParseLimits` bounded what the parsers read but not what the crate materialised afterwards, and that several small files exploited the gap. A `.pth` tensor view with a zero stride expanded a one-byte storage into an allocation of exabytes (a 380-byte file aborted the process); a view may no longer materialise more bytes than its storage holds, and a `.pth` may not materialise more than 16 times its storage bytes (tied weights are about 2 to 4). `GGUF` tensors may no longer alias one data range (276 KB converted to 105 MB), `general.alignment` must be a power of two, and `convert` no longer inherits the source alignment (1 MiB converted to 1 GB). `.pth` and `NPY` shapes are capped at 64 dimensions, and size-1 dimensions no longer drive the strided copies, which had made both quadratic in the rank (a 240 KB `NPZ` cost 4.2 s). A `STORED` ZIP entry must declare equal sizes, and `DEFLATE` arrays grow as they inflate, so a 204-byte `NPZ` claiming 3 GB no longer commits 3 GB (or panics on 32-bit). safetensors header processing is linear in the tensor count (it was quadratic: 40 000 tensors, 1.85 s) and `max_item_count` applies to it. The pickle VM's `MARK` stack is capped, and the `byteorder` cap applies on every `.pth` path. Beyond parsing: `remember`, `convert` and `tensors()` check what they materialise against `max_total_bytes` before allocating, using the figure `inspect` reports, which for `GPTQ` / `AWQ` had been 8 times too small. Error messages and CLI output escape control and bidi characters and are bounded in length; output files are written atomically, `convert` refuses its input as its output, and the CLI no longer overwrites without `--force`. Every proof of concept is a test in `tests/security_regressions.rs`.
