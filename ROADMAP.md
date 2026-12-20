# Roadmap: anamnesis — Tensor Format Transformation for Rust

> *Parse any format, recover any precision.*

**Date:** March 20, 2026 (updated December 20, 2026)
**Status:** Phases 1–7.13 complete (**v0.7.13 tagged and published 2026-12-19**, live on crates.io). FP8/GPTQ/AWQ/BnB dequantization + NPZ parsing + PyTorch `.pth` parsing + GGUF parsing & dequantization — all 27 quantised types that real models ship since v0.7.13 (25 block-quant kernels since v0.7.10, `F8_E4M3` since v0.7.11, `PTQ1_0` since v0.7.13) — plus reader-generic inspection across every format (`inspect_npz_from_reader<R: Read + Seek>`, `parse_safetensors_header_from_reader<R: Read>` cross-validated against the upstream `safetensors` Python library, and the GGUF / `.pth` counterparts from Phases 4.9–4.10, joined at v0.7.1 by full-detail `parse_gguf_front_matter_from_reader` and, at v0.7.5, by its direct `.pth` counterpart `parse_pth_front_matter_from_reader`), an mmap-based always-on `parse()` (~3236× faster on a 11.6 GiB safetensors shard), the completed v0.6.x security-hardening line — caller-configurable `ParseLimits` untrusted-input governance (Phase 6.8), a working-set-bounded pickle VM (Phase 6.11), a vendored read-only ZIP container reader (Phase 6.12), and Python-readiness hardening: copy-based mmap-free parse paths, a finer `AnamnesisError` taxonomy (`LimitExceeded` / `DisallowedGlobal`), a panic/abort-freedom invariant + `unwind` extension profile, and the locked `NumPy`/`BF16` data-ownership contract (Phase 6.13) — the completed convert matrix through the `BF16` hub (Phase 6.14, v0.6.9), and multi-threaded per-tensor dequant (Phase 7, v0.7.0: ~3–4×, byte-identical at any thread count; explicit SIMD was measured and rejected), extended in Phase 7.2 to the `GGUF`-input `convert` path (~1.9× on the reader stage) behind one shared work-stealing dispatch, with the first CI coverage of quantised-`GGUF` conversion, a `--threads` CLI flag, continuous CodSpeed benchmarking of the threaded paths, and a ThreadSanitizer job (gating once an instrumented `std` made it usable under `cargo test`, shortly after the v0.7.2 tag) — followed by the dequantisation output dtype becoming a caller-chosen parameter (`BF16`/`F32`/`F16`, monomorphised through a sealed `OutputElement` trait) across the `GGUF`/`convert` path (Phase 7.3, v0.7.3) and the `remember` path (Phase 7.4, v0.7.4), whose full-width cross-validation caught a real 1-ULP `BnB` `INT8` association bug five releases of `BF16`-only testing had missed, and reader-generic full `.pth` front matter (Phase 7.5, v0.7.5) closing the last format-parity gap `GGUF`'s own front matter (Phase 7.1) left open, and finally API parity across all four formats before the bindings freeze it (Phase 7.6, v0.7.6: `GGUF` `remember` moved out of the CLI and into the library, dtype-aware `inspect` for every format behind a sealed `InspectSummary`, `NPZ` bytes/reader parse plus Fortran-order support, `convert_bytes`, public format detection, a `CancelToken` polled at the work cursor, and `#[non_exhaustive]` on the twenty structs the crate returns). and finally the `clippy::chunks_exact_to_as_chunks` question settled site by site rather than by theory (Phase 7.7, v0.7.7: two migrations kept on measured wins, three suppressions kept on measured losses, one recorded as unmeasurable, and a paired x86-64 A/B harness that answers such a question in 30 seconds where the previous instrument took 18 minutes on an architecture the crate is not released from). Phase 7.8 (v0.7.8) then audited the whole tree for duplication and leftovers before the bindings freeze the API: six hardening fixes found where copies of the same logic had drifted, the rustdoc and user docs brought back in line with the code, CodSpeed resumed, and two "cold" refactors reverted after the paired harness measured them at +69 % and +5 % ([Experiment 19](docs/perf-experiments.md)). [Phase 7.9](#phase-79-security-hardening) (v0.7.9, 2026-10-01) then closed the 2026-09-28 security audit: nothing bounded what a parsed file could *materialise*, and now every materialising call is charged against `max_total_bytes` first. [Phase 7.10](#phase-710-gguf-nvfp4-q1_0-and-q2_0-issue-15) (v0.7.10, 2026-10-01) then answered [issue #15](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/15): `GGUF` `NVFP4` / `Q1_0` / `Q2_0`, NVIDIA's per-tensor `NVFP4` scale folded in, and `ModelOpt` `NVFP4` safetensors. [Phase 7.11](#phase-711-gguf-f8_e4m3) (v0.7.11, 2026-11-07) then added `GGUF` `F8_E4M3`, found by that drift check, with its per-tensor scale folded like `NVFP4`'s. [Phase 7.12](#phase-712-drop-the-zip-dev-dependency) (v0.7.12, 2026-12-06) then dropped the `zip` dev-dependency, and [Phase 7.13](#phase-713-gguf-ptq1_0) (v0.7.13, 2026-12-19) added `GGUF` `PTQ1_0`, upstream's `ggml_type` 143, which the weekly drift check reported the day after it was merged. **Next:** Phase 8 (Python bindings / PyO3, v0.8.0) → Phase 8.5 (Lethe encode completion, v0.8.5). **The one measurement v0.7.7 left open is now answered:** [issue #11](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/11) asked whether the change that is faster on x86-64 and slower on server `aarch64` also regresses on Apple Silicon. An external contributor measured it on an M3 Pro ([PR #12](https://github.com/mi-for-the-rust-of-us/anamnesis/pull/12)): **it does not**, the migrated kernel being ~4.8 % *faster* there, so the change stays per the issue's pre-registered rule and the ~21 % cost is confined to `F16` output on ARM servers without hardware `FP16`. It also broke a prediction this roadmap's own phase had written down, which is recorded in [Experiment 18](docs/perf-experiments.md) rather than quietly patched.
**Context:** The Rust ML ecosystem (candle, burn, tch) cannot load quantized models (FP8, GPTQ, AWQ) or NumPy weight archives (NPZ/NPY for SAEs). The only workaround is a Python script. anamnesis fills this gap: a framework-agnostic, pure-Rust crate that parses tensor formats and recovers precision when needed. Used by hf-fetch-model (download + transform pipeline) and candle-mi (MI framework).

---

## Table of Contents

- [1. Landscape](#1-landscape)
  - [1.1 The Problem](#11-the-problem)
  - [1.2 Existing Solutions](#12-existing-solutions)
- [2. Architecture](#2-architecture)
  - [2.1 Parsing as Foundation](#21-parsing-as-foundation)
  - [2.2 Module Structure](#22-module-structure)
  - [2.3 Ecosystem Fit](#23-ecosystem-fit)
- [3. Phased Development Plan](#3-phased-development-plan)
  - [3.0 Git Workflow](#30-git-workflow)
  - [Phase 1: FP8 Dequantization](#phase-1-fp8-dequantization)
  - [Phase 2: Additional Quantization Schemes](#phase-2-additional-quantization-schemes)
  - [Pre-Phase 3: BnB4 output shape recovery](#pre-phase-3-bnb4-output-shape-recovery)
  - [Phase 3: NPZ/NPY Parsing](#phase-3-npznpy-parsing)
  - [Phase 3.5: PyTorch `.pth` Parsing](#phase-35-pytorch-pth-parsing)
  - [Phase 4: GGUF Parsing & Dequantization](#phase-4-gguf-parsing--dequantization)
  - [Phase 4 patch: API polish + dogfooding (v0.4.1)](#phase-4-patch-api-polish--dogfooding-v041)
  - [Phase 4.5: GGUF Completeness](#phase-45-gguf-completeness)
  - [Phase 4.7: Remote-only NPZ inspection (Reader-generic API)](#phase-47-remote-only-npz-inspection-reader-generic-api)
  - [Phase 4.8: Reader-generic safetensors header parsing](#phase-48-reader-generic-safetensors-header-parsing)
  - [Phase 4.9: Reader-generic GGUF inspection](#phase-49-reader-generic-gguf-inspection)
  - [Phase 4.10: Reader-generic PTH inspection](#phase-410-reader-generic-pth-inspection)
  - [Phase 5: Quantization (Lethe)](#phase-5-quantization-lethe)
  - [Phase 6: Format Conversion Matrix](#phase-6-format-conversion-matrix)
  - [Phase 6.5: Benchmarking & Performance Validation](#phase-65-benchmarking--performance-validation)
  - [Phase 6.6: Security Hardening — Unguarded Allocations](#phase-66-security-hardening--unguarded-allocations)
  - [Phase 6.7: Security Audit Hardening + Fuzzing](#phase-67-security-audit-hardening--fuzzing)
  - [Phase 6.8: Untrusted-Input Resource Governance](#phase-68-untrusted-input-resource-governance)
  - [Phase 6.9: Quantized Dequant Bit-Exactness (Dogfooding Fixes)](#phase-69-quantized-dequant-bit-exactness-dogfooding-fixes)
  - [Phase 6.10: Standard-Orientation Output for AWQ/GPTQ (Dogfooding Fix #2)](#phase-610-standard-orientation-output-for-awqgptq-dogfooding-fix-2)
  - [Phase 6.11: Pickle-VM Working-Set Governance](#phase-611-pickle-vm-working-set-governance)
  - [Phase 6.12: Vendored ZIP Container Reader](#phase-612-vendored-zip-container-reader)
  - [Phase 6.13: Python-Readiness Hardening](#phase-613-python-readiness-hardening)
  - [Phase 6.14: Convert-Matrix Completion (BF16 Hub)](#phase-614-convert-matrix-completion-bf16-hub)
  - [Phase 7: CPU SIMD Pass](#phase-7-cpu-simd-pass)
  - [Phase 7.1: GGUF Reader-Generic Full Front Matter](#phase-71-gguf-reader-generic-full-front-matter)
  - [Phase 7.2: GGUF-Reader Parallelisation + Fine-Tuning](#phase-72-gguf-reader-parallelisation--fine-tuning)
  - [Phase 7.3: Caller-Chosen Output Dtype (GGUF / `convert` path)](#phase-73-caller-chosen-output-dtype-gguf--convert-path)
  - [Phase 7.4: Caller-Chosen Output Dtype (`remember` path)](#phase-74-caller-chosen-output-dtype-remember-path)
  - [Phase 7.5: PTH Reader-Generic Front Matter](#phase-75-pth-reader-generic-front-matter)
  - [Phase 7.6: API parity before the bindings](#phase-76-api-parity-before-the-bindings)
  - [Phase 7.7: Settle each suppressed site on its own measurement](#phase-77-settle-each-suppressed-site-on-its-own-measurement)
  - [Phase 7.8: Close-out audit (duplication and leftovers)](#phase-78-close-out-audit-duplication-and-leftovers)
  - [Phase 7.9: Security hardening](#phase-79-security-hardening)
  - [Phase 7.10: GGUF NVFP4, Q1_0 and Q2_0 (issue #15)](#phase-710-gguf-nvfp4-q1_0-and-q2_0-issue-15)
  - [Phase 7.11: GGUF F8_E4M3](#phase-711-gguf-f8_e4m3)
  - [Phase 7.12: Drop the `zip` dev-dependency](#phase-712-drop-the-zip-dev-dependency)
  - [Phase 8: Python Bindings (PyO3)](#phase-8-python-bindings-pyo3)
  - [Phase 8.5: Lethe Encode Completion](#phase-85-lethe-encode-completion)
  - [Phase 9: Emerging Quantization Formats](#phase-9-emerging-quantization-formats)
  - [Phase 10: Streaming Output](#phase-10-streaming-output)
  - [Future Directions](#future-directions)
- [4. Key Design Decisions](#4-key-design-decisions)
- [5. Relationship to Other Projects](#5-relationship-to-other-projects)

---

## 1. Landscape

### 1.1 The Problem

Quantized models are the norm. Mistral ships Ministral 3B as FP8 safetensors. Community quantizers (TheBloke, NeuralMagic, etc.) distribute Llama and other models in GPTQ and AWQ. SAE weights (Gemma Scope) ship as NPZ archives. None of these load in any Rust ML framework:

```rust
let vb = VarBuilder::from_mmaped_safetensors(&[path], DType::BF16, &device)?;
// → Error: unsupported safetensor dtype F8_E4M3
```

This blocks candle, candle-mi, burn, and tch. The entire Rust ML ecosystem stops at the file format boundary.

### 1.2 Existing Solutions

*Surveyed March 2026. No framework-agnostic tensor format transformation library exists in any language — not in Rust, not in Python, not in C++. Dequantization is universally implemented ad-hoc inside inference engines.*

#### Rust ecosystem

| Solution | What it does | Why it's not enough |
|---|---|---|
| [`float8`](https://crates.io/crates/float8) v0.7.0 | FP8 primitive types (E4M3, E5M2) with `to_f32()` / `from_f32()` conversions | Type-level only. No tensors, no safetensors, no scale factors, no block-wise dequant. A useful **building block** — anamnesis should depend on it for FP8 ↔ f32 element conversion. |
| [candle](https://github.com/huggingface/candle) v0.9.2+ | Added `F8E4M3` DType. [DeepSeek V3 PR #2745](https://github.com/huggingface/candle/pull/2745) implements block-wise FP8 dequant with `scale_inv` | Dequant logic is **model-specific** (DeepSeek V3 only), embedded in `candle-transformers`. Not a reusable library. No E5M2. Still fails on generic FP8 safetensors: `unsupported safetensor dtype F8_E4M3`. |
| [mistralrs-quant](https://lib.rs/crates/mistralrs-quant) | GPTQ, AWQ, HQQ, BnB, FP8 via `QuantMethod` trait with `dequantize_w()` | **CUDA-only** for GPTQ/AWQ. Tightly coupled to mistral.rs inference (742K SLoC, depends on candle-core, tokio, rayon). Not reusable as a standalone library. |
| [pmetal-gguf](https://docs.rs/pmetal-gguf) | Standalone GGUF dequantization with SIMD (`dequant::dequantize()`) | **GGUF-specific.** Does not handle safetensors FP8, GPTQ, AWQ, or NPZ. |
| [`gguf-rs-lib`](https://crates.io/crates/gguf-rs-lib) v0.2.5 | Type-safe GGUF reader/writer. Pure safe Rust. | Parsing only — no dequantization. Potential Phase 4 dependency (TBD). |
| [`llama-gguf`](https://crates.io/crates/llama-gguf) v0.14.0 | Pure Rust llama.cpp reimplementation with GPU dequant kernels (CUDA/Metal/DX12/Vulkan). | Full inference engine, not a standalone library. K-quant dequant math is a useful reference. |
| [`npyz`](https://crates.io/crates/npyz) v0.8.4 | Mature NPY/NPZ parser (4.6M downloads). f16 support via `half` feature. Full read/write. | **No bf16.** Initial Phase 3 approach wrapped `npyz`, but benchmarking revealed 23× overhead vs raw I/O. Replaced with anamnesis's own fast parser (17.7× faster). |
| [`ndarray-npy`](https://crates.io/crates/ndarray-npy) v0.10.0 | Most popular NPY/NPZ crate (7.2M downloads). Actively maintained. | **No f16/bf16.** Tightly coupled to ndarray. Less suitable than `npyz` for framework-agnostic use. |
| [safetensors](https://crates.io/crates/safetensors) | Reads/writes safetensors files | No quantization awareness. Pure format I/O. |
| [burn](https://github.com/tracel-ai/burn) v0.14.0+ | INT8 quantization (beta) | No FP8, no GPTQ, no AWQ. Own internal format only. |
| tch-rs | Defines FP8 variants (`Float8e4m3fn`, `Float8e5m2`) | Wraps PyTorch C++ API. Requires full libtorch installation. No Rust-native dequant. |
| candle-mi's NPZ parser | Loads Gemma Scope SAE weights from `.npz` | Tightly coupled to candle. Not reusable outside candle-mi. |

#### Python ecosystem

| Solution | What it does | Why it's not enough |
|---|---|---|
| [compressed-tensors](https://github.com/vllm-project/compressed-tensors) (vLLM) | Safetensors extension for sparse/quantized storage. Closest conceptual competitor to anamnesis. | Python-only, vLLM-coupled, decompression-to-bf16 still immature ([users requesting basic examples](https://huggingface.co/moonshotai/Kimi-K2-Thinking/discussions/2) as of late 2025). |
| [optimum-quanto](https://github.com/huggingface/optimum-quanto) (HuggingFace) | In-memory quantize/dequantize on PyTorch tensors | Being merged into `optimum`. In-memory only — no file-to-file conversion. PyTorch-coupled. |
| [TorchAO](https://github.com/pytorch/ao) | INT4, INT8, FP8 quantization within PyTorch | PyTorch tensors only, not a file format tool. |
| transformers `dequantize=True` | Loads fine-grained FP8 with dequantization during model load | Embedded in model loading pipeline. Not a standalone operation. |
| AutoGPTQ → [GPTQModel](https://pypi.org/project/GPTQModel/) | GPTQ quantization/dequantization | Dequant happens in fused CUDA kernels during inference. No standalone API. AutoGPTQ archived April 2025. |
| AutoAWQ, bitsandbytes | AWQ and NF4/INT8 quantization | Same pattern: dequant is implicit during inference, not exposed as a file conversion. |
| [llm-compressor](https://github.com/vllm-project/llm-compressor) (vLLM) | "Model-free PTQ" on safetensors (FP8) | **Quantization direction only.** No dequantization. |

#### C/C++ ecosystem

| Solution | What it does | Why it's not enough |
|---|---|---|
| llama.cpp | Converts safetensors → GGUF (Python scripts); dequantizes GGUF during inference (C++) | GGUF-specific. Not a library. Conversion scripts are Python. |
| NVIDIA TensorRT | `IQuantizeLayer` / `IDequantizeLayer` in graph IR | Operates within TensorRT's graph representation, not on raw files. NVIDIA-coupled. |
| NVIDIA TransformerEngine | FP8 compute library (matmul kernels) | Compute library, not a format conversion tool. |

#### The gap

No tool in any language provides **file → transform → file** as a first-class, framework-agnostic operation for quantized tensor formats. Dequantization is always buried inside inference engines or model loading pipelines. anamnesis is the first library designed for this purpose.

---

## 2. Architecture

### 2.1 Parsing as Foundation

Every operation in anamnesis begins with parsing. You cannot remember what you have not first parsed. You cannot quantize what you have not first parsed. You cannot inspect what you have not first parsed.

Parsing is the act of making contact with the weights: decoding their structure, validating their format, understanding what is present and what Lethe took. Sometimes parsing alone is enough (NPZ — nothing was forgotten). Other times, parsing reveals that precision recovery is needed (FP8 — Lethe took something), and remembering follows.

### 2.2 Module Structure

```
anamnesis (library crate)
│
├── parse/              ← decode + validate any tensor format
│   ├── safetensors        safetensors (including quantized metadata)
│   ├── npz                NPZ/NPY archives (feature-gated)
│   ├── pth                PyTorch .pth state_dict (feature-gated, Phase 3.5)
│   └── gguf               GGUF (feature-gated, Phase 4)
│
├── remember/           ← built on parse: precision recovery (dequantize)
│   ├── fp8                fine-grained, per-channel, per-tensor FP8 (E4M3, E5M2)
│   ├── gptq               GPTQ dequantization
│   ├── awq                AWQ dequantization
│   ├── bnb                BitsAndBytes (NF4, INT8) dequantization
│   ├── pth                PyTorch .pth → safetensors conversion (Phase 3.5)
│   └── gguf               GGUF K-quant dequantization (Phase 4)
│
├── lethe/              ← built on parse: precision reduction (quantize)
│   ├── bnb                BnB encode (NF4, FP4, INT8) (Phase 5)
│   ├── round_trip         Bit-exact decode↔encode validation harness (Phase 5)
│   ├── fp8                FP8 encode (E4M3, E5M2; per-tensor / per-channel / fine-grained) (Phase 8.5)
│   ├── gguf_legacy        GGUF legacy block encode (Q4_0–Q8_1) (Phase 8.5)
│   ├── gguf_kquants       GGUF K-quant encode (Q2_K–Q8_K) (Phase 8.5)
│   ├── gguf_iq            GGUF IQ-quant encode (IQ1/IQ2/IQ3/IQ4) (Phase 8.5)
│   ├── gguf_tq            GGUF TQ encode (TQ1_0, TQ2_0) (Phase 8.5)
│   ├── mxfp4              MXFP4 encode (Phase 8.5)
│   └── nvfp4              NVFP4 encode; Q1_0 / Q2_0 join gguf_legacy (Phase 8.5)
│
├── inspect             ← built on parse: report without transforming
│
└── bin/
    └── main.rs         ← CLI binary (feature-gated behind "cli")
                           installed as both `anamnesis` and `amn`
                           subcommands: parse, inspect/info, remember/dequantize, forget/quantize
```

### 2.3 Ecosystem Fit

```
safetensors / npz / pth / gguf  ← file formats
    ↓
anamnesis (library)     ← parse, remember, lethe
anamnesis / amn (CLI)   ← amn parse, amn inspect, amn remember, amn forget
    ↓
hf-fetch-model          ← download + transform pipeline
                           (hf-fm --dequantize bf16, download_and_parse_npz)
candle / candle-mi      ← load + run + interpret
burn / tch / ...        ← any Rust ML consumer
```

hf-fetch-model depends on anamnesis for two things:
1. `--dequantize bf16` calls `anamnesis::parse()` + `.remember()` after download.
2. `download_and_parse_npz()` calls `download()` + `anamnesis::parse_npz()`.

---

## 3. Phased Development Plan

### 3.0 Git Workflow

Single `main` branch. Each task ends with a commit. Phases end with a push and a version tag. Same workflow as candle-mi and hf-fetch-model.

Commit style: imperative mood, lowercase, no trailing period. Examples:
- `add safetensors header parsing`
- `implement fine-grained FP8 dequantization`
- `validate FP8 dequantization against EXAONE-4.0-1.2B`

### Phase 1: FP8 Dequantization

**Goal:** The flagship use case — parse an FP8 safetensors file, dequantize to BF16, write a standard safetensors file loadable by any Rust ML framework. Proves the parse → remember architecture end-to-end.

- [x] Scaffold crate:
  - `git init` + GitHub repo creation + remote setup
  - `cargo init --lib`
  - `Cargo.toml` with metadata (name, version `0.1.0`, description, license MIT OR Apache-2.0, keywords, categories), feature gates (`cli = ["dep:clap"]`, `npz = ["dep:npyz"]`), two `[[bin]]` targets (`anamnesis` and `amn`, both pointing to `src/bin/main.rs`, `required-features = ["cli"]`) following the hf-fetch-model pattern
  - `src/lib.rs` with `#![forbid(unsafe_code)]`, `#![deny(warnings)]`
  - `CLAUDE.md` — "Before writing or modifying any Rust code, read and follow CONVENTIONS.md." (same as hf-fetch-model)
  - `LICENSE-MIT` + `LICENSE-APACHE` — dual license files
  - `.gitignore` — standard Rust (`/target`, etc.)
  - `.github/workflows/ci.yml` + `.github/workflows/publish.yml` — reused from hf-fetch-model's pattern with `actions/checkout@v5`: format check, clippy (`--all-targets` + `--all-features`), tests, doc check on publish, tag-triggered `cargo publish`
  — **commit**
- [x] Safetensors parsing foundation (`src/parse/safetensors.rs`) — read header JSON, extract tensor names, shapes, dtypes, byte offsets. Identify quantized tensors (FP8) vs passthrough (BF16/F32 norms, embeddings). Detect fine-grained FP8 metadata (scale factor tensors, block structure). This is the "make contact" layer — **commit**
- [x] Inspect (`src/inspect.rs`) — built on parse. Report format, tensor count, quantized vs passthrough breakdown, size estimate (current and dequantized). Matches the flagship CLI output in `docs/archive/amn-flagship-v2.md` — **commit**
- [x] Fine-grained FP8 dequantization (`src/remember/fp8.rs`) — E4M3 with 128×128 block scale factors. Scalar implementation written for auto-vectorization: contiguous `&[u8]` → `&mut [u16]` slices, no branches in the hot path (bitwise select for NaN/subnormal), `chunks_exact(128)` matching block size, scale factor hoisted before inner loop. Verify with `cargo-show-asm` that the compiler emits SIMD instructions; annotate with `// VECTORIZED:`. Built on the parsed representation from `parse/safetensors` — **commit**
- [x] Per-tensor FP8 dequantization — single scale factor per tensor (simpler case). Same module, same SIMD-friendly loop structure, different scale broadcast — **commit**
- [x] Parse-first public API (`src/lib.rs`) — `parse(path)` returns a `ParsedModel` struct holding header metadata + byte data. `ParsedModel::inspect()` returns format info. `ParsedModel::remember(output_path, TargetDtype)` dequantizes and writes a standard safetensors file. No file is re-read after the initial parse. The Rust API in `docs/archive/amn-flagship-v2.md` should work — **commit**
- [x] CLI binary (`src/bin/main.rs`) — thin `clap` wrapper over the library API. Subcommands: `parse`, `inspect` (alias `info`), `remember` (alias `dequantize`). Each subcommand calls `anamnesis::parse()` then the appropriate method. Progress output via `indicatif` (optional, behind `indicatif` feature). Same binary serves both `anamnesis` and `amn` names — **commit**
- [x] Download FP8 test models via `hf-fetch-model` (v0.8.1, with `list-files`). 7 models from 5 quantization tools, covering 3 FP8 schemes discovered during validation:

  | Model | Size | FP8 scheme | Scale dtype | Quantizer |
  |---|---|---|---|---|
  | `LGAI-EXAONE/EXAONE-4.0-1.2B-FP8` | 1.39 GB | **Fine-grained** | BF16 | LG AI |
  | `Qwen/Qwen3-1.7B-FP8` | 2.47 GB | **Fine-grained** | BF16 | Qwen |
  | `Qwen/Qwen3-4B-Instruct-2507-FP8` | 4.83 GB | **Fine-grained** | **F16** | Qwen |
  | `mistralai/Ministral-3-3B-Instruct-2512` | 4.35 GB | **Per-tensor** (scalar) | BF16 | Mistral |
  | `RedHatAI/Llama-3.2-1B-Instruct-FP8` | 1.88 GB | **Per-tensor** | BF16 | RedHat |
  | `RedHatAI/Llama-3.2-1B-Instruct-FP8-dynamic` | 1.89 GB | **Per-channel** `[N,1]` | BF16 | RedHat |
  | `nvidia/Llama-3.1-8B-Instruct-FP8` (shard 1) | 4.65 GB | **Per-tensor** (scalar) | F32 | NVIDIA |

  Discoveries during validation:
  - **Per-channel FP8** — a third scheme (one scale per row, shape `[N,1]`), used by RedHat/vLLM dynamic quantization. New `dequantize_per_channel_fp8_to_bf16()` and `PerChannelFp8` scheme variant.
  - **F16 scales** exist in the wild (Qwen3-4B-Instruct-2507-FP8, Qwen/Alibaba), undocumented in the ecosystem. All three scale dtypes (F32, BF16, F16) now supported.
  - **Scheme detection by scale shape**, not name suffix — both fine-grained and per-tensor use `_scale_inv`, distinguished by scale tensor dimensionality.
  — **commits** (multiple: BF16 scale fix, scheme detection fix, F16 + per-channel support)

- [x] Validation against FP8 test models — cross-validated against PyTorch (`torch.float8_e4m3fn` → `torch.bfloat16`) on 256×256 slices from all 7 models. **Bit-exact match** (0 ULP difference on 65,536 elements per fixture). Fixtures generated by `tests/fixtures/fp8_reference/generate.py`, Rust tests in `tests/cross_validation.rs`. Auto-vectorization verified with `cargo-show-asm`: SSE2 (default), AVX2 (`target-cpu=native`). **2.7–9.7× faster than PyTorch** (AVX2). — **commit** — **PUSH**

**Deliverable:** `anamnesis` v0.1.0 — FP8 dequantization works. — **PUSH + tag `v0.1.0`**

**Dependencies:** `safetensors`, `half`, `float8` (FP8 ↔ f32 element conversion). CLI: `clap` 4 with `derive` (behind `cli` feature), `indicatif` (behind `indicatif` feature, optional progress bars).

**Note on cached test assets:** The local HuggingFace cache (`~/.cache/huggingface/hub/`) contains 21 models, none with FP8/GPTQ/AWQ quantization. The one asset relevant to anamnesis is **google/gemma-scope-2b-pt-res** which contains `params.npz` (302 MB, 5 F32 arrays: `W_dec`, `W_enc`, `b_dec`, `b_enc`, `threshold`) — this will be used for Phase 3 NPZ validation.

**Note on candle-mi auto-config:** Validating EXAONE-4.0 and Qwen3 after dequantization requires extending candle-mi's auto-config with `exaone4` and `qwen3` `model_type` support. These are both text-only decoder transformers close to existing supported families:
- `exaone4` — LLaMA-like with alternating sliding window / full attention layers ("LLLG" pattern). Similar to Gemma 2's alternating window scheme.
- `qwen3` — extends `qwen2` with QK LayerNorm (additional `q_norm` / `k_norm` tensors per layer) and thinking mode support. The core architecture is otherwise identical to `qwen2`.

### Phase 2: Additional Quantization Schemes

**Goal:** Extend `remember/` to cover the major quantization formats. Each scheme adds a new submodule under `remember/` and extends the parsing layer to detect its metadata.

- [x] GPTQ dequantization (`src/remember/gptq.rs`) — INT4/INT8 with group-wise scale + zero-point. Parse GPTQ metadata from safetensors, reconstruct full-precision weights. Bit-exact against PyTorch on 4 real models (2 quantizers × 2 bit widths), 6.5–12.2× faster than CPU PyTorch (AVX2). Loop fission for full AVX2 vectorization — **commit**
- [x] AWQ dequantization (`src/remember/awq.rs`) — activation-aware INT4 with per-group scales, no +1 zero-point offset. Packs along out_features (columns), unlike GPTQ (rows). Bit-exact against PyTorch on 2 real models (AutoAWQ GEMM), 4.7–5.7× faster than CPU PyTorch (AVX2). Loop fission applied from the start. Note: 8-bit AWQ path is unit-tested but no real 8-bit AWQ models exist in the standard AutoAWQ `.qweight` format — all "8-bit AWQ" on HuggingFace use `compressed-tensors` (vLLM) or are mislabeled 4-bit — **commit**
- [x] BitsAndBytes dequantization (`src/remember/bnb.rs`) — NF4, FP4, double-quant NF4/FP4, and INT8 (LLM.int8()). 4-bit uses 16-entry lookup table + per-block absmax; INT8 uses per-row absmax / 127.0. Bit-exact against PyTorch on 4 real models, 18–54× faster for NF4/FP4 (AVX2), 1.2× for INT8 (near bandwidth limit). Loop fission for NF4/FP4; single-pass AVX2 for INT8 (`vpmovsxbd` → `vcvtdq2ps` → `vmulps`). Format discovery via `hf-fm inspect` (remote header probing) — **commit**
- [x] Feature gates — each scheme behind its own feature flag (`gptq`, `awq`, `bnb`). Default features: `fp8` only — **commit**
- [x] Validation against real models for each scheme — **commits as needed** — **PUSH**

**Deliverable:** `anamnesis` v0.2.0 — all major quantization schemes supported. — **PUSH + tag `v0.2.0`**

**New dependencies:** None expected (pure bit manipulation), but feature-gated if any arise.

### Pre-Phase 3: BnB4 output shape recovery

**Goal:** BnB4 weights are stored flattened (`[N, 1]`). The current dequantization emits a 1D `[total_elements]` output shape (see `model.rs`). The original 2D shape (`[out_features, in_features]`) must be recovered from `config.json` for downstream consumers that expect shaped weight tensors.

- [x] Recover original weight shape for `BnB4` tensors from `quant_state.bitsandbytes__nf4`/`__fp4` companion tensor (`JSON` blob with `"shape"` field). No `config.json` needed — the shape is stored inside the safetensors file itself — **commit**

### Phase 3: NPZ/NPY Parsing

**Goal:** Extend the `parse/` layer to NumPy archives. This is the case where parsing alone suffices — nothing was forgotten, the weights just need extracting from a foreign container. Migrates candle-mi's tightly-coupled NPZ parser into anamnesis as a reusable, framework-agnostic module.

**Own the fast path.** Initial implementation wrapped `npyz` (v0.8.4), but benchmarking revealed 23× overhead vs raw I/O due to per-element deserialization. Replaced with a custom `NPY` header parser (~80 lines) and bulk `read_exact` — for LE data on LE machines (>99% of ML files), the raw bytes ARE the correct output. Uses `zip` v2 directly for `ZIP` extraction. Result: 84 ms for 302 MB (1.3× raw I/O overhead), **17.7× faster** than `npyz`, **4.9× faster** than candle-mi's custom parser.

- [x] NPZ integration module (`src/parse/npz.rs`) — custom `NPY` header parser with bulk `read_exact` data extraction. `parse_npz(path) -> HashMap<String, NpzTensor>`. Zero per-element deserialization for LE data on LE machines. BF16 interpretation layer (JAX `V2` void dtype). **3,586 MB/s** on 302 MB file (1.3× raw I/O overhead, 17.7× faster than `npyz`) — **commit**
- [x] `NpzTensor` type — framework-agnostic struct: `name: String`, `shape: Vec<usize>`, `dtype: NpzDtype`, `data: Vec<u8>`. The `NpzDtype` enum includes `BF16` which `NumPy` cannot represent natively — **commit**
- [x] Feature-gated behind `npz` feature (adds `zip` v2 with `deflate`) — **commit**
- [x] Validation against Gemma Scope SAE weights — already cached locally at `~/.cache/huggingface/hub/models--google--gemma-scope-2b-pt-res/` (`params.npz`, 302 MB, 5 F32 arrays: `W_dec` [16384×2304], `W_enc` [2304×16384], `b_dec` [2304], `b_enc` [16384], `threshold` [16384]). Parse, verify shapes and values match Python reference — **commit** — **PUSH**

**Deliverable:** `anamnesis` v0.3.0 — NPZ parsing works. candle-mi can migrate its NPZ dependency from internal to `anamnesis`. — **PUSH + tag `v0.3.0`**

**New dependencies:** `zip` v2 with `deflate` feature (direct dependency, no `npyz`). Feature-gated behind anamnesis's `npz` feature.

### Phase 3.5: PyTorch `.pth` Parsing

**Goal:** Add PyTorch `.pth` (state_dict) parsing and lossless conversion to safetensors. This enables loading pre-trained weights from repositories that only ship `.pth` files (e.g., AlgZoo's 400+ tiny models on GCS, plus thousands of older HuggingFace models). Unlike Phases 1–2, no dequantization is needed — `.pth` tensors are already full-precision (F32/F64/BF16/F16).

**Approach:** Implement a minimal pickle VM (~36 opcodes, not the full protocol) that interprets the `data.pkl` stream inside the ZIP archive, extracts tensor metadata (shape, dtype, storage reference), and reads raw bytes from `data/{index}` entries. Security boundary: explicit GLOBAL allowlist rejects non-`torch.*` callables. Lossless format conversion to safetensors via `safetensors::tensor::serialize_to_file`. Feature-gated behind `pth`.

**Detailed plan:** See `docs/archive/PLAN-PTH-v0.3.1.md`.

- [x] Extract `byteswap_inplace` from `npz.rs` to shared `src/parse/utils.rs` — **commit**
- [x] Pickle VM + tensor extraction (`src/parse/pth.rs`) — minimal stack machine, GLOBAL allowlist, storage cache for shared storage, stride handling — **commit**
- [x] Test fixtures — 3 AlgZoo `.pth` models (2–3.5 KB each) from GCS + Python-generated JSON reference manifests — **commit**
- [x] Cross-validation tests (`tests/cross_validation_pth.rs`) — byte-exact comparison against `PyTorch` on 3 AlgZoo models (RNN + Transformer, newer and older ZIP formats) — **commit**
- [x] Safetensors conversion (`src/remember/pth.rs`) — lossless format writer, byte-exact roundtrip verified — **commit**
- [x] `ParsedPth` + `PthInspectInfo` — inspect/to_safetensors methods, Display impl — **commit**
- [x] CLI integration (`src/bin/main.rs`) — format dispatch by extension + ZIP magic, `parse`/`inspect`/`remember` for `.pth` — **commit**
- [x] Module wiring — `mod.rs`, `lib.rs`, `Cargo.toml` feature gate, `error.rs` cfg update — done incrementally across prior commits

**Deliverable:** `anamnesis` v0.3.1 — PyTorch `.pth` state_dict parsing + safetensors conversion. — **PUSH + tag `v0.3.1`**

**New dependencies:** None (reuses `zip` v2 from `npz`). Feature-gated behind `pth`.

### Phase 4: GGUF Parsing & Dequantization

**Status:** Complete (`v0.4.0` published). Parser + all 12 block-quant dequantisation kernels + streaming API + cross-validation against `llama.cpp` reference (10/12 kernels bit-exact, 6.3–31.3× faster than Python reference).

**Goal:** Add support for GGUF, the dominant format for local inference (~166,000 models on HuggingFace as of March 2026). GGUF is to llama.cpp/Ollama/LM Studio what safetensors is to HuggingFace Transformers. No standalone, framework-agnostic Rust crate exists for GGUF dequantization — candle-core has GGUF support but it is tightly coupled to candle's tensor types and inference pipeline.

**Approach:** Parse GGUF metadata and tensor layout. Dequantize K-quant types (`Q2_K`–`Q8_K`) and legacy types (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`) to BF16 using the same loop-fission + auto-vectorization strategy as GPTQ/AWQ/BnB. Feature-gated behind `gguf`.

**Key projects studied:**
- **ggml-org/ggml** (`src/ggml-common.h`, `src/ggml-quants.c`) — canonical block struct layouts with `_Static_assert` byte counts and scalar `dequantize_row_*` reference implementations. **Used as the ground truth for every kernel in this phase** (ported verbatim with CONVENTIONS annotations applied).
- **candle-core `quantized`** (`k_quants.rs`) — secondary math reference for K-quants; not depended on.
- **gguf-rs-lib** — considered as a parsing dependency but rejected in favour of a lean in-house parser (matches the `.npy` and `.pth` pattern, keeps all error paths inside `AnamnesisError`).
- **llama-gguf (Lexmata)** — pure Rust reimplementation of llama.cpp with GPU dequant kernels; not used.

- [x] **GGUF file parser** (`src/parse/gguf.rs`, commit `2acaf1a`) — lean in-house parser for `GGUF` v2 and v3. Memory-mapped via `memmap2` (reused from `pth`), returns `Cow::Borrowed` tensor views with zero per-tensor heap allocation. Reads header, metadata KV pairs (all 13 value types including nested `ARRAY`), and the tensor info table; resolves absolute tensor-data offsets from the `general.alignment` metadata key (default 32 B). Adversarial-input DoS guards on tensor count (1 M), KV count (1 M), string length (16 MiB), array length (16 M), array nesting depth (4), tensor dimensions (8), and element product (1 T). Public types: `GgufType`, `GgufMetadataValue`, `GgufMetadataArray`, `GgufTensor`, `GgufTensorInfo`, `GgufInspectInfo`, `ParsedGguf`. **21 unit tests.** **commit**
- [x] **K-quant dequantization** (`src/remember/gguf.rs`, commit `cc4ecf8`) — scalar reference kernels for `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` (256-element super-blocks). Each block is processed with two-pass loop fission: pass 1 unpacks the packed-bit storage into an `[f32; 256]` stack scratch buffer (L1-resident), pass 2 walks the scratch and emits `BF16` bytes via the shared `f32_bits_to_bf16_bits` helper from `remember::fp8`. `get_scale_min_k4` (Q4_K/Q5_K's 6-bit packed-scale extractor) and `q3_k_unpack_scales` (Q3_K's `kmask1`/`kmask2` permute) are ported verbatim as private `#[inline]` helpers with their own unit tests — the two most error-prone bit-packing pieces are verifiable in isolation. **commit**
- [x] **Legacy quant types** (`src/remember/gguf.rs`, commit `cc4ecf8`) — scalar kernels for `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1` (32-element blocks). `Q8_1` is a trivial variant of `Q8_0` (same `d * qs[j]` formula; the auxiliary `d × Σ qs` field is ignored for reconstruction). Landed together with the K-quants in a single commit — the loop-fission template is identical; only the per-type pass-1 unpack differs. **commit**
- [x] **Streaming dequant API** (`dequantize_gguf_blocks_to_bf16`, commit `b6610fe`) — `FnMut(&[u8]) -> Result<()>` sink closure receives one block's worth of `BF16` bytes at a time (64 B legacy, 512 B K-quant). Peak heap is O(one scratch + one block buffer) ≈ 1.5 KB, independent of tensor size — enabling dequantisation of 70 B-parameter models on modest-RAM machines by streaming directly to disk. The `Vec`-returning `dequantize_gguf_to_bf16` is now a thin wrapper around the streaming variant; both entry points share the same validation and the same scalar kernels via a generic `run_legacy_kernel` / `run_super_kernel` outer-loop helper.
- [x] **Algorithmic audit fixes + consistency pass** (commits `b6610fe`, `3156104`) — `Vec::with_capacity` + `extend_from_slice` instead of `vec![0u8; n]` (no zero-init memset); `chunks_exact` outer loop eliminates per-block bounds checks; infallible `read_f16_bytes([u8; 2]) -> f32` / `read_f32_bytes([u8; 4]) -> f32` replace the old `Result`-returning readers; `n_elements.checked_mul(2)` overflow guard catches 32-bit targets with > 2 GiB of `BF16` output; `read_scales12` helper deduplicates the 12-byte packed-scale load across Q3_K/Q4_K/Q5_K. **30 unit tests** after the refactor.
- [x] **Feature-gated behind `gguf` feature** — added in commit `2acaf1a` as part of the parser commit (`gguf = ["dep:memmap2"]` in `Cargo.toml`). Reuses `memmap2` (already a `pth` dep) and `half` (already mandatory). No new third-party crate in any Phase 4 commit.
- [x] **Cross-validation against `llama.cpp` reference dequantization** (commit `73f8e74`) — 10 of 12 production kernels bit-exact (0 ULP) against the `gguf` Python package's `dequantize` function (the official `ggml-org` reference mirroring `ggml-quants.c`'s `dequantize_row_*`). Legacy quants: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`. K-quants: `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`. Fixtures from bartowski SmolLM2-135M-Instruct and TheBloke TinyLlama-1.1B-Chat (65 536-element slices). `Q8_1` and `Q8_K` are not shipped by any real model (internal `llama.cpp` activation quant types) and are already covered by unit tests. **6.3–31.3× faster** than the Python reference (AVX2). **10 integration tests.** — **PUSH + tag `v0.4.0`**

**Deferred follow-ups:** every out-of-scope item is rehomed to **Phase 4.5: GGUF Completeness** (`IQ*`/`TQ*`/`MXFP4` kernels — targeting `v0.4.2`) and **Phase 7: CPU SIMD Pass** (cross-format AVX2/NEON pass-2 SIMD). User-facing polish (GGUF CLI subcommands, `ParsedGguf::dequantize_tensor`) is pulled into v0.4.1 alongside the in-memory safetensors API from the candle-mi dogfooding report. Big-endian GGUF v3 support has no committed target — the parser detects byte-swapped magic and returns a clear `Unsupported` error, which is enough until a real big-endian model ships.

**Deliverable:** `anamnesis` v0.4.0 — GGUF parsing + dequantization works end-to-end with bit-exact `llama.cpp`-validated output. anamnesis becomes the only Rust crate that can parse *both* safetensors-based (GPTQ/AWQ/BnB/FP8) and GGUF-based quantized models and dequantize everything to BF16. — **PUSH + tag `v0.4.0`**

**New dependencies:** None. The `gguf` feature pulls in `memmap2` (already used by `pth`) and relies on `half` (already mandatory). No third-party GGUF parser in the dependency tree.

### Phase 4 patch: API polish + dogfooding (v0.4.1)

**Goal:** Quick backward-compatible release bundling two GGUF polish items pulled forward from Phase 4.5 and one in-memory safetensors API addition requested by candle-mi dogfooding. Unblocks candle-mi stoicheia module (agnostic `.pth` loading) and gives GGUF users CLI + convenience-method access without waiting for the full `IQ*`/`TQ*`/`MXFP4` kernel work.

**Dogfooding report:** `docs/dogfooding-feedbacks/in-memory-safetensors-for-candle-mi.md` (internal, not tracked in the repo) — candle-mi's stoicheia module needs an in-memory path from `.pth` bytes to safetensors bytes (`VarBuilder::from_buffered_safetensors`). The existing `pth_to_safetensors` writes to disk; the new `pth_to_safetensors_bytes` returns `Vec<u8>`.

- [x] **`pth_to_safetensors_bytes` + `ParsedPth::to_safetensors_bytes`** — in-memory `.pth` → safetensors conversion returning `Vec<u8>` instead of writing to disk. Enables downstream crates (candle-mi) to load `.pth` files without a temp file round-trip. Re-export from `lib.rs`. **5 new tests** (2 unit + 3 integration roundtrip-via-bytes). ~50 lines — **commit**
- [x] **`ParsedGguf::dequantize_tensor` convenience method** — thin wrapper that infers `n_elements` from `shape.iter().try_fold(checked_mul)` and slices the mmap at `data_offset..data_offset + byte_len` before delegating to `dequantize_gguf_to_bf16`. ~40 lines — **commit**
- [x] **GGUF CLI subcommands** — extend `src/bin/main.rs` format detection to recognise the `"GGUF"` magic and add `amn parse model.gguf`, `amn inspect model.gguf`, and `amn remember model.gguf --to bf16 -o out.safetensors`. Dequantizes quantized tensors to `BF16`, passes through non-quantized tensors with their original dtype, reverses GGUF MSB-first shape to safetensors row-major. ~130 lines — **commit** — **PUSH + tag `v0.4.1`**

**Deliverable:** `anamnesis` v0.4.1 — in-memory safetensors API for `.pth`, GGUF CLI subcommands, and `dequantize_tensor` convenience method. ~100 lines total, fully backward compatible. — **PUSH + tag `v0.4.1`**

### Phase 4.5: GGUF Completeness

**Goal:** Close the last remaining coverage gap in GGUF dequantisation so that anamnesis can handle every GGUF block type shipping on HuggingFace today. `v0.4.0` covers the 12 block types that back most mainstream models (`Q4_0`–`Q8_1`, `Q2_K`–`Q8_K`), but a growing fraction of 2025–2026 GGUF uploads use the newer `IQ*` family — `IQ4_XS` in particular has become a common "small but accurate" quant for many Llama 3, Qwen 2.5, and Mistral Nemo variants — plus a handful of models ship `TQ*` or `MXFP4`. Without those kernels, anamnesis rejects real files with `AnamnesisError::Unsupported`.

**Approach:** Port the scalar `dequantize_row_*` reference functions for the remaining block types from `ggml-quants.c` using the same loop-fission template as Phase 4. Most of the work is verbatim translation of the reference kernels plus verbatim copying of the lattice / codebook constant tables that the `IQ*` family uses (`iq2xxs_grid: [u64; 256]`, `iq3s_grid`, `iq1s_grid`, and siblings). Each variant has a distinct block struct layout documented in `ggml-common.h`; the test playbook is unchanged from Phase 4 — hand-constructed single-block fixtures per type, plus bit-exact cross-validation against `llama.cpp` reference output.

- [x] **`IQ4_NL` and `IQ4_XS` dequant kernels** (`src/remember/gguf.rs`, commits `486fa85` + `89abaa6`) — non-linear 4-bit quants (`IQ4_NL` 32-element at 18 B/block, `IQ4_XS` 256-element super-block at 136 B/block) sharing a single 16-entry `kvalues_iq4nl` codebook constant. Ported verbatim from `ggml-quants.c` using the Phase 4 two-pass loop-fission template. Bit-exact (0 ULP) against the `gguf` Python reference on 65 536-element slices from `bartowski/SmolLM2-135M-Instruct-GGUF` (6 new unit tests + 2 new cross-validation tests). First `IQ*` kernels in the crate; `IQ4_XS` is the most widely used member of the `IQ*` family on HuggingFace.
- [x] **`IQ2_XXS`, `IQ2_XS`, `IQ2_S` dequant kernels** (`src/remember/gguf.rs`, commits `cc83de8` + `6385c73`) — three 2-bit super-quants (66 / 74 / 82 B/block) sharing a lattice-codebook design: `IQ2XXS_GRID: [u64; 256]`, `IQ2XS_GRID: [u64; 512]`, `IQ2S_GRID: [u64; 1024]`, plus the `ksigns_iq2xs` / `kmask_iq2xs` sign tables (~14 KB total), all ported verbatim from `ggml-common.h` into a private `iq_grids` submodule at the bottom of the file. Bit-exact (0 ULP) against the `gguf` Python reference on 65 536-element slices from `bartowski/Mistral-7B-Instruct-v0.3-GGUF` (`IQ2_XXS` + `IQ2_XS`) and `bartowski/Qwen2.5-0.5B-Instruct-GGUF` IQ2_M mix (`IQ2_S`). Discovered along the way: `Mistral-7B-v0.3-IQ2_S.gguf` is misleadingly named — it ships `IQ2_XS` + `IQ3_S`, no `IQ2_S`. 7 new unit tests + 3 new cross-validation tests.
- [x] **`IQ3_XXS` and `IQ3_S` dequant kernels** (`src/remember/gguf.rs`, commits `acdcfcd` + `62b4aa3`) — two 3-bit super-quants (98 / 110 B/block) sharing two new codebook grids: `IQ3XXS_GRID: [u32; 256]` (1 KB) and `IQ3S_GRID: [u32; 512]` (2 KB). Both reuse the Phase 4.5 step 2 `write_signed_grid` helper — the combined-grid/signs packing format is shared across every sign-masked `IQ*` kernel. `IQ3_S` introduces the unusual odd-integer scale formula `d × (1 + 2·nibble)` and pairs low/high nibbles of `scales[outer]` across two consecutive sub-blocks. Bit-exact (0 ULP) against the `gguf` Python reference on 65 536-element slices from `bartowski/Mistral-7B-Instruct-v0.3-GGUF` — a single 2.64 GB download (`Mistral-7B-Instruct-v0.3-IQ3_XXS.gguf`) covers both fixtures because that file ships 96 `IQ3_XXS` tensors + 33 `IQ3_S` tensors. 6 new unit tests + 2 new cross-validation tests (3.32× / 4.37× faster than Python reference, release-mode best-of-5).
- [x] **`IQ1_S` and `IQ1_M` dequant kernels** (`src/remember/gguf.rs`, commits `16bd880` + `ecaca11` + `891e4b6`) — two 1-bit super-quants, smallest footprint in the IQ family. `IQ1_S` (50 B/block, top-level `d: f16`, 11-bit grid index, ±`IQ1S_DELTA = 0.125` additive bias); `IQ1_M` (56 B/block, **no top-level `d`** — super-block scale reconstructed from a scattered 16-bit pattern across `scales[8]` reinterpreted as `f16`). Both share the 2048-entry `IQ1S_GRID: [u64; 2048]` codebook of signed `i8` 8-element vectors (~16 KB, the largest single grid in the crate). Inner-loop math is `dl × (grid[j] + delta)` — additive bias instead of IQ2/IQ3's multiplicative ±1 sign — needing the new `write_delta_grid` helper. Bit-exact (0 ULP) against the `gguf` Python reference on 65 536-element slices from `bartowski/Mistral-7B-Instruct-v0.3-GGUF` (separate `IQ1_S.gguf` and `IQ1_M.gguf` files; no shared-file trick available like step 3). 6 new unit tests + 2 new cross-validation tests (13.77× / 7.88× faster than Python reference, release-mode best-of-5 — fastest IQ kernels in the crate).
- [x] **`TQ1_0` and `TQ2_0` dequant kernels** (`src/remember/gguf.rs`, commits `72f8e3c` + `111de18` + `53dd3ab`) — two ternary super-quants (54 / 66 B/block) decoding to `{-d, 0, +d}`. `TQ1_0` uses base-3 packing (5 ternaries per `qs` byte, 4 per `qh` byte) decoded via the `pow3 = [1, 3, 9, 27, 81, 243]` multiplication trick. `TQ2_0` is plain 2-bit packing. New `decode_pow3_ternary` helper alongside the existing `write_signed_grid` / `write_delta_grid` family. **First step using synthetic fixtures** — only ~15 BitNet-derivative GGUFs ship TQ types on HuggingFace, but Python `gguf.quants.quantize()` implements both, so a deterministic synthetic random tensor (seed=42, scale=0.1) is the practical fixture source. Bit-exact (0 ULP) against the `gguf` Python reference. 5 new unit tests + 2 new cross-validation tests (35.59× / 26.31× faster than Python reference, release-mode best-of-5 — fastest GGUF kernels in the crate, beating Q5_0's 31.3× record).
- [x] **`MXFP4` dequant kernel** (`src/remember/gguf.rs`, commits `b87d877` + `acfe8a6` + `89e596d`) — 32-element microscaling FP4 (OCP MX standard, added to `ggml` in 2024), 17 B/block: `e: u8` (E8M0 byte exponent) + `qs[16]` (4-bit packed). Distinct from the `IQ*` / `TQ*` family because it uses a standardised IEEE-like sub-block exponent (`E8M0`) rather than a learned codebook, decoded by a new `e8m0_to_fp32_half` helper that matches `llama.cpp`'s `ggml_e8m0_to_fp32_half` (no NaN guard for `e == 0xFF`, deviating from raw OCP MX spec). 16-entry signed `i8` codebook (`K_VALUES_MXFP4`, storing 2× the OCP E2M1 magnitudes) with the doubling cancelled by the half-scale exponent. Same low/high split-nibble layout as `Q4_0` / `IQ4_NL` via the existing `run_legacy_kernel` runner. Bit-exact (0 ULP) against the `gguf` Python reference on a deterministic synthetic fixture (Python `gguf.quants.quantize()` supports MXFP4 too — same synthetic-fixture path as TQ1_0/TQ2_0 from step 5). 4 new unit tests + 1 new cross-validation test (30.14× faster than Python reference, release-mode best-of-5).
- [x] **Cross-validation extension** — landed incrementally with steps 1–6: every `IQ*` / `TQ*` / `MXFP4` kernel ships its own cross-validation test against the `gguf` Python reference (mirrors `ggml-quants.c`). Bit-exactness contract holds at 0 ULP for all 22 of 22 production kernels — **PUSH + tag `v0.4.2`**.

**Deliverable:** `anamnesis` v0.4.2 — anamnesis now dequantises every GGUF block type shipping on HuggingFace. `IQ*`/`TQ*`/`MXFP4` are the last meaningful coverage gap; after this release anamnesis is a drop-in replacement for `llama.cpp`'s CPU dequant path. — **PUSH + tag `v0.4.2`**

*Postscript (Phase 7.10): "the last coverage gap" held until upstream `ggml` added `NVFP4`, `Q1_0` and `Q2_0` in 2026, and a user's `NVFP4` file was refused outright ([issue #15](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/15)). [Phase 7.10](#phase-710-gguf-nvfp4-q1_0-and-q2_0-issue-15) closed it again, and added the weekly upstream check that would have caught it first.*

**New dependencies:** None. Reuses the `gguf` feature gate, `memmap2`, and `half` from Phase 4.

**Explicitly out of scope:**

- **Big-endian GGUF v3 support** — the parser detects byte-swapped magic and returns `Unsupported`. A reader rewrite can reuse `parse::utils::byteswap_inplace` if demand ever materialises, but no mainstream model is distributed big-endian today. No committed target.
- **CPU SIMD optimisation of pass 2** — cross-cutting optimisation that would benefit FP8, GPTQ, AWQ, and BnB equally, not just GGUF. See [Phase 7: CPU SIMD Pass](#phase-7-cpu-simd-pass).
- **Remote-only NPZ inspection (HTTP-range probe)** — rehomed to its own scheduled milestone, [Phase 4.7](#phase-47-remote-only-npz-inspection-reader-generic-api), shipping in `v0.4.3` ahead of Phase 5.

### Phase 4.7: Remote-only NPZ inspection (Reader-generic API)

**Goal:** Eliminate the bandwidth cliff candle-mi v0.1.10 dogfooding (GemmaScope `open()` flow, 2026-04-30) hit when a 288 MiB layer-0 NPZ download was wasted just to read 16 bytes of `W_enc` shape metadata. Add a reader-generic `inspect_npz_from_reader<R: Read + Seek>` so callers can plug in any positional source — including an HTTP-range-backed adapter — without anamnesis itself taking on a network or TLS dependency. Cuts candle-mi's GemmaScope `open()` cold-start from ~30 s on a 100 Mbps link to <1 s. Call site reference: `candle-mi/src/clt/mod.rs::open_gemmascope` (TODO comment marks the spot).

**Approach:** Lift the file-opening boilerplate out of the existing `inspect_npz(path)` and re-express it as a thin wrapper over a new `inspect_npz_from_reader<R: Read + Seek>(reader: R) -> Result<NpzInspectInfo>`. ZIP places its central directory at the end of the file and `zip::ZipArchive::new` already accepts any `R: Read + Seek`; the existing per-entry `parse_npy_header` flow translates verbatim — only the I/O substrate changes. Anamnesis stays HTTP-free; remote inspection is composed at the call site by feeding an HTTP-range-backed `Read + Seek` adapter (which `hf-fm` already implements for safetensors and can extend to NPZ). Architectural fit: this is the same "parse from reader" doctrine the rest of the crate already follows (`parse_npy_header(&mut impl Read)`, the safetensors header parser, the GGUF mmap reader) — the public API surface just hadn't been pushed up to the inspect layer yet.

- [x] **`inspect_npz_from_reader<R: Read + Seek>` public function** (`src/parse/npz.rs`, commit `660850a`) — accepts any `Read + Seek` source, returns `NpzInspectInfo` exactly as today. `inspect_npz(path)` is now a two-line wrapper that opens a `std::fs::File` and delegates. `NpzInspectInfo` / `NpzTensorInfo` / `NpzDtype` unchanged (already public from v0.3.0). Re-exported from `parse/mod.rs` and `lib.rs` alongside the existing `inspect_npz`.
- [x] **In-memory cursor coverage test** (`src/parse/npz.rs`, `tests/cross_validation_npz.rs`, commit `660850a`) — `inspect_path_and_reader_agree_on_gemma_scope_fixture` asserts field-for-field parity between `inspect_npz(path)` and `inspect_npz_from_reader(Cursor::new(&bytes))` on the real Gemma Scope SAE fixture. Plus three in-module unit tests: `inspect_from_reader_matches_path` (multi-array in-memory archive), `inspect_from_reader_empty_archive`, `inspect_from_reader_rejects_fortran_order`.
- [x] **Range-read access pattern documentation** (`src/parse/npz.rs` rustdoc, commit `660850a`) — the rustdoc on `inspect_npz_from_reader` documents the three logical fetches an HTTP-range adapter must serve (EOCD scan ~64 KiB, central directory ~few KiB, per-entry local file header + NPY header ~512 B), and the prefetch-on-first-seek caching shape that amortises round trips to ~7 small range requests on a typical 5-array Gemma Scope `params.npz` (well under 100 KiB instead of the full ~300 MiB download).

**Phase complete.** The three implementation steps above shipped in commit `660850a`; `v0.4.3` was tagged on 2026-05-01 (commit `9468d03`) and the publish workflow pushed it to crates.io (run `25206873389`, 54 s). — **PUSH + tag `v0.4.3`** ✓

**Deliverable:** `anamnesis` v0.4.3 — reader-generic NPZ inspection. candle-mi (and any other downstream consumer) can now inspect a remote NPZ archive without materialising the data segment by composing `inspect_npz_from_reader` with an HTTP-range-backed `Read + Seek` adapter. Backward compatible: the existing `inspect_npz(path)` entry-point is unchanged (now implemented as a 2-line wrapper). No new dependencies, no feature gate — the whole change is a public-API extension on the already-shipping `npz` feature. — **PUSH + tag `v0.4.3`**

**New dependencies:** None. Reuses the existing `npz` feature gate, the existing `zip` v2 dep, and the existing `NpzInspectInfo` types.

**Why reader-generic, not built-in HTTP:** A `npz-remote` feature with an embedded HTTP/TLS transport (e.g., `ureq` + rustls) was considered and rejected. Reasons: (a) anamnesis's dep tree is consciously lean — adding TLS would expand the audit surface and re-trigger the full publish dry-run gauntlet for a single download-orchestration concern; (b) HTTP belongs in `hf-fm`, which already range-reads safetensors and is the natural home for a `Read + Seek` HTTP adapter; (c) the reader-generic API has the additional payoff of in-memory `Cursor<&[u8]>` inspection, mirroring the in-memory path the v0.4.1 candle-mi dogfooding round opened on the `.pth` side. The HTTP convenience layer can land later in a dedicated crate or as an opt-in feature if multiple downstream users request it.

**Explicitly out of scope:**

- **Built-in HTTP transport** — see "Why reader-generic, not built-in HTTP" above. The HTTP-range-backed `Read + Seek` adapter lives in `hf-fm` (or any other downstream caller), not in anamnesis.
- **Remote `parse_npz` (data-fetching variant)** — only `inspect_npz_from_reader` (metadata-only) is in scope. A reader-generic `parse_npz_from_reader` is a natural follow-up if a concrete downstream need arises, but the current dogfooding signal is exclusively about inspection (16 bytes of shape metadata), not data extraction.

### Phase 4.8: Reader-generic safetensors header parsing

**Goal:** Mirror Phase 4.7's reader-generic doctrine on the safetensors path. Add `parse_safetensors_header_from_reader<R: Read>` so any caller bringing a `Read` source can extract the header without materialising the full file. Unblocks `hf-fm` v0.11.1 (the planned retirement of `hf-fm`'s bespoke `fetch_header_bytes` parser) and removes the only remaining duplicated format-knowledge between the two crates.

**Approach:** The safetensors header is sequential at the start of the file: 8-byte little-endian length prefix, then exactly that many bytes of `JSON`. **No `Seek` is needed** — a plain `Read` suffices. Lift the file-opening boilerplate out of the existing always-on mmap-based `parse()` and expose a reader-generic primitive that reads the prefix, reads the header bytes, and delegates to the existing `parse_safetensors_header(&[u8])`. The `ParsedModel` struct continues to be created exclusively by `parse(path)` (which still mmaps); the new entry-point returns just `SafetensorsHeader` for inspect-only flows. Backward compatible: `parse(path)` and `parse_safetensors_header(&[u8])` are unchanged.

- [x] **`parse_safetensors_header_from_reader<R: Read>` public function** (`src/parse/safetensors.rs`, commit `9a79973`) — reads the 8-byte LE length prefix, reads `header_len` bytes of `JSON` header, then bypasses `safetensors::SafeTensors::read_metadata` (which would require the data section to be present in the buffer) by deserialising the `JSON` directly via `serde_json::from_slice` into `safetensors::tensor::Metadata`. The slice-based and reader-based paths share a private `build_header_from_metadata` helper so both produce field-for-field identical `SafetensorsHeader`s. A 100 MiB sanity cap on the declared header length bounds the worst-case allocation an adversarial source can trigger. Both `parse_safetensors_header` and the new function are now re-exported from the crate root, joining the existing path-based `parse`. ~150 LOC including the helper, the cap constant, and rustdoc.
- [x] **Cross-validation against the upstream `safetensors` Python library** (`tests/fixtures/safetensors_reference/`, `tests/cross_validation_safetensors.rs`, commit `5531720`) — the spec wording "across the existing `FP8` / `GPTQ` / `AWQ` / `BnB` fixtures" is realised as four small `.safetensors` fixtures (340 B–2 KiB each) plus a sibling `<scheme>.expected.json` reference for each, recording exactly what `safetensors.safe_open` reports about that file's header. The references are produced by `generate.py` (`PyTorch` for `FP8` weights via `torch.float8_e4m3fn`, `numpy` for everything else) and triple-checked: raw 8-byte length prefix + `JSON` parse per spec, cross-checked against `safetensors.safe_open`. Five new integration tests (one per scheme + one on-disk `File` reader cover) assert that **both** anamnesis entry points reproduce the Python-sourced reference field-for-field on `header_size`, file metadata, and per-tensor `name`/`dtype`/`shape`/`data_offsets`. A final `headers_must_agree` step locks the fields the Python library does not expose (anamnesis-detected scheme + scheme-specific configs + role classifications). Plus 5 new unit tests in `parse::safetensors::tests` covering minimal substrate equivalence and the three error paths (truncated prefix → `Io`, oversized declared length → `Parse` without allocating, truncated `JSON` tail → `Io`). Total fixture footprint ~5 KiB, all `include_bytes!`/`include_str!`-baked.
- [x] **Range-read access pattern documentation + source-context convention** (`src/parse/safetensors.rs` rustdoc, commit `9a79973`) — full rustdoc on `parse_safetensors_header_from_reader` covering `# Range-read access pattern` (the two contiguous fetches an `HTTP`-range adapter must serve: 8 bytes at offset 0, then `header_len` bytes at offset 8 — total transfer ≈ header size, ~1 MiB on a multi-GB shard, vs the full file), `# Errors`, `# Source context` (the convention fixed in commit `b3b7df8`), and `# Memory`. New "Safetensors Header Inspection" section in [`README.md`](README.md) mirrors the existing `NPZ` entry, and the `lib.rs` crate-level docs surface all three header-parsing entry points (path / slice / reader) in one place.

**Deliverable:** `anamnesis` v0.4.4 — reader-generic safetensors header parsing with proper external cross-validation. Unblocks `hf-fm` v0.11.1 (remote safetensors via anamnesis), retiring the duplicated bespoke parser in `hf-fm/src/inspect.rs::fetch_header_bytes`. — **PUSH + tag `v0.4.4`**

**New dependencies:** None.

**Why no `Seek`:** the safetensors header lives at file offsets `[0, 8 + length)` — exactly the bytes a sequential `Read` produces in order. A `Read + Seek` constraint would force HTTP-range adapters to handle seek-back even though no parser code seeks backwards. Keeping the constraint at `Read` means the simplest possible HTTP-range implementation works (one connection, two contiguous range fetches, never seek-back).

**Source-context convention** *(applies across Phases 4.8 / 4.9 / 4.10)*: errors from the reader-generic primitives describe the **format-level problem** (e.g., *"safetensors header length read failed"*, *"GGUF tensor info malformed"*), **not** the source identity (filename, URL, repo id). The functions are reader-agnostic — the source could be a file, an in-memory `Cursor`, or an HTTP-range adapter. Callers that have a source name should wrap the returned error with that context (that is hf-fm's role in v0.11.1+). This matches anamnesis's existing convention (`parse_safetensors_header(&[u8])` and `inspect_npz_from_reader` already return source-agnostic errors). The recommended rustdoc shape for the new entry-point makes this explicit:

```rust
/// Parses a safetensors header from any `Read` source.
///
/// # Errors
///
/// Returns [`AnamnesisError::Io`] if the reader fails to produce the
/// requested bytes (8-byte length prefix or `length` bytes of JSON).
/// Returns [`AnamnesisError::Parse`] if the header bytes are malformed.
///
/// # Source context
///
/// Errors describe the **format-level problem**, not the source
/// identity. The function is reader-agnostic — the source could be a
/// file, an in-memory `Cursor`, or an HTTP-range adapter. Callers that
/// have a source name (filename, URL, etc.) should wrap the returned
/// error with that context. See the crate-level docs for the
/// recommended pattern.
```

The same `# Source context` block (with format name swapped) should appear on `inspect_gguf_from_reader` and `inspect_pth_from_reader`, so all four reader-generic primitives (`inspect_npz_from_reader` already shipped + the three new ones) document the convention uniformly.

### Phase 4.9: Reader-generic GGUF inspection

**Goal:** Add `inspect_gguf_from_reader<R: Read + Seek>` so any caller bringing a positional source can extract GGUF metadata (header, KV pairs, tensor info table) without materialising the data segment. Unblocks `hf-fm` v0.11.2 (remote GGUF inspection — the originally-promised v0.11.0 feature, now landing on the `HttpRangeReader` adapter `hf-fm` builds in v0.11.0).

**Approach:** The current `parse_gguf` walks a `Cursor<&[u8]>` over a `memmap2::Mmap`. Generalise the cursor to `Read + Seek` so the same adversarial-input-guarded logic works against any positional source. The path-based `parse_gguf(path)` becomes a thin wrapper that mmaps the file and delegates. The existing public types (`ParsedGguf`, `GgufInspectInfo`, `GgufTensor`, `GgufTensorInfo`, `GgufType`, `GgufMetadataValue`, `GgufMetadataArray`) all carry over unchanged — only the I/O substrate is parameterised. Adversarial-input guards (caps on tensor count, KV count, string length, array length, nesting depth, dimension count, element product) are preserved verbatim.

- [x] **Refactor `parse_gguf` cursor pattern off `memmap2::Mmap`** (`src/parse/gguf.rs`, commit `87720ca`) — the slice-based `Cursor<'a>` over `memmap2::Mmap` is replaced by a generic `GgufReader<R: Read + Seek>` running over any positional substrate. The path-based `parse_gguf(path)` is now a thin wrapper that mmaps the file and delegates to a new `parse_gguf_from_reader` core via `std::io::Cursor` over the mapping. The `ParsedGguf` zero-copy tensor-data contract and every adversarial-input guard (caps on tensor count, KV count, string length, array length, nesting depth, dimension count, element product, per-tensor alignment, end-of-data bounds) are preserved verbatim; all 17 prior `parse::gguf::tests` pass unchanged.
- [x] **`inspect_gguf_from_reader<R: Read + Seek>` public function** (`src/parse/gguf.rs`, `src/parse/mod.rs`, `src/lib.rs`, commit `e94c0ed`) — accepts any `Read + Seek` source, returns `GgufInspectInfo` field-for-field identical to `parse_gguf(path).inspect()`. A shared `build_inspect_info` helper consumes the parsed front matter so the two entry points are guaranteed substrate-equivalent — every field of the resulting `GgufInspectInfo` is computed by the same code regardless of which entry point produced it. Re-exported from `parse/mod.rs` and the crate root, joining the existing reader-generic family (`parse_safetensors_header_from_reader`, `inspect_npz_from_reader`).
- [x] **In-memory cursor coverage + range-pattern docs** (`src/parse/gguf.rs`, `tests/cross_validation_gguf.rs`, commit `a8909f2` + real-fixture follow-up commit `c0f7a06`) — 4 in-module unit tests on synthetic GGUFs (`inspect_from_reader_matches_path_minimal`, `inspect_from_reader_matches_path_mixed_dtypes`, `inspect_from_reader_accepts_header_only_file`, `inspect_from_reader_propagates_parse_errors`) plus an `#[ignore]`-gated integration test (`substrate_equivalence_real_gguf_models`) that walks every `*.gguf` under `tests/fixtures/gguf_reference/models/` and asserts equivalence against the path-based variant. Locally-confirmed substrate-equivalent on 17 of 17 real GGUFs spanning 4 architectures × 11 distinct dtypes × 84 MiB to 2.7 GiB: `bartowski/SmolLM2-135M-Instruct` (8 quants), `bartowski/Mistral-7B-Instruct-v0.3` (5 quants), `bartowski/Qwen2.5-{0.5,1.5}B-Instruct-IQ2_M`, `TheBloke/TinyLlama-1.1B-chat-v1.0` (Q2_K, Q5_0). Full rustdoc on `inspect_gguf_from_reader` covers the `# Range-read access pattern`, `# Source context`, and `# Memory` sections, mirroring the Phase 4.7 / 4.8 conventions. **Bonus: Tier 1 perf win (commit `c1b85bb`)** — the user-supplied reader is wrapped internally in `BufReader<R>` (64 KiB), collapsing the parser's many small `read_exact` calls into one syscall per buffer-fill on a `File` substrate. Reader/mmap ratio collapsed from median 51.7× / mean 56.6× (slower) to median 1.0× / mean 1.0× (parity). `tests/bench_gguf_inspect_adhoc.rs` lands the regression-detection harness; `docs/perf-experiments.md` Experiment 5 records method + numbers + trade-offs accepted. **PUSH + tag `v0.4.5`**

**Deliverable:** `anamnesis` v0.4.5 — reader-generic GGUF inspection. Unblocks `hf-fm` v0.11.2 (remote GGUF inspect). A 2 GiB quantised GGUF inspectable in a few range requests fetching the front-loaded metadata — no weight data downloaded. — **PUSH + tag `v0.4.5`**

**New dependencies:** None. Reuses the existing `gguf` feature gate, `memmap2`, and the existing public types.

**Why `Read + Seek` (and not just `Read`) for GGUF:** unlike safetensors's prefix-then-JSON layout, GGUF's parser reads back-and-forth across the front matter (e.g., it computes the absolute tensor-data offset by combining the relative offsets in the tensor-info table with the post-tensor-info `data_section_start`, then validates per-tensor alignment relative to that anchor). The simplest correct refactor preserves the existing positional access pattern via `Seek`. A pure-`Read` reformulation is possible but would require restructuring the parser into a strict forward pass — out of scope for this phase.

### Phase 4.10: Reader-generic PTH inspection

**Goal:** Add `inspect_pth_from_reader<R: Read + Seek>` so any caller bringing a positional source can extract `PyTorch` `.pth` tensor metadata (names, dtypes, shapes, sizes) without materialising the tensor data files inside the ZIP archive. Unblocks `hf-fm` v0.11.3 — closing the remote-inspect matrix across all four tensor formats anamnesis supports.

**Approach:** Largest of the three Phase 4.8 / 4.9 / 4.10 lifts. PTH's metadata lives in `data.pkl` mid-archive; the existing pickle VM zero-copies `Cow::Borrowed` slices from `memmap2::Mmap`. The reader-based path: range-fetch the ZIP central directory, locate `data.pkl`'s entry, materialise its bytes (typically <100 KiB even on torchvision-class 300 MB models), then run the existing pickle interpreter on that owned buffer. The local-file `parse_pth(path)` zero-copy contract is preserved — the reader-based entry-point returns just metadata (`PthInspectInfo`), not the zero-copy `ParsedPth` (which requires the mmap to outlive the borrowed tensor data slices).

- [x] **`inspect_pth_from_reader<R: Read + Seek>` public function** (`src/parse/pth.rs`) — range-fetches the ZIP central directory via `zip::ZipArchive::new(reader)` (which already accepts any `R: Read + Seek`, same as Phase 4.7's NPZ path), locates `data.pkl` and the optional `byteorder` entry by walking the central directory once and stripping the archive prefix (so both `archive/data.pkl` and `{model_name}/data.pkl` are accepted), materialises `data.pkl`'s bytes (with a 100 MiB cap to defend against adversarial central directories), and runs the existing pickle interpreter on that owned `Vec<u8>`. Returns `PthInspectInfo` (metadata only — no tensor data). Re-exported from `parse/mod.rs` and the crate root, joining the existing reader-generic family (`parse_safetensors_header_from_reader`, `inspect_npz_from_reader`, `inspect_gguf_from_reader`).
- [x] **Pickle VM contract preserved** — the local-file (`parse_pth`) zero-copy contract (`Cow::Borrowed` slices into the mmap) is unchanged; `ParsedPth::tensors()` and the existing `.pth` → `.safetensors` round-trip continue to work identically. Two shared private helpers — `interpret_pickle_to_meta(&[u8]) -> Vec<TensorMeta>` and `build_pth_inspect_info(&[TensorMeta], bool) -> PthInspectInfo` — are now used by both entry points so the pickle interpreter's security allowlist (`is_allowed_global`) and the inspect-summary field arithmetic are guaranteed identical across the path-based and reader-generic paths. The 9 existing cross-validation tests in `tests/cross_validation_pth.rs` continue to pass byte-for-byte against the `PyTorch`-generated reference on the 3 AlgZoo fixtures.
- [x] **In-memory cursor coverage + range-pattern docs** (`src/parse/pth.rs`, `tests/cross_validation_pth.rs`) — 8 in-module unit tests on synthetic `.pth` archives covering substrate-equivalence (`inspect_from_reader_matches_path_empty_dict`), the optional `byteorder` entry (`inspect_from_reader_honours_byteorder_entry`), older-style prefixes (`inspect_from_reader_accepts_older_prefix`), and every documented rejection branch (legacy pre-1.6 pickle, wrong magic, too-small file, missing `data.pkl`, oversized `byteorder`). Plus the integration test `substrate_equivalence_algzoo_fixtures` in `tests/cross_validation_pth.rs` which asserts field-for-field equivalence of `PthInspectInfo` across the three substrates `parse_pth(path).inspect()`, `inspect_pth_from_reader(File::open(path)?)`, and `inspect_pth_from_reader(Cursor::new(fs::read(path)?))` on every AlgZoo fixture. Full rustdoc on `inspect_pth_from_reader` covers the `# Range-read access pattern` (EOCD scan + central directory read + one bulk read of `data.pkl` + optional one bulk read of `byteorder`, ~<100 KiB total even on a 300 MB torchvision `.pth`), `# Why metadata-only (no parse_pth_from_reader)`, `# Performance` (no internal `BufReader` — the I/O pattern is bulk-oriented through `zip`, unlike `GGUF`'s many small `read_exact` calls), `# Errors`, `# Source context`, and `# Memory` sections, mirroring the Phase 4.7 / 4.8 / 4.9 conventions. — **PUSH + tag `v0.4.6`**

**Deliverable:** `anamnesis` v0.4.6 — reader-generic `.pth` inspection. Unblocks `hf-fm` v0.11.3, closing the remote-inspect matrix (`safetensors` / `NPZ` / `GGUF` / `PTH` all remotely inspectable through the same `HttpRangeReader` substrate). — **PUSH + tag `v0.4.6`**

**New dependencies:** None. Reuses the existing `pth` feature gate, `zip` v2, and `memmap2`. The reader-based path goes through `zip::ZipArchive::new(reader)` (already accepts any `R: Read + Seek`).

**Why metadata-only (no `parse_pth_from_reader`):** the local-file `parse_pth(path)` returns a `ParsedPth` with `Cow::Borrowed` zero-copy slices into the mmap. A reader-based equivalent that preserved that contract would need the reader to outlive every borrowed slice — workable for some `Read + Seek` substrates but awkward for HTTP-range adapters where each tensor read is a fresh fetch. Constraining the reader-based entry-point to **inspect-only** (returns owned `PthInspectInfo`) sidesteps the borrowing complexity for the v0.11 use case (browsing tensor metadata before downloading), while leaving room for a future `parse_pth_from_reader` if a streaming-data use case develops.

**Explicitly out of scope (across Phases 4.8 / 4.9 / 4.10):**

- **HTTP transport in anamnesis** — same as Phase 4.7. anamnesis stays HTTP-free; the network layer lives in `hf-fm`'s `HttpRangeReader` adapter (or any other downstream consumer's equivalent).
- **Reader-generic data-fetching variants** (`parse_pth_from_reader`, `parse_gguf_from_reader` returning full data) — only metadata-only inspect paths are in scope for this matrix-completion arc. Reader-generic full-data paths are natural follow-ups if concrete downstream needs arise (the current need is exclusively inspection).
- **Reader-generic remember/dequant** — full dequantisation requires touching every byte of every quantised tensor; the structural advantage of reader-based access (only fetch what you touch) collapses. Out of scope unless a streaming-dequant story develops in parallel ([Phase 10: Streaming Output](#phase-10-streaming-output) territory).

### Phase 5: Quantization (Lethe)

**Goal:** The opposite direction — take full-precision weights and quantize them. Built on parse (read the source) + lethe (compress). With Phase 4 complete, this enables **cross-format conversion** via the dequantize-then-requantize path (e.g., GPTQ safetensors → BF16 → GGUF Q4_K_M). No Rust tool can do this today.

**Strategy:** Phase 5 ships a deliberately narrow first cut and **claims its own minor version (`v0.5.0`)** because Lethe is the architectural inverse of Anamnesis (Phases 1–4.5) and deserves a minor-version namespace of its own — even when the initial coverage is one quant family rather than the full encode-side matrix. The minimum viable end-to-end pipeline ships **BnB encode** as step 1 (this Phase), then proceeds through Phase 6 (Format Conversion Matrix), Phase 6.5 (Benchmarking), and Phase 8 (Python Bindings) to validate the complete `parse → remember → forget → convert → bind` chain on a single quant family. Once the architecture is proven end-to-end, the remaining encode kernel families (FP8, GGUF legacy block, GGUF K-quants, etc.) land in **Phase 8.5+** as a focused encode-completion milestone.

**Sequencing — three sub-steps, one minor version (`v0.5.0`):**

- [x] **Step 1a — `BnB` encode (`NF4` + `FP4` + `INT8`, plain) + round-trip harness** (`src/lethe/bnb.rs` + `src/lethe/round_trip.rs`, shipped commit `a5c452d`) — three encode kernels mirroring the Phase 2 BnB decode kernels: `encode_bnb4` (codebook-supplied, drives both `NF4` and `FP4`) uses 16-entry codebook lookup with nearest-codebook-entry search (linear scan, exact-bit-match priority for the `+0`/`-0` disambiguation); `encode_bnb_int8` is per-row absmax-derived scale + `round(x / scale)` with `[-128, 127]` clamp. `pub const NF4_CODEBOOK` and `pub const FP4_CODEBOOK` exposed as drop-in `quant_map` substitutes for callers without a reference file. Plus the convenience `encode_bnb4_compute_absmax` / `encode_bnb_int8_compute_scb` entry points for Phase-6's "quantize from BF16 source" path. The round-trip harness (`assert_bnb4_decode_encode_round_trip`, `assert_bnb_int8_decode_encode_round_trip`) asserts `encode(decode(q, scale, codebook)) == q` across the entire valid index range — the codebook itself is the oracle, no external Python reference needed. Cross-validation against PyTorch `bitsandbytes` on the existing 4 Llama-arch BnB fixtures: re-encode the decoded BF16 and assert byte equality with the original `weight_data`. **Result: byte-exact round-trip on every Llama fixture (NF4, FP4, INT8 — including FP4 thanks to the sign-of-zero preservation discovery; see below).**

- [x] **Step 1b — Cross-architecture plain-FP4 fixture (Qwen3)** (shipped commit `24cba42`) — downloaded `ema1234/qwen_mcqa_bnb_fp4` via `hf-fm`, extended `generate_bnb.py` with a Qwen3 entry, added `cross_validate_encode_qwen3_mcqa_fp4` to `cross_validation_bnb_encode.rs`. Result: byte-exact round-trip on Qwen3 (0 / 2048 byte diffs), confirming the sign-of-zero preservation rule generalises beyond a single org's quantization pipeline. PyTorch quantize-timing sidecars wired in for every fixture.

- [x] **Step 1c — `encode_bnb4_double_quant` + cross-architecture DQ NF4 fixtures (Qwen2.5 + Phi-3.5)** — implemented the fourth encode kernel: a `recover_double_quant_absmax` helper mirrors the decode-side nested-absmax recovery (`nested_quant_map[absmax_byte] * nested_absmax`), then delegates to the existing `encode_bnb4_core` with the recovered `f32` absmax. Validated first against the existing `medmekk/Llama-3.2-1B-Instruct-bnb-nf4-double-quant` fixture (byte-exact: 0 / 2048 diffs), then against two new cross-architecture fixtures: `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` and `unsloth/Phi-3.5-mini-instruct-bnb-4bit` (both confirmed double-quant via `hf-fm inspect` *before* download — saved ~3.8 GiB of speculative bytes). Cross-validation result: **byte-exact round-trip on all three DQ fixtures across three architecture families (Llama, Qwen2.5, Phi-3.5)**. — **commit** — **PUSH + tag `v0.5.0`**.

**Boundary-pushing finding (sign-of-zero preservation, surfaced in Step 1a):** The on-disk `bitsandbytes` Python `FP4` `quant_map` stores `+0.0` at *both* index 0 *and* index 8 — collapsing the `±0` pair. This makes the naive `decode → encode` round-trip mathematically impossible *under the existing decode contract* (our decode was required to bit-exactly match `bitsandbytes`' Python decode, which is itself lossy on the sign of zero). Rather than accept decode-equivalence as the operative contract for `FP4`, Step 1a introduces a narrow, principled tweak in [`dequantize_bnb4_to_bf16`](src/remember/bnb.rs): when a looked-up codebook entry is exactly `+0.0` AND the nibble has its high bit set (`nibble & 0x8 != 0`), the emitted `BF16` is `-0.0` instead of `+0.0`. This recovers the sign information `bitsandbytes`' Python decode discards, so `encode_bnb4` can recover the original nibble byte-exactly. The divergence from `bitsandbytes`' Python is arithmetically invisible (`+0` and `-0` are IEEE 754 equivalent), affects `0.2 %` of `FP4` elements, and is a no-op for `NF4` and every codebook whose upper-half indices hold non-zero entries. The existing `cross_validation_bnb.rs` `compare_bf16` helper now treats `±0` as equivalent so the decode test stays green. Step 1b's Qwen3 fixture is the cross-architecture validation that the rule generalises.

**Ecosystem finding (surfaced during Step 1b candidate hunt, motivates Step 1c):** Cross-architecture BnB-4bit candidate selection via `hf-fm search` + `hf-fm inspect` (HTTP-range header fetches, no download) revealed that **every** non-Llama BnB-NF4 candidate inspected uses double-quant: `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`, `unsloth/Phi-3.5-mini-instruct-bnb-4bit`, `Blackwood416/Qwen3-0.6B-BNB-NF4`, `medmekk/Qwen2.5-Coder-0.5B-Instruct-bnb-4bit-nf4` — all expose `nested_absmax` / `nested_quant_map` companion tensors. This is not coincidence: bitsandbytes' default 4-bit-NF4 setting IS double-quant (33 % memory saving over plain NF4), so virtually all non-Llama `bnb-4bit` uploads in the wild are DQ. **Plain (non-DQ) NF4 is effectively a Llama-fixture-only phenomenon in the current ecosystem.** Consequence: `encode_bnb4_double_quant` is not a polish item — it's the difference between "anamnesis can encode toy fixtures" and "anamnesis can encode real-world BnB models". Promoted from a deferred follow-up to a required Step 1c gate on `v0.5.0`.

**Deliverable:** `anamnesis` v0.5.0 — **Lethe lands with full BnB encode coverage.** Phase 5 ships `BnB` encode (`NF4` / `FP4` / `INT8`, plain + double-quant) + the round-trip validation harness that every subsequent encode kernel will reuse + the sign-of-zero preservation tweak in the decode path + cross-architecture fixtures (Llama / Qwen3 / Qwen2.5 / Phi-3.5) proving the rules generalise beyond a single org's quantization pipeline. Lethe gets its own minor version even though the initial coverage is one quant family — the architectural commitment (`src/lethe/`, the round-trip oracle, the encode-side public API surface, the encode side proven against the full ecosystem) is what `v0.5.0` represents. The remaining encode kernel families (FP8, GGUF legacy block, GGUF K-quants, IQ4_NL/XS, MXFP4, TQ) move to **Phase 8.5: Lethe Encode Completion**, landing after the full chain has been validated through Python bindings in Phase 8. — **PUSH + tag `v0.5.0`**

### Phase 6: Format Conversion Matrix

**Goal:** Wire the conversion pipeline — `parse → remember → forget → write` end-to-end via a single CLI primitive. With Phase 5 complete (BnB encode), v0.6.0 ships every decode-side conversion (any input format → safetensors BF16) plus the BnB encode path (BF16-safetensors → BnB safetensors; full input coverage for the `bnb-nf4` target lands in [Phase 6.14](#phase-614-convert-matrix-completion-bf16-hub)); the remaining encode-side rows of the matrix (GGUF / FP8 / IQ / TQ / MXFP4) light up at v0.8.5 once Phase 8.5 lands the missing encode kernels, accessible through the same `convert()` API and the same `amn convert` subcommand.

**Key conversions unlocked (cumulative across Phase 6 and Phase 8.5):**

| From | To | Use case | Available |
|------|----|----------|-----------|
| AWQ safetensors | safetensors BF16 | Remove quantization for fine-tuning | v0.6.0 |
| GGUF | safetensors BF16 | Load llama.cpp models in candle/burn | v0.6.0 |
| NPZ | safetensors | Migrate JAX weights to HuggingFace ecosystem | v0.6.0 |
| PyTorch .pth | safetensors | Migrate legacy PyTorch weights | v0.3.1 (shipped) |
| safetensors BF16 | safetensors BnB-NF4 | Compact BnB-quantized model from BF16 source | v0.6.0 (Phase 5 forget) |
| GPTQ safetensors | GGUF Q4_K_M | Deploy HuggingFace models in llama.cpp/Ollama | **v0.8.5** (Phase 8.5) |
| safetensors BF16 | GGUF Q4_K_M | Quantize for local inference | **v0.8.5** (Phase 8.5) |
| safetensors BF16 | GGUF IQ4_XS | Compact "small but accurate" GGUF for local inference | **v0.8.5** (Phase 8.5) |

- [x] GGUF output writer (header + tensor info + F32 / BF16 passthrough emit) — full quantized-block emit (K-quant / IQ / TQ / MXFP4) unlocks once Phase 8.5 encoders land and plug into the same writer scaffold — **commit `6768ee0`**
- [x] `amn convert` CLI subcommand — `amn convert model.gguf --to safetensors -o model.safetensors` (and `--to bnb-nf4` from v0.6.0); `--to gguf-q4km` and other quantized targets light up at v0.8.5 via the same dispatch — **commit `f5cdee2`**
- [x] Cross-format round-trip validation — 13 byte-exact integration tests in `tests/cross_validation_convert.rs` covering every v0.6.0-available format pair, both directions where reversible (NPZ→ST, PTH→ST, ST-BF16↔GGUF byte-exact loop, BnB-NF4 byte-exact vs Python `bitsandbytes` fixture, BnB-NF4 idempotency, multi-hop NPZ→ST→GGUF, mixed-dtype, multi-dim 1-D/3-D/4-D, non-default alignment, empty-GGUF). Plus a size-matched `t14_perf_vs_python_size_matched` (`#[ignore]`d) that reports rust µs against six checked-in Python sidecars (numpy / gguf-py / bitsandbytes / torch.load + safetensors.torch, plus PyTorch-CPU equivalents for the two non-PyTorch paths) at the same 4096×4096 shape — commits `eb030a9` + `2897344` + `d00435b` + `895e4bc`.

**Deliverable:** `anamnesis` v0.6.0 — the convert primitive plus every decode-side conversion (any input → safetensors BF16) and the BnB encode path (BF16 safetensors → BnB-NF4 safetensors; full input coverage for the `bnb-nf4` target lands in [Phase 6.14](#phase-614-convert-matrix-completion-bf16-hub)). No Rust or Python tool offers this convert primitive today. The remaining encode-side rows complete in Phase 8.5. — **PUSH + tag `v0.6.0`**

### Phase 6.5: Benchmarking & Performance Validation

**Goal:** Establish reproducible performance baselines before the Python bindings expose anamnesis to a much larger audience. Benchmark every dequantization kernel (throughput), validate memory efficiency claims (peak heap), and cross-validate against the dominant real-world GGUF distribution channel (Ollama) — not just bartowski/TheBloke quantisations. All benchmarking and validation infrastructure is dev-only — zero impact on the published crate.

**Approach:** Use [criterion](https://github.com/bheisler/criterion.rs) for runtime throughput benchmarks (statistical rigor, regression detection, baselines). Use [dhat-rs](https://github.com/nnethercote/dhat-rs) for peak-heap assertions in integration tests. Both are `[dev-dependencies]` only — bench code in `benches/`, memory tests in `tests/`. Ollama-pulled GGUF blobs become shared real-world fixtures consumed by both the criterion benches (one extra row alongside the synthetic 4096×11008 fixtures) and a new `tests/cross_validation_ollama.rs` cross-validation suite — same fixture serves double duty.

**Real-world cross-validation (`tests/`) — Ollama track (begin here):** The dequant correctness claim has been validated against `gguf-py` reference on bartowski/TheBloke fixtures; extending the validation to a real Ollama-distributed blob proves it on the dominant local-LLM distribution channel. Ollama stays a test-time external tool (invoked via `Command::new` / pre-cached blobs); anamnesis itself takes on no Go dependency.

- [x] **Fixture target: `llama3.2:1b` (Q8_0, 1.23 GiB on disk).** Selected after probing the local Ollama 0.24.0 cache for the smallest available model: Ollama defaults to Q8_0 for the 1B size tier, so the first Ollama cross-validation hits the Q8_0 kernel (anamnesis already validates Q8_0 against bartowski's SmolLM2 — this becomes "same kernel, second real-world distribution channel"). Slice 65,536 elements from `blk.0.attn_q.weight` (shape `[2048, 2048]`, Q8_0, structurally stable across Llama-arch releases): 2,048 Q8_0 blocks × 34 bytes = 68 KiB raw + 128 KiB BF16 reference, total ~200 KiB committed — same shape as the existing `tests/fixtures/gguf_reference/smollm2_q8_0.bin` slice fixtures, well under the 10 MiB published-tarball cap. A `generate_ollama_fixture.py` refresh script (alongside the slice) mirrors the pattern of `tests/fixtures/convert_reference/generate_convert_timings.py`; running it on a different Ollama install or after `ollama pull` regenerates both the raw slice and the gguf-py reference dequant output. Larger K-quant Ollama fixtures (`Q4_K_M`) deferred as a polish item — adding one is a `ollama pull llama3.2:1b-instruct-q4_K_M` + script re-run, no test-side changes — **commit `899e601`**
- [x] `cross_validation_ollama.rs` — cross-validate dequant byte-exact against the committed gguf-py reference on the Ollama-pulled slice, mirroring `cross_validation_gguf.rs`'s shape. Validates that anamnesis correctly consumes real-world Ollama distribution channels, not just bartowski/TheBloke quantisations. **Result: 0 ULP mismatches on the 65,536-element Q8_0 slice from `llama3.2:1b`** — **commit `6a13bde`**
- [x] `resolve_ollama_model(name)` helper behind a new `ollama` feature flag — reads `~/.ollama/models/manifests/registry.ollama.ai/library/<name>/<tag>` JSON, follows the `application/vnd.ollama.image.model` layer's `digest` to `~/.ollama/models/blobs/sha256-<hash>`, returns the `PathBuf`. Wire into `detect_format` so `amn inspect ollama:llama3.2:1b` works without manual blob-hash lookup. Pure path resolution, no network, no Go interop. End-to-end CLI smoke verified: `amn inspect ollama:llama3.2:1b` returns the parsed GGUF inspect info. **No third-party dependency added** — pure stdlib + `serde_json` (already a runtime dep) — **commit `e671dc1`**

**Runtime benchmarks (`benches/`):**

- [x] Dequantization throughput — 7 synthetic-fixture bench groups in `benches/dequant.rs` (FP8 per-tensor + fine-grained, GPTQ INT4 g128, AWQ INT4 g128, BnB NF4 b64, BnB INT8, GGUF Q4_K), all on a transformer-layer-sized 4096×11008 fixture, reported as Gelem/s. Quick-sanity range on the dev machine: **657 Melem/s → 2.01 Gelem/s** — **commit `3c216fa`**
- [x] Dequantization throughput on the Ollama fixture — bench group `dequant_gguf_q8_0_ollama` in `benches/dequant.rs` runs on the **same** 65,536-element Q8_0 slice the [`cross_validation_ollama`](tests/cross_validation_ollama.rs) suite validates byte-exactly against the `gguf-py` reference. Throughput number paired with a correctness guarantee on real Ollama distribution data: **3.92 Gelem/s** on the dev machine — **commit `3c216fa`**
- [x] Parsing throughput — `benches/parsing.rs` with five bench groups: an `fs::read` baseline plus header-only parses for safetensors, NPZ, PTH (AlgZoo fixture), GGUF. Baseline + each parser report `Throughput::Bytes(fixture_size)` so the README can frame each parser as a multiplier over raw I/O. Dev-machine sanity: `fs::read` 4.30 GiB/s, `parse_safetensors_header` 193 µs, `inspect_npz` 1.56 ms, `inspect_pth` 167 µs, `inspect_gguf` 98 µs — **commit `a163327`**

**Peak-memory validation (`tests/`):**

- [x] Peak-heap assertions for GPTQ/AWQ dequantization — `dhat-rs` instrumented tests at [tests/peak_heap_gptq.rs](tests/peak_heap_gptq.rs) and [tests/peak_heap_awq.rs](tests/peak_heap_awq.rs). Two `#[ignore]`d assertions per file (1M-element + 45M-element fixtures) that compare the dhat-observed `max_bytes` against the decomposed ceiling `output_size + K × out_features × 4` with K=5 slack. Result: **observed scratch matches the documented `3 × out_features × 4` claim to the byte at both scales**, on commits `6d53a77` (GPTQ) and `9d24eb9` (AWQ)
- [x] Peak-heap assertions for BnB double-quant — `dhat-rs` instrumented test at [tests/peak_heap_bnb_dq.rs](tests/peak_heap_bnb_dq.rs). Uses a tighter noise-tolerance assertion (4 KiB above the documented `num_blocks × 4 + block_size × 4` scratch) rather than a ratio multiplier, so a single accidental `Vec<u8>[num_blocks × 4]` intermediate would trip immediately. Result: **zero excess observed** beyond the documented scratch at both 1M and 45M element scales, on commit `5190a5d`

**New dev-dependencies:** `criterion` (runtime), `dhat` (peak heap). Not compiled into the published crate. `ollama` feature flag (for the path-resolution helper) is library-side and adds no third-party dependency — pure stdlib + `serde_json` (already a runtime dep).

**Out of scope (deferred or never):**

- **Architecture-aware GGUF metadata *auto-generation* — making `amn convert --to gguf` emit an inference-loadable model by itself.** Synthesising the Llama-architecture KV metadata (`llama.context_length`, `llama.embedding_length`, the 32K-string `tokenizer.ggml.tokens` array, …) cannot be derived from the tensors; it is a model-packaging layer, not a tensor-format-conversion layer, and belongs in a downstream crate (e.g. `hf-fetch-model`, which already reads `config.json`), not anamnesis. *(The format-level half — a caller-supplied GGUF metadata **pass-through**, where the caller provides the KV and anamnesis writes it verbatim — IS in scope, in [Phase 6.14](#phase-614-convert-matrix-completion-bf16-hub).)*
- **Ollama as a perf comparison column in the README.** `ollama create` is the full conversion pipeline (Go converter + llama.cpp quantize); it does not expose a "just the convert math" timer. Any timing comparison would mostly measure orchestration overhead, not the work anamnesis does. The cross-validation suite proves correctness; the synthetic-fixture criterion benches plus the Ollama-fixture criterion bench prove throughput.

**Deliverable:** Baselines recorded, CI can detect regressions, performance claims in README are backed by reproducible numbers, dequant correctness validated against a real Ollama-distributed model. No version bump — this is infrastructure, not a user-facing release.

### Phase 6.6: Security Hardening — Unguarded Allocations

**Goal:** Close the two unguarded-allocation findings surfaced by auditing anamnesis's parsers against the [`candle #3533`](https://github.com/huggingface/candle/issues/3533) DoS pattern. Patch-level release: user-facing behaviour is unchanged for legitimate files; malicious or malformed inputs fail fast with a clear error rather than driving multi-GiB allocations. No new public API, no breaking changes.

**Origin — `candle #3533` and the audit it triggered:** [`candle #3533`](https://github.com/huggingface/candle/issues/3533) (filed 2026-05-14) disclosed an unguarded-allocation DoS pattern in candle's GGUF parser: a length / count / dimension field is read from a binary file header as `u32` or `u64`, then used directly as the size argument of `vec![T; n]`, `Vec::with_capacity(n)`, or `for _ in 0..n` with no upper-bound check. A 37-byte malicious GGUF declaring `n_dimensions = 2^32 - 1` drives the parser into ~32 GiB immediate allocation. Same bug class as [CVE-2025-66960](https://nvd.nist.gov/vuln/detail/CVE-2025-66960) (ollama `fs/ggml/gguf.go`, fixed) — CWE-770 (Allocation of Resources Without Limits) + CWE-1284 (Improper Validation of Specified Quantity) + CWE-400 (Uncontrolled Resource Consumption). The candle issue notes that the sibling `safetensors` crate caps with `MAX_HEADER_SIZE` — the upstream pattern anamnesis already mirrors on its own safetensors path.

A hf-fm-side audit (2026-05-19) cross-checked all four anamnesis parsers against the candle #3533 sites:

- **GGUF** ([src/parse/gguf.rs](src/parse/gguf.rs)) — **fully capped.** All five candle sites have explicit gates (`MAX_STRING_LEN = 16 MiB`, `MAX_ARRAY_LEN = 16 M`, `MAX_TENSOR_COUNT = 1 M`, `MAX_KV_COUNT = 1 M`, `MAX_TENSOR_DIMS = 8`) plus `PREALLOC_SOFT_CAP = 256` defeating the "declared 1 M, pre-allocated immediately" `with_capacity` sub-pattern. No change required.
- **Safetensors** ([src/parse/safetensors.rs](src/parse/safetensors.rs)) — **fully capped.** Reader-path 100 MiB header cap at [src/parse/safetensors.rs:1068-1077](src/parse/safetensors.rs#L1068-L1077); slice-path delegates to the upstream `safetensors` crate's own `MAX_HEADER_SIZE`. No change required.
- **NPZ** ([src/parse/npz.rs](src/parse/npz.rs)) — **one unguarded site** (NPY `header_len`, finding A below).
- **PTH** ([src/parse/pth.rs](src/parse/pth.rs)) — **one mmap-path inconsistency** (`MAX_PKL_SIZE` applied in reader path only, finding B below).

**Sequencing — two findings, one patch version (`v0.6.1`):**

- [x] **Step 1 — Finding B (PTH mmap path):** apply the existing `MAX_PKL_SIZE = 100 MiB` constant (defined at [src/parse/pth.rs:40](src/parse/pth.rs#L40)) in `parse_pth` before slicing the mmap. Currently only the reader-based `inspect_pth_from_reader` path consults this cap; the mmap path slices `data.pkl` from the ZIP central directory bounded only by file size. On a 10 GiB ZIP whose `data.pkl` entry claims 10 GiB, the pickle VM would process it. Shipped as a shared `enforce_pkl_size_cap` helper called from both entry points (so the bound is identical by construction), plus a `checked_add` on the mmap slice end. — **commit `714af0d`**

- [x] **Step 2 — Finding A (NPZ `header_len`):** introduce `const NPY_MAX_HEADER_BYTES: usize = 1 << 20;` (1 MiB) and reject `header_len > NPY_MAX_HEADER_BYTES` before the `vec![0u8; header_len]` in `parse_npy_header`. Closes the NPY-v2/v3 4 GiB declared-header window: `header_len` is decoded as `u16` (v1, 64 KiB max — already safe by datatype) or `u32` (v2/v3, can reach 4 GiB). Real NPY headers are <1 KiB; 1 MiB is generous enough for any plausible legitimate file. The single site covers every NPZ path (NPZ extraction is always reader-based). — **commit `4d6a005`**

- [x] **Step 3 (defence-in-depth) — NPZ shape-product cap:** the existing `checked_mul` at [src/parse/npz.rs](src/parse/npz.rs) prevents the `usize` overflow case (catches `shape = (usize::MAX, 1)` correctly), but rejection only happens at the arithmetic-overflow boundary. Added `const NPZ_MAX_ARRAY_BYTES: u64 = 1 << 33;` (8 GiB, matching real tensor sizes on consumer GPUs; `u64` so the literal compiles on 32-bit targets) and an explicit reject before the `vec!` in `read_array_data`, making rejection deterministic well below overflow. Same shape as candle #3533's recommended `GGUF_MAX_ARRAY_ELEMENTS`. Defence in depth, not a fix for a reachable bug. — **commit `7ceb7ce`**

- [x] **Step 4 (defence-in-depth) — Pickle 4-byte-length per-allocation cap:** the 4-byte-length pickle opcodes (`BINUNICODE`, `BINSTRING`, `BINBYTES`) each clone an owned `String`/`Vec<u8>` of the declared length from the `pkl_data` slice. Step 1 closes the gross case (multi-GiB stream), but a single ~99 MiB payload inside an otherwise-legitimate 100 MiB pickle would still allocate in one shot. Added `const MAX_PICKLE_PAYLOAD: usize = 64 * 1024 * 1024;` (64 MiB — far above any realistic `state_dict` key or storage-class name) and an `enforce_pickle_payload_cap` guard on all three opcodes, in the shared `interpret_pickle_to_meta` path so it protects **both** the mmap and reader entry points (not just mmap). — **commit `d7d5f11`**

- [x] **Step 5 — Regression tests:** for each fix above, a test constructs a minimal malicious fixture and asserts the parser returns `Err` rather than panicking or OOM-ing, mirroring candle #3533's "tiny PoC → expect `Err`" pattern. Landed as in-module `#[cfg(test)]` tests (rather than `tests/parse_dos_*.rs`) because the guards live in private functions and `zip` is an optional runtime dependency unavailable to integration-test crates — the in-module tests build fixtures in-process via the existing `zip` dev usage and exercise the public reader/mmap paths directly: NPY `header_len = u32::MAX` (+ boundary), oversized declared shape, oversized `BINBYTES`/`BINUNICODE` end-to-end through `parse_pth` / `inspect_pth_from_reader`, an `enforce_pkl_size_cap` boundary test, and an `#[ignore]`d >100 MiB `data.pkl` mmap PoC. No checked-in binaries, no Python sidecar. — **commit `9975964`**

**No new runtime dependencies.** Three new module-level constants (`NPY_MAX_HEADER_BYTES`, `NPZ_MAX_ARRAY_BYTES`, `MAX_PICKLE_PAYLOAD`) plus two private guard helpers (`enforce_pkl_size_cap`, `enforce_pickle_payload_cap`); zero new types or public API. The `MAX_PKL_SIZE` constant already existed; Step 1 just applies it in an additional code path via the shared helper.

**Out of scope (deferred or never):**

- **CVE assignment.** anamnesis hasn't shipped a publicly-known exploitable issue under its own name; the candle #3533 disclosure is upstream. Internal hardening before public Python exposure ([Phase 8's](#phase-8-python-bindings-pyo3) `pip install anamnesis-quant`) is the right framing — there's no CVE to assign because there's no known in-the-wild attack. If a downstream consumer reports active exploitation against a pre-v0.6.1 deployment, revisit.
- **Audit boundary at third-party crates.** `safetensors 0.4`, `zip 2.4` (`default-features = false`, `features = ["deflate"]`), and `serde_json 1` are the runtime parsing dependencies. ZIP-format safety remains the `zip` crate's responsibility; anamnesis pre-validates `data_start + data_len ≤ raw.len()` before indexing into a `zip`-exposed entry, which is the right defensive shape downstream of a trusted crate. JSON-header safety remains `serde_json`'s responsibility; the upstream 100 MiB cap bounds nesting / array depth implicitly. Re-auditing these crates' internals is out of scope for v0.6.1.
- **General `cargo fuzz` harness.** A fuzz campaign over each parser would catch more bug classes than the targeted regression tests in Step 5, but is a larger investment and belongs in a dedicated phase, not v0.6.1. Earmark for a future Phase 6.7 if downstream demand surfaces.

**Deliverable:** `anamnesis` v0.6.1 — patch-level security hardening triggered by the candle #3533 audit. Two unguarded-allocation findings closed (Steps 1–2), two defence-in-depth caps optionally added (Steps 3–4), regression tests pinning each fix (Step 5). No user-facing behaviour change for legitimate files; no API breakage. — **PUSH + tag `v0.6.1`**

### Phase 6.7: Security Audit Hardening + Fuzzing

**Goal:** Before exposing anamnesis to the Python ecosystem in [Phase 8](#phase-8-python-bindings-pyo3) — which multiplies the audience ~100× and adds an FFI trust boundary — run a full security audit of every parser and transform layer, close what it surfaces, and stand up a `cargo fuzz` harness for ongoing coverage. Patch-level release (`v0.6.2`): no new public API, no behaviour change for legitimate files.

**Origin — `candle #3556` and the pre-Phase-7 audit:** Re-reading the fix PR for [`candle #3533`](https://github.com/huggingface/candle/issues/3533), [`PR #3556`](https://github.com/huggingface/candle/pull/3556), showed its substantive addition beyond constant caps is a **remaining-bytes check** — capture the stream length once, reject any declared length exceeding the bytes physically left. anamnesis's `GGUF` reader already had this (`read_into` threads `file_len`); the audit asked where the *rest* of the codebase stands against the same bug class (CWE-770 / CWE-1284 / CWE-400) ahead of `pip install anamnesis-quant`.

**Audit method (recorded because it shaped the result):** three parallel read-only agents for breadth, then **solo verification of every claim against the source**. The agents were a useful candidate generator but unreliable as arbiters — two of three "HIGH" findings were false positives that collapsed when the cited lines were read (`remember/bnb.rs` guards `block_size == 0` and `nested_block_size == 0`; `remember/fp8.rs` bounds its edge block via `.get_mut(...).ok_or_else`). The `remember/gguf.rs` coverage gap the agents left (only spot-checked) was closed by a solo read: that file is clean — its `validate_dequant_input` gate cross-checks `data.len() == n_blocks × type_size` (the very pattern PR #3556 champions) and all seven `IQ`-grid indices are bit-mask-bounded to their exact grid lengths (256 / 512 / 1024 / 2048). **Net: no high-severity / memory-unsafety bug; three verified low-to-medium findings, all hardening/consistency.**

**Sequencing — three fixes + harness, one patch version (`v0.6.2`):**

- [x] **Step 1 — Finding A (NPZ array bytes vs ZIP entry size):** `read_array_data` now takes the ZIP entry's declared uncompressed `size()` and rejects a shape-derived `data_bytes` exceeding it **before** `vec![0u8; data_bytes]`. Previously the only bound was the 8 GiB `NPZ_MAX_ARRAY_BYTES` cap, so a tiny entry declaring an enormous shape — or a `DEFLATE` entry whose declared shape would balloon the allocation — could drive a multi-GiB transient alloc / decompression before `read_exact` failed. This adopts the `data.len() == expected` cross-check the `GGUF` dequant path already performs. `PTH` is immune on the mmap path (the `build_entry_index` `Stored`-only filter) and bounded to 100 MiB on the reader path (`enforce_pkl_size_cap` before `read_to_end`). — **commit `798450a`**
- [x] **Step 2 — Finding B (GGUF `read_bytes` ordering):** factor the remaining-bytes check out of `read_into` into `ensure_remaining(n)` and call it at the top of `read_bytes`, before `vec![0u8; n]`. A tiny file declaring a string up to the type cap (`MAX_STRING_LEN` = 16 MiB) no longer allocates before the EOF check — the candle #3556 ordering. — **commit `c562027`**
- [x] **Step 3 — Finding C (unchecked `shape.iter().product()`):** added a shared `checked_num_elements(shape) -> Option<usize>` helper (`src/parse/utils.rs`, now always-compiled with `byteswap_inplace` kept `npz`/`pth`-gated) and routed the two production sites through it: `src/model.rs` `shape_to_rows_cols` (overflow → `Parse`) and `src/lethe/bnb_writer.rs` `is_eligible_for_nf4` (overflow → not eligible). Verified clippy-clean on no-features, `bnb`-only, and all-features. — **commit `5ea4c17`**
- [x] **Step 4 — CONVENTIONS invariant:** documented **"validate a declared size against the container's stated size"** under "When Parsing Untrusted Input" — a third defence distinct from constant caps and checked arithmetic, with `GGUF`'s `data.len() == n_blocks × type_size` / `ensure_remaining` and NPZ's `entry.size()` check as exemplars, plus the shared-helper rule. — **commit `c1016e4`**
- [x] **Step 5 — `cargo fuzz` harness:** a `fuzz/` cargo-fuzz workspace member (excluded from the published crate via `exclude = ["/fuzz"]`; nightly + libFuzzer, not in the stable CI matrix) with six targets: four reader/inspect (`fuzz_safetensors` / `fuzz_npz` / `fuzz_gguf` / `fuzz_pth` — headers + the pickle VM) plus two path/parse (`fuzz_npz_parse` / `fuzz_pth_parse` — the data-extraction paths, materialising the input to a temp file so `read_array_data` + the `entry.size()` guard and `parse_pth` tensor extraction are reached). libFuzzer doesn't build on Windows-MSVC, so it was **authored and verified under WSL2 Ubuntu** (nightly `rustc` + `cargo-fuzz` 0.13): all six compile; smoke campaigns ran ~20 s unseeded per reader target (~0.2–0.8 M runs) plus a 62 s seeded `fuzz_pth` run (213 k runs, cov 1412 / ft 5372, corpus 675, RSS steady ~489 MB) and 30 s seeded runs of the two path targets (102 k / 103 k runs) — **zero crashes** across all six. The split valve was not needed. A scheduled Linux fuzz CI job is a candidate follow-up. — **commits `b7499ea`, `5d0aca0`**
- [x] **Step 6 — Regression tests + docs:** in-module malicious-fixture tests — NPZ over-declared-shape-vs-`entry.size()` (landed with Step 1), `GGUF` oversize-string reject-before-alloc (declared 1 MiB < cap but > remaining bytes → `ensure_remaining` rejects pre-alloc), and `checked_num_elements` overflow (Step 3) — plus the `CHANGELOG` `### Security` entry and this section checked off. — **commit** — **PUSH + tag `v0.6.2`**

**Verified safe (no change required):** `remember/bnb.rs` divisor guards; `remember/fp8.rs` edge index; `remember/` output allocations (`checked_mul(2)`); the whole of `remember/gguf.rs` (validation gate + mask-bounded `IQ` grids); the `safetensors` slice/reader header caps from Phase 4.8 / 6.6.

**Out of scope (deferred or never):**

- **NPZ compression-ratio cap / lowering the 8 GiB budget.** The `entry.size()` cross-check (Step 1) is the precise fix; a ratio cap is extra defence-in-depth to revisit if a concrete need surfaces.
- **`type_size` single-source-of-truth in `remember/gguf.rs`.** The per-kernel hard-coded `type_size` duplicates `dtype.type_size()`; test-covered and not attacker-controllable, so informational only.
- **CLI `convert` file re-read inside the tensor loop.** A performance inefficiency, not a memory-safety issue.

**Deliverable:** `anamnesis` v0.6.2 — pre-Phase-8 security-audit hardening. Three audit findings closed (NPZ entry-size cross-check, `GGUF` reject-before-allocate, checked shape-product), the cross-check discipline codified in `CONVENTIONS.md`, and a `cargo fuzz` harness for ongoing coverage. No user-facing behaviour change for legitimate files; no API breakage. — **PUSH + tag `v0.6.2`**

### Phase 6.8: Untrusted-Input Resource Governance

**Goal:** Give callers a way to bound parser resource use to *their* environment, before [Phase 8](#phase-8-python-bindings-pyo3) multiplies the audience ~100× and makes "parse an untrusted, user-uploaded file" the normal operating mode. Phases 6.6–6.7 closed the *unbounded* DoS class; the fixed caps that remain are tuned for server / GPU hosts and still exceed what a memory-constrained edge device (a drone companion computer, an MCU-class board) or a per-worker slot in a multi-tenant model-serving / fine-tuning backend can absorb. This phase makes the limits *caller-configurable* and adds the two governance pieces a multi-tenant host needs — an aggregate budget and a decompression-ratio cap — plus documents the parse-first policy-gate pattern. Library-side and language-agnostic (it benefits every consumer, not only the Python bindings); ships as `v0.6.3` and lands **before** Phase 8 so the bindings expose an already-governed parser.

**Threat model — why fixed caps are not enough for these hosts:** the per-item caps (`NPZ_MAX_ARRAY_BYTES` 8 GiB, `MAX_PKL_SIZE` 100 MiB, `MAX_STRING_LEN` 16 MiB, the GGUF `MAX_*` family) are (a) **per-item, not aggregate** — a file declaring 50 000 tensors each just under a cap blows up in total while every individual check passes; (b) **fixed at server scale** — a 2 GB worker or edge board `OOM`s on a file that is well under the 8 GiB array cap; and (c) **silent on amplification** — the `entry.size()` cross-check (6.7) bounds a `DEFLATE` array to its *honestly declared* uncompressed size, but a few-KB compressed entry can honestly declare gigabytes. On a server an `OOM` kills one worker (DoS for co-tenants; cheap amplification → cloud-bill / outage); on an edge host it is a dead process (with `panic = "abort"`, any panic aborts instantly). Both want to *reject early with a clean `Err`* against a budget they choose.

**Sequencing — three governance pieces + a dependency-hygiene change + docs, one patch version (`v0.6.3`):**

- [x] **Step 1 — `ParseLimits` (caller-supplied budget):** a `ParseLimits` value (max single allocation, max *aggregate* declared bytes, max total tensor / array / KV count) threaded through every parser entry point and enforced fail-fast with `AnamnesisError::Parse` *before* allocation. The existing fixed caps become the permissive defaults (`ParseLimits::default()` == today's behaviour → no breaking change); callers tighten them to their environment (a drone sets MB-scale ceilings; an MLaaS worker sets per-slot-RAM ceilings). Subsumes the edge-deployment idea formerly in Future Directions — edge and MLaaS are the same feature at different numbers. — **commit**
- [x] **Step 2 — Aggregate accounting:** track a running total of declared bytes / counts across the whole file and reject when it crosses the `ParseLimits` aggregate budget, closing the many-small-items blow-up the per-item caps miss. — **commit**
- [x] **Step 3 — Decompression-ratio cap (`NPZ` / zip `DEFLATE`):** reject an entry whose uncompressed-to-compressed ratio exceeds a configurable bound, killing the cheap-amplification economics of a zip bomb. Promoted from the 6.7 "review-again" list — the multi-tenant track is the concrete need. Implemented through `zip`'s **public** API — no container rewrite: `ZipFile::size()` / `compressed_size()` give the declared ratio *before* allocation (the honest-but-huge bomb), checked in the `parse_npz` loop via the new `ParseLimits::max_decompression_ratio` axis. The `entry.take(cap)` read-bound the ROADMAP also listed proved **redundant for NPZ** — `read_array_data` already `read_exact`s exactly `data_bytes` (≤ `entry.size()`), so actual inflation is bounded by the existing read; the metadata ratio check is the operative defense. — **commit**
- [x] **Step 4 — Inflate-only `zip` (drop the unused DEFLATE compressor):** switch the `zip` dependency from the umbrella `deflate` feature to `["deflate-flate2", "flate2"]` + a direct `flate2 = { default-features = false, features = ["rust_backend"] }`, and add `dep:flate2` to the `npz`/`pth` features. This removes `zopfli` (+ `bumpalo`, `log`) — a DEFLATE *compressor* this read-only consumer never runs — from the tree while keeping `miniz_oxide` inflate. The `["flate2"]` zip feature is load-bearing: `deflate-flate2` enables zip's inflate *code* but not zip's optional `flate2` *dependency*; the implicit `flate2` feature flips the dep and the direct `rust_backend` dep supplies the backend via unification. Measured during planning: the three crates leave the `npz,pth` tree and a `numpy.savez_compressed` fixture still inflates bit-exactly. Pure dependency hygiene; `CHANGELOG` `Changed`. — **commit**
- [x] **Step 5 — Document the inspect-before-parse policy gate + tests:** the parse-first payoff — the bounded, header-only `inspect_*_from_reader` paths (already shipped) report total declared bytes / tensor count, so a host should `inspect` → check against policy → only then `parse`. Make this the documented, front-of-README pattern, ensure each inspect path surfaces the totals a gate needs, and add regression + `cargo fuzz` coverage for the `ParseLimits`, aggregate, and ratio paths. — **commit**
- [x] **Step 6 — `remember_to_bytes` (companion deliverable, *non-security* `Added`):** an in-memory twin of `ParsedModel::remember` — `ParsedModel::remember_to_bytes(target) -> Result<Vec<u8>>` returns the dequantised `BF16` safetensors as bytes instead of writing a file, so an embedder (e.g. candle-mi's quantized loader → `from_buffered_safetensors`) dequantises without a disk round-trip. Shares all dequant + companion-grouping with `remember` (factor the `views`-building into a shared helper: `remember` → `serialize_to_file`, `remember_to_bytes` → `serialize`). Completes the file/bytes pairing every other serializer already has (`npz_to_safetensors[_bytes]`, `pth_to_safetensors[_bytes]`, `write_bnb_nf4_safetensors[_bytes]`). Build it **first** in the phase so candle-mi isn't gated on the governance work; it rides in `v0.6.3` rather than a one-method release. Peak heap is the eager `O(2·n_params)` full model — the streaming-peak variants are [Phase 10](#phase-10-streaming-output). — **commit** — **PUSH + tag `v0.6.3`**

**Naming — the `remember_to_<destination>` family:** `remember` recovers precision and emits to a destination; each variant names the destination, so the set stays uniform and extensible. `remember_to_bytes` (this phase) and the streaming `remember_to_{writer,sink}` ([Phase 10](#phase-10-streaming-output)) are the *same operation at different peak-memory profiles*.

| Variant | Destination | Phase |
|---|---|---|
| `remember(path, target)` | file (safetensors) | shipped |
| `remember_to_bytes(target)` | eager in-memory `Vec<u8>` (safetensors) | **6.8** |
| `remember_to_writer(w: impl Write, target)` | streamed safetensors to any writer | [10](#phase-10-streaming-output) |
| `remember_to_sink(target, FnMut(&str, &[usize], &[u8]))` | per-tensor, no framing (embedder assembles) — the `RememberSink` | [10](#phase-10-streaming-output) |

`ParsedPth::to_safetensors_bytes` stays as-is — a different operation (lossless passthrough, not dequant), so a different verb is correct.

**Decision coupled to this phase — vendor the ZIP container? (evaluated → deferred).** anamnesis delegates ZIP-container parsing (`.npz`, `.pth`) to the `zip` crate. The two motivations for vendoring a minimal reader were **measured during 6.8 planning and both dissolved**:

1. *"`zip`'s `deflate` feature also pulls a DEFLATE compressor (`zopfli`) a read-only consumer never uses"* — true, but removed by a **feature change, not a rewrite**. `zopfli` arrives via the `deflate-zopfli` *sub-*feature; selecting `["deflate-flate2", "flate2"]` + a direct `flate2/rust_backend` drops `zopfli` (+ `bumpalo`, `log`) from the tree while keeping `miniz_oxide` inflate. This is now **Step 4 above** (measured: the three crates leave the `npz,pth` tree and a `numpy.savez_compressed` fixture still inflates bit-exactly).
2. *"6.8's ratio cap wants to live inside the decompress loop, which the `zip` API makes awkward"* — **false**. `ZipFile::size()` / `compressed_size()` expose the declared expansion ratio *before* allocation (rejecting the honest-but-huge bomb at the metadata gate), and `ZipFile: Read` lets `entry.take(cap).read_to_end()` bound the *actual* inflated bytes (rejecting the lying-header bomb) — both through the **public** API, proven against `zip 2.4.2`. Step 3's ratio cap therefore needs no vendoring.

With both triggers gone, what a vendored *reader* would still remove is only `zip`'s **non-codec** parsing (`indexmap`, `memchr`, `crc32fast`, `displaydoc`); the `unsafe`-heavy, *fuzzed* surface — `miniz_oxide` inflate — **stays regardless** (NPZ reads DEFLATE; `np.savez_compressed`; **never hand-roll the codec**). Owning the container is therefore **not a security win** on these grounds — a `cargo geiger` line-delta was not taken because the dependency tree already shows the codec is retained, and replacing a mature, fuzzed parser with hand-rolled code would *raise* risk. **Deferred to Future Directions**, gated on an actual `cargo geiger` measurement and, if ever pursued, scoped **PTH-first** (STORED-only — `build_entry_index` already skips non-`Stored` — so **zero codec**, the clean pilot) **with a `fuzz_zip` target from day one** — never folded into a security tag, since adding hand-rolled, less-battle-tested parser surface inside a security release works against the release's own goal.

**Reopened by measurement (Phase 6.8 Steps 1–3 audit, 2026-06-08).** The deferral above weighed only `unsafe`/codec surface and missed a **resource-governance** axis — which is precisely Phase 6.8's mandate. A `dhat` measurement during the Steps 1–3 consistency audit found that `zip::ZipArchive::new` eagerly materialises the **whole central directory** into a fat per-entry `ZipFileData` (~25 fields, the filename stored 2–3× across `file_name` / `file_name_raw` / the internal name map): a **4.4 MB / 50 000-tiny-entry archive → ~25 MB peak (~5.7×, ~500 B/entry)**, versus the **~40 B/entry** anamnesis actually needs (`build_entry_index`'s `name → (offset, size)`). This amplification is bounded (entries are file-grounded) but is *not* reachable through `zip`'s API and *not* bounded by `ParseLimits`; only a lean vendored central-directory reader bounds it (~12× metadata reduction, measured). This is the concrete, measured trigger the original deferral lacked → **planned as Phase 6.12 (Vendored ZIP container reader), after the `v0.6.6` pickle-VM patch, before Phase 8**, PTH-first + `fuzz_zip`, NPZ keeping `miniz_oxide` for inflate.

**Complement, not duplication:** bounding *peak* heap regardless of model size is [Phase 10 (Streaming Output)](#phase-10-streaming-output)'s job (stream blocks to disk instead of materialising); 6.8 bounds what a parser will *accept* before it starts, Phase 10 bounds what it *holds* while running. Together they let an untrusted-input host reject hostile declarations early **and** cap honest-but-large work.

**Out of scope:** model authenticity / signing (detecting the injected file in the first place) and process / resource isolation (`rlimit`, cgroup, sandboxed subprocess) are the caller's links of the defence-in-depth chain — anamnesis owns only defensive parsing and the clean `Err` the host fails safe on.

**Deliverable:** `anamnesis` v0.6.3 — the security core (caller-configurable `ParseLimits` per-item + aggregate, a decompression-ratio cap, the documented inspect-before-parse policy gate) **plus** the `remember_to_bytes` in-memory dequant companion (a non-security `Added` that rides in the same tag so we don't ship a one-method release) **plus** the inflate-only `zip` dependency tightening (drops the unused `zopfli` compressor — a non-security `Changed`). Default behaviour unchanged; no breaking change. The `CHANGELOG` carries a `### Security` section (the governance work), an `### Added` section (`remember_to_bytes`), and a `### Changed` section (inflate-only `zip`), keeping the security narrative honest. Lands before Phase 8 so `pip install anamnesis-quant` exposes an already-governed parser. — **PUSH + tag `v0.6.3`**

### Phase 6.9: Quantized Dequant Bit-Exactness (Dogfooding Fixes)

**Goal (inserted 2026-06-10, stop-everything insertion ahead of the planned pickle-VM patch).** Fix the exact-parity defects surfaced by dogfooding `v0.6.3` inside candle-mi (full report: `docs/dogfooding-feedbacks/bnb-nibble-order-and-circular-fixture-validation.md` (internal dogfooding report, not tracked in the repo)), and fix the **methodology hole that let them ship green**: the BnB/AWQ/GPTQ cross-validation fixtures were generated by hand-rolled PyTorch reimplementations that shared the Rust code's blind spots — circular validation dressed as external. Re-anchoring every fixture on the canonical library's own code surfaced **three real correctness bugs** (the report predicted one confirmed + two suspects):

1. **BnB NF4/FP4 nibble order swapped** (decode + encode): anamnesis was low-nibble-first; bitsandbytes is high-nibble-first → element-permuted weights (confirmed end-to-end by candle-mi's forward-parity gate).
2. **BnB double-quant `nested_offset` dropped** (decode + encode + parse): bitsandbytes recovers `absmax = nested_dequant(...) + offset` (offset = mean of absmax, stored in the `quant_state` JSON blob); anamnesis ignored it → every recovered absmax biased low by 0.05–0.08 on real unsloth/medmekk DQ checkpoints. Found by this phase's re-anchoring, not by the original report.
3. **AWQ GEMM interleave missing** (decode): AutoAWQ packs nibbles in the order `[0, 2, 4, 6, 1, 3, 5, 7]` (both `qweight` and `qzeros`); anamnesis unpacked sequentially → column-permuted output (44 468 / 65 536 fixture elements wrong). 8-bit AWQ is now rejected as `Unsupported` — AutoAWQ's GEMM format is 4-bit only, so no canonical interleave exists to anchor against.

**GPTQ was confirmed correct** (sequential LSB-first + the `+1` zero-point offset matches GPTQModel's loader-side v1→v2 conversion + dequant) — but its fixtures were re-anchored anyway, because a true negative still needs a genuine external anchor to stay true.

**Methodology rule adopted (the real fix):** a dequant fixture's "expected" **must** come from the canonical library's own code — `bitsandbytes.functional.dequantize_4bit` / `int8_vectorwise_dequant` (CUDA kernel at generation time; fixtures stay CPU-checkable), AutoAWQ `unpack_awq` + `reverse_awq_order`, GPTQModel `TorchLinear.dequantize_weight` + `convert_gptq_v1_to_v2_format_module` — never a reimplementation of the formula. All BnB/AWQ/GPTQ cross-validation now passes at **0 ULP** (tightened from 1), with red-before/green-after proven against the unfixed code for both bug families.

- [x] Re-anchor `generate_bnb.py` on real bitsandbytes (7 fixtures, new `nested_offset` header field); prove red (6/6 NF4-FP4 fixtures fail vs the old decode, INT8 passes — exactly as predicted). — **commit**
- [x] Fix BnB nibble order (decode core + double-quant + encoder mirror + unit tests) and double-quant `nested_offset` (new parameter on `dequantize_bnb4_double_quant_to_bf16` / `encode_bnb4_double_quant`, parsed from the `quant_state` blob in `model.rs`). **Breaking API change**, flagged in the CHANGELOG. — **commit**
- [x] Re-anchor `generate_awq.py` on AutoAWQ's `packing_utils`; prove red (68 % of elements wrong); fix the interleave in `remember::awq` (`AWQ_ORDER`/`AWQ_REVERSE_ORDER`); reject `bits != 4`. — **commit**
- [x] Re-anchor `generate_gptq.py` on GPTQModel's module pipeline; convention confirmed; tighten to 0 ULP. — **commit**
- [x] Audit every other format's fixture anchor (GGUF/Ollama: real `gguf-py`; NPZ/PTH/safetensors: the format's own library; FP8: torch's native fp8 cast) — all genuinely external, no action needed. — **commit** — **PUSH + tag `v0.6.4`**

**Deliverable:** `anamnesis` `v0.6.4` — BnB NF4/FP4 (plain + double-quant), BnB INT8, AWQ, and GPTQ dequant are bit-exact (0 ULP) against their canonical libraries' own output on real-model fixtures; the encode side reproduces `bitsandbytes`' on-disk bytes byte-exactly; the circular-fixture methodology hole is closed crate-wide. Confirmed downstream by candle-mi's `bnb_nf4_llama_forward_parity` gate going green. — **PUSH + tag `v0.6.4`**

### Phase 6.10: Standard-Orientation Output for AWQ/GPTQ (Dogfooding Fix #2)

**Goal (inserted 2026-06-10, the second stop-everything dogfooding insertion).** Fix the output-contract defect surfaced by the second candle-mi dogfooding report (`docs/dogfooding-feedbacks/awq-gptq-dequant-transpose-orientation.md`, internal, not tracked in the repo): `remember` / `remember_to_bytes` emitted AWQ and GPTQ projection weights in the **GEMM-native `[in_features, out_features]`** orientation, but a standard `nn.Linear.weight` safetensors is **`[out_features, in_features]`** — so every 2-D projection weight came out transposed and no standard consumer (candle, `transformers` as a plain model) could load the output. The dequant **values** were already correct (Phase 6.9's 0-ULP anchoring); the **layout for standard consumption** was not, and the value-only cross-validation is structurally blind to it — the same class of gap as Phase 6.9's circular fixtures, one property up.

**The fix (validated against the canonical library):** GPTQModel's own `dequantize_model` applies `.T` to its GEMM-native `dequantize_weight()` when assigning to a plain `nn.Linear` — the transpose belongs at the output-contract boundary. The kernels keep their GEMM-native orientation (their 0-ULP anchoring and every Phase 6.9 fixture stay byte-for-byte untouched); `remember`'s AWQ/GPTQ arms transpose each quantized weight (cache-blocked `transpose_bf16` in `remember::quant_utils`) and emit `[out, in]`. Passthrough tensors (norms, biases, 2-D `embed_tokens` / `lm_head` kept in BF16) are untouched. Audit of every other format's emitted orientation: BnB4 (shape from the `quant_state` blob), BnB INT8, FP8 ×3, GGUF→safetensors (`shape.reverse()` at the CLI dispatch), and the NPZ/PTH/safetensors passthroughs are all already standard — only AWQ and GPTQ were wrong.

- [x] Output-orientation contract tests (`tests/remember_orientation.rs`): every quantized scheme loaded through the public `parse → remember_to_bytes → safetensors::deserialize` path on a synthetic **non-square** model, asserting emitted shape `[out, in]` **and** element mapping (`W_std[o][i] == W_native[i][o]`), plus passthrough byte-identity. Proven red against the unfixed code (AWQ/GPTQ emitted `[8, 16]` for an `in=8, out=16` projection), green after. GGUF↔safetensors reversal pinned with an absolute-orientation assert in the convert round-trip. — **commit**
- [x] `transpose_bf16` (tiled, `remember::quant_utils`) wired into the `remember` AWQ/GPTQ arms; kernel docs state the GEMM-native return layout explicitly; `# Memory` docs note the transient per-tensor transpose buffer. **Breaking behavior change** flagged in the CHANGELOG. — **commit** — **PUSH + tag `v0.6.5`**

**Deliverable:** `anamnesis` `v0.6.5` — AWQ/GPTQ `remember` output loads as a standard model (shape `[out, in]`, values unchanged); orientation is a tested contract for every scheme. Confirmed downstream by candle-mi's `validate_quantized_loading::{awq,gptq}_llama_forward_parity` gates going green. — **PUSH + tag `v0.6.5`**

### Phase 6.11: Pickle-VM Working-Set Governance

**Goal:** Close the resource-governance hole an **independent security audit surfaced in `v0.6.3`** (2026-06-09, re-verified against the code). The `.pth` pickle virtual machine (`src/parse/pth.rs`, `PickleVm::execute`) bounds only the `data.pkl` byte length (`MAX_PKL_SIZE` 100 MiB) and string/bytes payloads — the **value stack, memo clones, and nesting depth are charged to nothing** — so a small crafted pickle forces multi-GB heap or a recursive-`Drop` stack overflow → **DoS by process abort** (the crate builds `panic = "abort"`, so any of these aborts instantly). It is reachable from `parse_pth` **and** from `inspect_pth_from_reader` — the very path the README's inspect-before-parse recipe tells a host to run on untrusted input as the *cheap, safe* pre-filter — so the `v0.6.3` "untrusted-input resource governance" story has a real hole on its own advertised safe path. The finding directly refutes the in-code rationale at `parse_pth_with_limits` ("every value the VM builds is driven by an opcode in that bounded stream"): the 100 MiB cap bounds the opcode *stream*, not the heap each opcode produces. Ships as **`v0.6.6`**, before [Phase 8](#phase-8-python-bindings-pyo3), so `pip install anamnesis-quant` exposes a VM that is actually governed. *(Originally slated for `v0.6.4`, then `v0.6.5`; the two stop-everything dogfooding fixes — [Phase 6.9](#phase-69-quantized-dequant-bit-exactness-dogfooding-fixes) and [Phase 6.10](#phase-610-standard-orientation-output-for-awqgptq-dogfooding-fix-2) — took those tags.)*

**Threat model — three confirmed amplification vectors** (byte-level constructions in the audit; `max_total_bytes` mitigates none today because no site routes through `charge_alloc`):

- **(a) Flat stack** — 100 MiB of `N` (`NONE`) opcodes → ~5.9 GB heap (`sizeof(PickleValue)` ≈ 56 B, dominated by the `Global { module, name }` variant; ~56× amplification). No per-push charge, no stack-depth cap.
- **(b) Memo replay** — `BINGET` / `LONG_BINGET` deep-`clone()` a memoised list and push, unbudgeted; a ~1 MB file forces multi-GB heap because clone size is decoupled from the 2-byte opcode. This is *the* specific reason the documented invariant fails.
- **(c) Nesting / `Drop`** — `BINPERSID` (`Q`) `Box`-wraps one layer per byte with no depth check; `PickleValue`'s derived `Drop` is recursive, so a ~0.5 MB `Q`-chain overflows the call stack on drop. `MAX_PICKLE_NESTING` only guards *post-execution* traversal, not `execute()` or `Drop`.

The same audit **confirmed the rest of the parser surface safe** — the `is_allowed_global` allowlist is airtight (the VM never invokes callables → no RCE), and the dequant kernels, `ParseLimits`/`Budget` ordering, the safetensors `tensor_data` `.get()` backstop, NPZ + zip container, and GGUF all hold. So this is **one well-scoped gap, not a systemic failure**.

**Sequencing — three governance pieces, then tests/fuzz + the audit's one non-security nit, one patch version (`v0.6.6`):**

Steps 1–3 were unified into a **single `O(1)`-per-opcode accounting choke point** (a parallel `SlotMeta` depth/size stack alongside the value stack): `push_value` is the only way the stack grows, so the permanent floors and the caller budget are enforced at one site. A per-push *deep* walk would have been an `O(n²)` CPU-DoS in the guard itself (a `BINPERSID` chain), so depth is tracked incrementally and the deep-size walk runs only on the memo-clone opcodes (bounded by early budget rejection).

- [x] **Step 1 — Always-on structural cap:** permanent `MAX_PICKLE_WORKING_SET` (512 MiB) **and** `MAX_PICKLE_VM_DEPTH` (256) floors enforced *inside* `execute()` via `push_value` / the depth metadata, bounding (a) and (c) even under `ParseLimits::default()`. — **commit**
- [x] **Step 2 — Wire the working set to `Budget`:** every value-push and every `BINPUT`/`LONG_BINPUT`/`MEMOIZE`/`BINGET`/`LONG_BINGET` clone charges through the existing `Budget::charge_alloc`, the deep size on the memo clones — bounding (b) and giving `max_total_bytes` real teeth over the VM. `enforce_pickle_payload_cap` keeps only the per-item `MAX_PICKLE_PAYLOAD` pre-allocation cap; the cumulative charge moved to the single choke point. — **commit**
- [x] **Step 3 — Nesting-depth cap during `execute()`:** `MAX_PICKLE_VM_DEPTH` rejected at construction, so an over-deep value never forms; recursive `Drop` and every recursive walk (`Clone`, deep-size, the post-execution extraction traversal) stay ≤ 256 frames. Iterative `Drop` proved unnecessary — the depth cap is the cleaner, more obviously-correct control. — **commit**
- [x] **Step 4 — Regression tests + fuzz + the BnB nit:** four new tests assert each construction (`N`-flood, memo-replay, over-deep `Q`-chain) and the permanent byte floor return a clean `Err` *quickly* (the `Q`-chain trips under `UNBOUNDED_LIMITS` in ~260 bytes); the 81 existing `G1`–`G25` + fixture tests stay green; a real WSL2 `fuzz_pth` campaign ran clean (RSS-limited, so an unbounded-heap regression would surface as a libFuzzer OOM); and the BnB odd-`block_size` guard landed across all decode/encode entry points with tests. — **commit** — **PUSH + tag `v0.6.6`**

**Fuzz toolchain — confirmed available, just run it (verified 2026-06-09 on this machine's WSL2).** Nightly `rustc` + `cargo-fuzz` 0.13.1 + a C linker + the `llvm-tools` / `rust-src` nightly components are all installed, and `cargo +nightly fuzz list` enumerates every target (incl. `fuzz_pth`, `fuzz_pth_parse`, `fuzz_pth_limits`, and the Phase 6.13 owned-bytes `fuzz_*_bytes` set). **Do not hesitate or re-provision** — from a WSL shell, `cd /mnt/c/Users/Eric\ JACOPIN/Documents/Code/Source/anamnesis` and run e.g. `cargo +nightly fuzz run fuzz_pth -- -max_total_time=600`; seed from `tests/fixtures/pth_reference/*.pth`. Only caveat: `llvm-symbolizer` is absent (optional — `sudo apt-get install llvm` for symbolized crash traces; libFuzzer still catches every crash without it). If WSL won't start, it's the BIOS `SVM` (AMD virtualization) setting, not the toolchain.

**Out of scope:** CPU-time DoS (the VM stays `O(opcodes)` — a wall-clock budget is the host's job), and the **Vendored ZIP container reader** — that is its own [Phase 6.12](#phase-612-vendored-zip-container-reader) (`v0.6.7`, the separate, measured `zip::ZipArchive::new` ~5.7× central-directory amplification track; see the *Reopened by measurement* note under Phase 6.8).

**Deliverable:** `anamnesis` `v0.6.6` — the pickle VM's working set (value stack, memo clones, nesting) is bounded by both a permanent structural floor **and** the caller's `ParseLimits`, closing the audit's P0 and making the inspect-before-parse pre-filter safe to run on untrusted input. The `CHANGELOG` carries a `### Security` section. No API change; default behaviour unchanged for honest files. Found by the independent-review process stood up after `v0.6.3` — a process worth repeating each security tag. — **PUSH + tag `v0.6.6`**

### Phase 6.12: Vendored ZIP Container Reader

**Goal:** Replace `zip::ZipArchive::new` (the `.pth` / `.npz` central-directory parser) with a lean, vendored, **read-only** central-directory reader. The trigger is a measured resource-governance gap — full analysis in the *Decision coupled to this phase — vendor the ZIP container?* and *Reopened by measurement* notes under [Phase 6.8](#phase-68-untrusted-input-resource-governance): `ZipArchive::new` eagerly materialises the **whole** central directory into a fat per-entry `ZipFileData`, **~5.7× the file (~500 B/entry)** for a many-tiny-entry archive versus the **~40 B/entry** anamnesis actually needs (`build_entry_index`'s `name → (offset, size)`). That amplification is bounded (entries are file-grounded) but is *not* reachable through `zip`'s API and *not* bounded by `ParseLimits` — only an owned reader bounds it. (Distinct from the [Phase 6.11](#phase-611-pickle-vm-working-set-governance) finding: that one is *unbounded* heap → DoS; this is a *bounded* ~5.7× constant-factor efficiency cost.) Ships as **`v0.6.7`**, after the `v0.6.6` pickle-VM patch ([Phase 6.11](#phase-611-pickle-vm-working-set-governance)), before [Phase 8](#phase-8-python-bindings-pyo3).

**Scope & guardrails (carried from the Phase 6.8 decision — do not re-litigate):**

- **PTH-first.** `.pth` entries are STORED-only (`build_entry_index` already skips non-`Stored`), so the pilot reader is **zero codec** — pure central-directory + local-header offset parsing, the cleanest surface to own.
- **Never hand-roll the codec.** NPZ keeps `miniz_oxide` for DEFLATE inflate (the `unsafe`-heavy, upstream-*fuzzed* surface **stays**); only `zip`'s **non-codec** container parsing (`indexmap` / `memchr` / `crc32fast` / `displaydoc`) is replaced. Owning the container is a *resource-governance* win, not a codec-safety one.
- **`fuzz_zip` from day one** — the dedicated fuzz target lands *with* the reader, not after.
- `zip` moves to `[dev-dependencies]` (every `ZipWriter` use is already `#[cfg(test)]`-only fixture writing).

**Sequencing — one patch version (`v0.6.7`):**

- [x] **Step 1 — Vendored `.pth` central-directory reader:** STORED-only, builds the `name → (offset, size)` index bounds-checked against the mmap, behind the existing `parse_pth` API. Ship `fuzz_zip` alongside. Delivered with **full ZIP64 support** (EOCD record + locator + `0x0001` extra field — no regression on >4 GiB / >65 535-entry checkpoints) and an in-crate **differential oracle** (vendored index vs the `zip` crate across STORED/DEFLATE/ZIP64/multi-entry + a 256-archive randomized sweep). — **commit**
- [x] **Step 2 — NPZ over the vendored reader,** keeping `miniz_oxide` inflate for DEFLATE entries (codec untouched). Adds a `Read + Seek` `ReaderSource` + a `BoundedReader` entry-window; `inspect_npz` / `parse_npz` and the `.pth` reader path (`inspect_pth_from_reader`) now share `read_central_directory`. DEFLATE entries inflate in the consumer via `flate2` (the vendored reader stays codec-free); a non-`STORED`/`DEFLATE` `.npy` entry fails fast with `Unsupported`. — **commit**
- [x] **Step 3 — Drop the `zip` runtime dependency** (moved to `[dev-dependencies]`; `npz`/`pth` now pull only `flate2`); measured the metadata reduction with `dhat` against a 50 000-tiny-entry fixture (`tests/peak_heap_zip_metadata.rs`). **Result: 337 → 41 B/entry resident, 8.07× (3.12× peak)** — the 41 B/entry hits the projected ~40 B/entry target; the ~12× projection assumed `zip` ≈ 500 B/entry, but it measures 337 on short entry names, so ~8× is the real ceiling and the index (a sorted, `shrink_to_fit`-trimmed `Vec<(Box<str>, usize, usize)>`) sits at it. — **commit** — **PUSH + tag `v0.6.7`**

**Deliverable:** `anamnesis` `v0.6.7` — `.pth` / `.npz` container parsing on a lean owned reader (metadata reduction **measured: 337 → 41 B/entry resident, 8.07×**), the `zip` crate off the runtime path, `miniz_oxide` retained for inflate, `fuzz_zip` shipped. A pre-release security self-review folded in two hardening fixes on the new reader: the container reader now honours the caller's `ParseLimits` (CWE-770 — entry-count + central-directory allocation checked fail-fast; mmap path reads the directory zero-copy), and `DEFLATE` inflation on the `.pth` reader path is bounded to the declared, capped `uncompressed_size` (CWE-409 zip-bomb guard). No public API or behaviour change for legitimate files. — **PUSH + tag `v0.6.7`**

### Phase 6.13: Python-Readiness Hardening

**Goal:** Make the Rust *core* honestly able to back the binding-level safety promises [Phase 8](#phase-8-python-bindings-pyo3) makes — *before* those promises are frozen into a published `pip` API. Phase 8's hardening bullet pledges "every parser error surfaces as a catchable Python exception, never a process `abort`", an inspect-before-parse policy gate, and `ParseLimits` exposure — but four gaps live **below** the binding, in anamnesis itself, where a wheel cannot route around them: **(1)** the always-on `parse()` is mmap-backed, and a faulting mmap raises **`SIGBUS` / `SIGSEGV` — an OS signal Python `try/except` cannot catch** — so the "never a dead worker" pledge is unbacked for the exact hostile-upload case Phase 8 targets; **(2)** `AnamnesisError` has just three variants (`Parse` / `Unsupported` / `Io`), collapsing every DoS-cap rejection *and* every pickle-allowlist rejection into one opaque `Parse` string, so a multi-tenant backend cannot map "payload too large (limit hit)" vs "malformed" vs "disallowed pickle global" to different HTTP responses or alert channels; **(3)** a PyO3 extension built with the `panic = "abort"` mode the parser docs assume converts every Rust panic into an **uncatchable process abort**, voiding the catchable-exception pledge at the *profile* level; and **(4)** the `NumPy` / `BF16` data-ownership contract is undecided, and the obvious zero-copy implementation — a `NumPy` array borrowing Rust-owned mmap memory — is a **use-after-free reachable from pure Python** once the owning `ParsedModel` drops. All four are core-level, language-agnostic, and **one-way doors** once a Python API depends on them. Ships as **`v0.6.8`**, after [Phase 6.12](#phase-612-vendored-zip-container-reader) and before [Phase 8](#phase-8-python-bindings-pyo3).

**Why a separate phase (not folded into Phase 8):** the same reason [Phase 6.8](#phase-68-untrusted-input-resource-governance) shipped `ParseLimits` as a library feature *before* the bindings — these are *library* guarantees that benefit every consumer (candle-mi, hf-fetch-model, any Rust caller), not Python-only glue. Freezing the Python exception hierarchy, the untrusted-input entry point, and the returned-array ownership model against a core that cannot yet honour them would bake the gaps into a published `pip` contract that is expensive to change post-`1.0`.

**Sequencing — four core hardenings, one patch version (`v0.6.8`):**

- [x] **Step 1 — Copy-based (`no-mmap`) full-parse path, made the recommended untrusted entry.** `CONVENTIONS.md`'s accepted-`unsafe` table records the gap verbatim: *"Full mmap-based parsing has no non-`unsafe` equivalent and is exempt."* The reader-generic *inspection* APIs (`parse_safetensors_header_from_reader`, `inspect_npz_from_reader`, `inspect_pth_from_reader`, and the GGUF counterpart from [Phase 4.9](#phase-49-reader-generic-gguf-inspection)) cover **headers only**; the tensor-**data** read for the three mmap formats (safetensors always-on, `.pth`, `.gguf` — NPZ is already copy-based and absent from the mmap table) still goes through `memmap2::Mmap::map`, whose documented invariant is a read-only artefact with no concurrent writer. A truncated upload, a network / FUSE filesystem, or a concurrent writer faults the mapping → **`SIGBUS`**, an abort no caller can catch. Add a `parse_*_from_reader` / `parse_bytes` family that reads the artefact fully into owned memory (bounded by the same `ParseLimits` budget, via the same `enforce_*_cap` helpers so the two paths cannot drift) and parses with **zero `unsafe` and zero mmap**; document it as *the* entry point for untrusted input, leaving the mmap `parse()` as the explicit trusted-local-file fast path. Update the accepted-`unsafe` table's "Non-`unsafe` parity where it exists" clause — full parse now *has* parity and is no longer exempt. — **commit**

- [x] **Step 2 — Finer-grained `AnamnesisError`, and the canonical Rust→Python exception map.** `AnamnesisError` is already `#[non_exhaustive]`, so new variants are **additive** (no breaking change for wildcard matchers). Add **`LimitExceeded`** — every `ParseLimits` rejection and every permanent structural floor (`MAX_PKL_SIZE`, `MAX_PICKLE_WORKING_SET`, `MAX_PICKLE_VM_DEPTH`, `NPY_MAX_HEADER_BYTES`, `MAX_STRING_LEN`, the GGUF `MAX_*` family, the vendored-zip entry-count / central-directory caps, the `DEFLATE` ratio cap, and the `max_total_bytes` aggregate) returns it, carrying the limit name and the offending-vs-allowed values — so a host can answer *413 Payload Too Large* distinctly from *400 Bad Request*. Reclassify the **pickle-allowlist** rejection (a non-`torch.*` `GLOBAL`) from `Unsupported` into a dedicated **`DisallowedGlobal`** security-signal variant a backend can log / alert on as a potentially hostile upload. Keep `Parse` (generic malformed), `Unsupported` (recognised-but-unimplemented format / feature), and `Io`. Document — in `lib.rs` and the README — the **frozen** Rust→Python mapping the Phase 8 binding will implement: base `AnamnesisError(Exception)` → `ParseError` ← `Parse`, `UnsupportedError` ← `Unsupported`, `LimitExceededError` ← `LimitExceeded`, `SecurityError` ← `DisallowedGlobal`, and `Io` → builtin `OSError`. Migrating the construction sites is mechanical; the `CHANGELOG` carries a `### Changed` note (the pickle-global reclassification is the one observable change, acceptable pre-`1.0` and pre-binding). — **commit**

- [x] **Step 3 — Panic / abort-freedom as a tested invariant + the `unwind` build requirement.** Two parts. **(a) Profile:** establish and CI-enforce that the Python extension `cdylib` builds with **`panic = "unwind"`**, never `panic = "abort"` — PyO3's panic boundary (Rust panic → Python `PanicException`) works *only* while panics unwind; under `abort` any panic is an uncatchable process kill that silently voids Phase 8's central pledge. *(As built: `[profile.release] panic = "abort"` is now a committed profile, and this step adds `[profile.python]` — `inherits = "release"`, `panic = "unwind"` — the profile maturin builds the Phase 8 `cdylib` with via `--profile python`; `tests/panic_profile.rs` asserts both so the contract cannot regress before the `cdylib` exists.)* **(b) Invariant:** extend the `cargo fuzz` harness (all 13 targets, every format — incl. the three owned-bytes `fuzz_*_bytes` targets) to assert the stronger property — *every input yields `Result::Err`, never a panic or abort* — promoting the existing "runs clean" campaigns into an explicit no-panic contract, and audit that the `#![deny(...)]` lint floor (`unwrap_used`, `expect_used`, `panic`, `indexing_slicing`) plus the `checked_*` arithmetic discipline (`CONVENTIONS.md` § *When Parsing Untrusted Input*) leaves no reachable panic on any public entry point, including debug-mode arithmetic-overflow panics. *Done:* `tests/no_panic.rs` (a stable-CI `catch_unwind` battery over adversarial inputs, run in debug so overflow panics are in scope) plus the three owned-bytes fuzz campaigns (≈75.9 M executions, zero crashes); `docs/python-interop.md` records the panic-safety + unwind contract. — **commit `1ddbb70`**

- [x] **Step 4 — Decide and lock the `NumPy` / `BF16` data-ownership contract.** Two coupled decisions Phase 8's `numpy` interop hard-depends on, settled here so the binding cannot ship an unsafe shape. **Ownership:** a returned array must either *own* its bytes (a copy) or borrow Rust memory through a lifetime-safe capsule that keeps the owner alive — never a bare view into an mmap the owning `ParsedModel` can drop, which is a use-after-free callable from Python. Step 1's copy-based path makes owned-bytes the natural default. **`BF16`:** `NumPy` has no native `bfloat16`, so fix the contract now — return `ml_dtypes.bfloat16` arrays when that (optional) Python dependency is present, else raw `bytes` + an explicit dtype string (`NpzTensor` already models a `BF16` that `NumPy` cannot — see `CONVENTIONS.md` field-docs example). Capture the decision in a short `docs/python-interop.md` design note so Phase 8 *implements* rather than re-litigates it. *Done:* locked **owned-copy by default** (zero-copy `PyCapsule` a documented future opt-in) and **`ml_dtypes.bfloat16` else `bytes` + dtype string** (never a silent upcast); recorded in `docs/python-interop.md`, pinned by `tests/python_ownership_contract.rs` (owned extraction outlives a dropped `Parsed*`) + FFI-boundary doc-notes on `GgufTensor` / `PthTensor`. No new core API — the contract documents and tests what already exists. — **commit** — **PUSH + tag `v0.6.8`**

**Out of scope:**

- **The wheel perf cliff — now resolved by the Phase 7/8 ordering, not here.** Every headline speedup (2.7–54× dequant, 17.7× NPZ) is measured with `target-cpu=native` → AVX2; the repo ships **no `.cargo/config.toml`**, so a PyPI wheel — which must target a fixed baseline — would otherwise lose all of it. This is a *performance / packaging* concern, not a *safety* one, so it lives outside this hardening phase. It is addressed by the now-preceding [Phase 7 (CPU SIMD Pass)](#phase-7-cpu-simd-pass) — a runtime AVX2/NEON dispatcher on the shared pass-2 writer — together with [Phase 8 (Python Bindings)](#phase-8-python-bindings-pyo3)'s wheel-baseline decision (ship a primary `x86-64-v3` AVX2 wheel + an SSE2 fallback). Both land before the first wheel, so the launch benchmark reflects the advertised numbers.
- **All PyO3 / `maturin` / wheel / GIL wiring** stays in [Phase 8](#phase-8-python-bindings-pyo3) — this phase ships no `python` feature and adds no dependency.

**Deliverable:** `anamnesis` `v0.6.8` — the core can honestly back Phase 8's safety promises: a copy-based, mmap-free, `ParseLimits`-bounded full-parse path that cannot `SIGBUS` on a hostile upload (and is documented as the recommended untrusted-input entry point); a finer `AnamnesisError` taxonomy (`LimitExceeded`, `DisallowedGlobal`) with a frozen Rust→Python exception map; a CI-enforced `panic = "unwind"` extension profile plus a fuzz-asserted no-panic invariant; and a locked `NumPy` / `BF16` ownership contract. Language-agnostic — every Rust consumer benefits — and no behaviour change for honest files on the existing mmap path. The `CHANGELOG` carries `### Added` (reader-path parse, error variants) and `### Changed` (pickle-global reclassification) sections. — **PUSH + tag `v0.6.8`**

**New dependencies:** None. (`ml_dtypes` is a Phase 8 *Python*-side optional, not a Rust dependency; `pyo3` / `numpy` still arrive in Phase 8.)

### Phase 6.14: Convert-Matrix Completion (BF16 Hub)

**Goal:** Make `amn convert` complete and honest for the three targets that ship today (`safetensors`/`bf16`, scalar `gguf`, `bnb-nf4`) by routing every conversion through the in-memory **BF16 hub** anamnesis already has the pieces for — `parse → remember` (to BF16, in memory) `→ forget`/`write` (to target) — instead of the per-cell handlers that reject uncovered pairs. v0.6.0 ([Phase 6](#phase-6-format-conversion-matrix)) wired the common cells but left genuine holes: the `bnb-nf4` target accepts **only** a plain-BF16 safetensors source (`npz` / `.pth` / `gguf` → `bnb-nf4` all return `Unsupported`), `gguf → gguf` is unimplemented, and a quantised input → an encode target fails with a "dequantise first" two-hop the user must stage by hand. **None of these need new kernels** — they are composition of shipped primitives — so closing them *before* [Phase 8](#phase-8-python-bindings-pyo3) exposes `convert()` to a ~100× audience makes the matrix complete and the docs honest at low risk. Ships as **`v0.6.9`**, after [Phase 6.13](#phase-613-python-readiness-hardening), before [Phase 7](#phase-7-cpu-simd-pass).

Also lands the **caller-supplied GGUF metadata pass-through** the convert story needs. `write_gguf` already takes a `metadata: &HashMap<String, GgufMetadataValue>` map, but `amn convert --to gguf` passes none — so the output is a tensor-container GGUF with no KV (no `Arch:` line). A `--gguf-metadata <file>` / repeatable `--gguf-kv key=value` flag wires that *existing* writer parameter through to the CLI: anamnesis stamps whatever KV it is handed and stays strictly format-level; the *model knowledge* (architecture hyperparameters, tokenizer) stays the caller's responsibility (see **Out of scope**).

**The matrix today (verified `v0.6.7`) and the cells this phase wires:**

| input → target | `safetensors`/`bf16` | scalar `gguf` | `bnb-nf4` |
|---|---|---|---|
| safetensors (plain BF16) | ✓ | ✓ | ✓ |
| safetensors (FP8/GPTQ/AWQ/BnB) | ✓ dequant | **wire** (auto-chain) | **wire** (auto-chain) |
| GGUF | ✓ dequant | **wire** (dequant-in-place) | **wire** |
| NPZ | ✓ | ✓ | **wire** |
| `.pth` | ✓ | ✓ | **wire** |

**Sequencing — one patch version (`v0.6.9`):**

- [x] **Step 1 — BF16-hub dispatch core:** refactor `convert` so any input that can reach BF16 (full-precision `.pth` / NPZ / plain safetensors, or a dequantised quantised input) routes `parse → remember`-in-memory `→ forget`/`write`(target), replacing the per-cell `Unsupported` handlers. The eager in-memory hub is `O(2× model)` peak (same profile as `remember_to_bytes`; the streaming variant is [Phase 10](#phase-10-streaming-output)). *Done:* promoted out of the CLI into a new **library** module `src/convert.rs` (always compiled, publicly re-exported) — the dispatch previously lived in `src/cli.rs` behind the `cli` feature, so no library consumer could convert and [Phase 8](#phase-8-python-bindings-pyo3) could not expose `convert()` without a later refactor; `cli.rs` shrank 1440 → 701 lines. Format detection moved with it (one source of truth for the CLI's parse/inspect/remember too). **Dtype policy: the hub is a BF16 *pivot*, not a BF16 *floor*** — quantised tensors dequantise to `BF16`, scalar tensors keep their original dtype, so `.pth → safetensors` and `NPZ`-`F32` → `GGUF` stay lossless; `BF16` is materialised for a scalar only where the target demands it. Verified behaviour-preserving: `convert --to safetensors` is **byte-identical** to the old `remember` path on the FP8 and `.pth` fixtures. — **commit `6d4c223`**
- [x] **Step 2 — Fill the `bnb-nf4` column:** `npz → bnb-nf4`, `.pth → bnb-nf4`, `gguf → bnb-nf4` via the hub plus the existing [Phase 5](#phase-5-quantization-lethe) BnB-NF4 encoder (2-D weights encoded; biases / norms / embeddings pass through as BF16 — the encoder's existing contract). *Done:* the column opened structurally with Step 1's generic dispatch (`npz → bnb-nf4` flipped from `Unsupported` to working, turning its negative test positive); this step pins **both halves** of the encoder contract — `gguf → bnb-nf4` on a 64-element (one-block) tensor asserts the NF4 companions, and `.pth → bnb-nf4` on the committed AlgZoo fixture (`[2,1]`/`[2,2]`/`[2,2]`, all below the 64-element block) asserts the **passthrough** path: written through as `BF16`, no companions. Plus a `CONVENTIONS.md` audit of the Step-1 code (`ConvertOptions` constructors made `const fn`). — **commit `4d280fd`**
- [x] **Step 3 — `gguf → gguf` (dequantise-in-place) + auto-chain the two-hop:** a quantised GGUF → scalar GGUF (recover precision, re-emit as a scalar GGUF), and quantised-safetensors → `gguf` / `bnb-nf4` chained through BF16 internally so the user no longer stages a temp file. The old "dequantise first" error becomes the actual behaviour. *Done:* both already **ran** after Step 1 (the per-cell `Unsupported` handlers went away with the refactor — verified: FP8 safetensors → `gguf` now reports its dequant step). The real defect was quieter: `gguf → gguf` **silently dropped the source KV** (the writer passed an empty metadata map), re-emitting a bare tensor container no runtime can load. The hub now carries the source KV (`Hub.gguf_metadata`), which Step 4 merges caller KV over. *Plan correction:* the plan claimed `ParsedGguf::metadata` was private and needed a new accessor — it was already `pub const fn metadata()`; the duplicate was caught by the compiler and removed, so **no new public API** was required. Tests assert a `String` **and** a typed `U32` key survive the round trip with types intact. — **commit `b348d13`**
- [x] **Step 4 — `--gguf-metadata <file>` / `--gguf-kv key=value` pass-through:** wire the existing `write_gguf` `metadata` parameter through the CLI; KV is written verbatim. A `.json` file or repeated `--gguf-kv` are both accepted; values typed per the GGUF metadata-value grammar. **No architecture awareness** — anamnesis writes what it is given. *Done:* precedence runs **inherited source KV → JSON file → `--gguf-kv`**, so `convert --to gguf` finally emits an `Arch:` line instead of a KV-less tensor container. Plain JSON values are inferred (string, bool, integer → `u32`, float → `f32`, array typed from its first element); an explicit `{"type": "i32", "value": …}` / `{"type": "array", "item_type": "i32", "value": […]}` pins an exact width. *Why the escape hatch earns its keep:* inference cannot be right for every key — `tokenizer.ggml.token_type` is `Array<I32>` by llama.cpp convention but a JSON array of non-negative integers infers `Array<U32>`, and special-casing that key would import exactly the model knowledge this layer refuses; a test asserts **both** halves. `--gguf-kv` is always `String`-valued (split on the first `=`). API: `ConvertOptions` gains `gguf_metadata` + `with_gguf_metadata`; `new()` / `with_limits` lose `const` because the `gguf` build carries a `HashMap` (compiler-decided, per the `CONVENTIONS.md` const rule). 6 grammar unit tests (inference, explicit forms, and every malformed case) + CLI tests for the three-way merge and a malformed `--gguf-kv`. — **commit `f3c0849`**

  A follow-up `CONVENTIONS.md` pass over Steps 1–4 caught a real defect: `ConvertStats.passthrough` double-counted the dequantised tensors against its own documented contract (*"tensors written in their incoming dtype"*), so the three counters now **partition** the written set, pinned by an invariant test. — **commit `5cf800e`**
- [x] **Step 5 — Cross-format round-trip tests + docs:** extend `tests/cross_validation_convert.rs` with the newly-wired cells (byte-exact where reversible); refresh the README convert section, the FAQ convert answer, and the planned `convert-between-formats` tutorial to document the completed matrix. *Done:* the docs sweep landed earlier (README `Formats & quantization support` convert column, FAQ convert answer, `docs/cli-reference.md` matrix ❌→✅ + footnotes — commit `a3cadf8`); this step adds **six `convert()`-level tests** (`t15`–`t20`) that pin the *dispatch* rather than the primitives `t1`–`t14` already cover: the quantised-safetensors→gguf auto-chain, `gguf→gguf` byte-exact-scalar + typed-KV survival (the Step 3 regression), caller-KV-over-source merge, and `gguf`/`npz`/`.pth`→`bnb-nf4` (the cells that returned `Unsupported` before Step 1). Plus a `docs/tutorials/convert-between-formats.md` walkthrough with **real captured output** (`RedHatAI/Llama-3.2-1B-Instruct-FP8` → `bnb-nf4`/`gguf`; `gguf→gguf` KV inheritance on `Qwen2.5-0.5B-Instruct-GGUF`), linked from the FAQ. The Phase 6 goal's "any input → BnB" wording was corrected retroactively. — **commit `6adaa27`** — **PUSH + tag `v0.6.9`**

**Out of scope:**

- **Quantised GGUF *target* columns (`gguf-q4km`, FP8, IQ, TQ, MXFP4).** These need the encode kernels from [Phase 8.5](#phase-85-lethe-encode-completion); this phase completes *input coverage* for the three *current* targets, not the quantised target columns. The full input×target grid closes when 8.5 lands.
- **Architecture-aware GGUF metadata auto-generation.** Synthesising `llama.context_length`, `attention.head_count_kv`, the multi-thousand-token `tokenizer.ggml.tokens` array, chat templates, and per-architecture hyperparameters cannot be derived from the tensors — it comes from the source model's `config.json` / `tokenizer.json` (which `convert` does not ingest) and tracks llama.cpp's evolving per-arch conventions. That is a **model-packaging layer** and belongs in a downstream crate (e.g. `hf-fetch-model`, which already reads `config.json` and could supply the KV that Step 4's flag then writes). Step 4 provides the *mechanism* (write caller KV); it deliberately does not provide the *model knowledge*.

**Deliverable:** `anamnesis` `v0.6.9` — `amn convert` routes every shipped (input × current-target) pair through the BF16 hub: the `bnb-nf4` target now accepts NPZ / `.pth` / GGUF / quantised-safetensors sources, `gguf → gguf` dequantises in place, and quantised inputs auto-chain through BF16 (no hand-staged temp file). Plus a `--gguf-metadata` / `--gguf-kv` pass-through so a caller can write the KV that makes a GGUF inference-loadable, while anamnesis stays format-level. No new kernels; the quantised GGUF target columns still land at Phase 8.5. The Phase 6 deliverable's "any input → BnB" wording is corrected to "BF16-safetensors → BnB" retroactively. — **PUSH + tag `v0.6.9`**

**New dependencies:** None. Reuses the [Phase 5](#phase-5-quantization-lethe) BnB encoder, the [Phase 6](#phase-6-format-conversion-matrix) `write_gguf` writer (including its existing `metadata` parameter), and the in-memory `remember` path.

### Phase 7: CPU SIMD Pass

> **⚠️ Measured update (2026-07, branch `phase-7-cpu-simd`, [`docs/perf-experiments.md`](docs/perf-experiments.md) Experiment 10).** A measurement-first Stage 0 **disproved this phase's core thesis.** A bit-exact, hand-written AVX2 `f32x8_to_bf16x8` — the shared-writer helper this phase is built around — measured **1.02× (native) / 1.04× (SSE2): null.** Root causes, all measured: the shared pass-2 writer is **bandwidth-bound** (~0.85× the single-core memcpy ceiling), so no ISA beats DRAM; the compiler **already** auto-vectorizes the FP8/GPTQ/AWQ arithmetic (confirmed via `cargo asm` index-0 disassembly); and the slowest kernels (IQ2/IQ3 lattice codebooks) are **gather-bound** (`vpgatherdd` is slow on Zen 3). **Conclusion: explicit SIMD is exhausted with evidence — no product `unsafe` ships** (per [`CLAUDE.md`](CLAUDE.md) "no measured win → no commit"). The AVX2 prototype is preserved in the `#[ignore]` harness [`tests/bench_pass2_adhoc.rs`](tests/bench_pass2_adhoc.rs) as reproducible proof. The **largest measured lever is multi-threading** (every kernel is single-threaded on a 16-core CPU; dequant is embarrassingly parallel), so **Phase 7 is re-scoped to multi-threaded dequant**, governed by the new [`CONVENTIONS.md`](CONVENTIONS.md) "When Parallelizing Work" section. The original SIMD plan below is retained as the record of what was planned and empirically tested.

**Goal (original — superseded by the measured finding above):** Replace the scalar pass-2 `f32 → BF16` loop in every dequantiser with an explicit, runtime-dispatched AVX2 / NEON vectorised version, giving a 4–8× speedup on the hot path without touching the correctness-verified scalar kernels. This is the first time anamnesis commits to explicit SIMD intrinsics — up to `v0.6.x` the project relied entirely on auto-vectorisation through the loop-fission + `chunks_exact_mut(2)` pattern. Runtime dispatch (`is_x86_feature_detected!`) is the load-bearing addition: it lets a *single distributed artefact* — most importantly a PyPI wheel, which cannot be built with `target-cpu=native` — select the AVX2 path at run time instead of baking one ISA in at compile time.

**Why this is a single phase and not per-format work:** Phases 1–4.5 all share the same `f32_bits_to_bf16_bits` pattern (defined once at [src/remember/fp8.rs:101](src/remember/fp8.rs#L101) and reused verbatim by `gptq.rs`, `awq.rs`, `bnb.rs`, and `gguf.rs`). A single `f32x8_to_bf16x8` SIMD helper retrofits every existing dequantiser at once, with one `unsafe` module, one `// SAFETY:` contract, one benchmark harness, and one cross-format round of cross-validation. Splitting the work per format would duplicate the intrinsic surface area across five modules and violate `CONVENTIONS.md`'s "unsafe lives in a single, dedicated module" rule.

The Phase 5 / 8.5 encode kernels write quantized bytes (not BF16), so they don't share this exact pass — but their absmax-then-round-and-pack inner loops are similarly auto-vectorisation friendly and could pick up SIMD intrinsics in a follow-up to this phase if the later encode-side benchmarks (Phase 6.5 + Phase 8.5 cross-validation results) demand it.

**Why now (moved ahead of the Python bindings):** the original plan deferred this until benchmark pressure from real users demanded it; the [Phase 8](#phase-8-python-bindings-pyo3) Python bindings invert that. A `pip install` exposes anamnesis to a ~100× audience that will benchmark it on day one, and a distributed wheel cannot use `target-cpu=native` — so without a runtime-dispatched SIMD path a default wheel ships the x86-64 SSE2 baseline and silently loses the AVX2 throughput every headline number (2.7–54× dequant, 17.7× NPZ) is measured at. Phase 8 ships the *packaging* half of the answer (an `x86-64-v3` AVX2 wheel + an SSE2 fallback — see Phase 8's wheel-baseline decision); this phase supplies the complementary *code* half — the runtime AVX2/NEON dispatcher on the shared pass-2 writer, which keeps even the SSE2 fallback wheel fast on capable CPUs and gives every Rust embedder the same single-source-of-truth SIMD helper regardless of how they set their own `target-cpu`. Settling it *before* the bindings means the launch benchmarks are measured against the final shipped code paths, not retrofitted after users report the gap. A `TODO(phase4-followup)` comment already sits on [`write_scratch_to_bf16`](src/remember/gguf.rs) flagging the intent.

**Approach:** Add a `simd` feature flag. Under that flag, introduce `src/remember/simd.rs` — a single dedicated module containing `#[target_feature(enable = "avx2")] unsafe fn f32x8_to_bf16x8(...)` and its NEON equivalent. The `write_scratch_to_bf16` helper (currently in `src/remember/gguf.rs` but logically shared across all dequantisers) moves to this module and becomes a runtime dispatcher: `is_x86_feature_detected!("avx2")` → AVX2 path, `std::arch::is_aarch64_feature_detected!("neon")` → NEON path, else fall through to the existing scalar loop. The scalar path stays the canonical correctness reference; the SIMD paths are tested bit-exactly against it via golden-vector cross-checks.

Per [`CONVENTIONS.md`](CONVENTIONS.md)'s accepted-unsafe table, all of the following must hold:

1. `unsafe` lives in a **single, dedicated module** (`src/remember/simd.rs`) — never scattered.
2. Every `unsafe` block carries a `// SAFETY:` comment documenting the invariants (lane count, alignment, target-feature preconditions).
3. The module is gated behind `#[cfg(feature = "simd")]` — users who don't enable the feature get `#![forbid(unsafe_code)]` unchanged.
4. The safe scalar fallback exists and is tested identically to the SIMD path.

> **The 8 checkboxes below are the SUPERSEDED SIMD plan** — retained as the tested record (measured null, see the banner and Experiment 10); **not pursued, no `unsafe` shipped.** The plan that actually shipped is "Phase 7 as shipped" after the deliverable.

- [ ] **`simd` feature flag + `remember::simd` module scaffold** — new `Cargo.toml` entry, `#[cfg(feature = "simd")] pub mod simd;` in `remember/mod.rs`, `cfg_attr(feature = "simd", allow(unsafe_code))` in `lib.rs`, and a new row in the `CONVENTIONS.md` accepted-unsafe table — **commit**
- [ ] **`f32x8_to_bf16x8` AVX2 intrinsic** — 8-wide round-to-nearest-even `f32 → BF16` lane-for-lane equivalent to the scalar `f32_bits_to_bf16_bits`. Bit-exact against the scalar reference (golden-vector test) — **commit**
- [ ] **`f32x4_to_bf16x4` NEON intrinsic** — ARM64 equivalent for Apple Silicon and AWS Graviton. Same bit-exactness requirement as the AVX2 path — **commit**
- [ ] **Runtime dispatch in `write_scratch_to_bf16`** — move the shared helper out of `src/remember/gguf.rs` into `src/remember/simd.rs` (or a new `remember::bf16_writer` shim). Retrofit FP8, GPTQ, AWQ, BnB, and GGUF pass-2 loops to call the shared dispatcher. Delete the per-kernel scalar copies — single source of truth — **commit**
- [ ] **Criterion bench harness** — benchmarks comparing scalar vs SIMD vs PyTorch CPU on the existing FP8/GPTQ/AWQ/BnB/GGUF cross-validation fixtures. Target: ≥ 4× speedup on `BF16`-writing pass 2 for tensors ≥ 1 MB. Publish the numbers in the crate README — **commit**
- [x] **`copy_to_contiguous` flat-index pass-2 conversion** — **dropped.** It was SIMD-plan scaffolding; the path is rare (<0.1 % of `state_dict` files), there is no measured need, and Phase 7 shipped no SIMD. Revisit only if a real hot-path case surfaces.
- [x] **AWQ/GPTQ pass-2 zip-chain audit** — **done (Experiment 10):** the pass-2 arithmetic *already* partially auto-vectorises (`vsubps`/`vmulps` in the index-0 disassembly of both kernels); a naive fission of the loop *regressed* it to scalar and was reverted. No refactor shipped — the auto-vectoriser already achieves what this item hoped for.
- [ ] **Cross-format correctness sweep** — re-run every Phase 1–4.5 cross-validation test with `--features simd` and assert bit-identical output against the scalar path. No format may regress — **commit** — **PUSH + tag `v0.7.0`**

**Deliverable:** `anamnesis` v0.7.0 — `BF16`-writing pass 2 runs 4–8× faster on AVX2 and NEON CPUs, scalar fallback preserved for `forbid(unsafe_code)` users, with cross-kernel consistency (FP8 / GPTQ / AWQ / BnB / GGUF all benefit from the same single-source-of-truth SIMD helper), and a runtime dispatcher that lets the [Phase 8](#phase-8-python-bindings-pyo3) wheels deliver AVX2 throughput without a `target-cpu=native` build. — **PUSH + tag `v0.7.0`**

**New dependencies:** None at runtime — uses `std::arch` intrinsics directly. Optional dev-dependency on `criterion` for the bench harness.

---

#### Phase 7 as shipped: multi-threaded per-tensor dequant

Replacing the null SIMD plan above with the **measured** lever (~3–4×, [`docs/perf-experiments.md`](docs/perf-experiments.md) Experiment 11). No `unsafe`, no new runtime dependency.

- [x] **Measurement-first investigation** — roofline + `cargo asm` audit + GGUF kernel sweep + a bit-exact hand-written AVX2 `f32x8_to_bf16x8` prototype proving explicit SIMD is null (1.02×/1.04×); harness `tests/bench_pass2_adhoc.rs`, Experiments 10–11 — **commit `ae619aa`**
- [x] **`CONVENTIONS.md` "When Parallelizing Work"** — determinism mandatory, disjoint outputs, caller-owned thread budget bounded by hardware (never file-declared counts), `// PARALLEL:` annotation — **commit `ae619aa`**
- [x] **`parallel` Cargo feature (default-ON) + `RememberOptions` / `with_threads`** + `remember_with_options` / `remember_to_bytes_with_options`; existing `remember` signatures unchanged; budget `None → min(available_parallelism, 4)`, `Some(n) → n.max(1)` — **commit `934bf81`**
- [x] **Parallel `ParsedModel::dequantize_all`** — per-tensor `std::thread::scope` over disjoint chunks, results sorted by header index → **byte-identical for any thread count**; determinism test across `{1, 2, 4}` (feature on and off); kernels untouched, bit-exact-vs-PyTorch suite green — **commit `934bf81`**
- [x] **`ConvertOptions.threads` / `with_threads`** — the safetensors input path parallelises for free (reuses the model dequant) — **commit `934bf81`**
- [x] **GGUF-reader parallelisation** — **moved to [Phase 7.2](#phase-72-gguf-reader-parallelisation--fine-tuning) (v0.7.2)**: `read_gguf`'s own per-tensor loop over mmap-borrowed `ParsedGguf` needs a loop restructure before it can join the scoped-thread pool. Deferred so v0.7.0 ships the done-and-verified parallel dequant now. *(This bullet originally also cited `ParsedGguf: Sync` as a prerequisite; Phase 7.2 measured that it was already satisfied — see that phase's banner.)*
- [x] **README threading note** — documented the `parallel` feature + `min(cores, 4)` default in the README "Performance & validation" section; the release checklist follows — **PUSH + tag `v0.7.0`**

**Deliverable:** `anamnesis` v0.7.0 — whole-model `remember` / `convert` dequantise **~3–4× faster** on multi-core CPUs (DRAM-bandwidth-bound, so a modest `min(cores, 4)` default captures ~90 % of the win while leaving the host's cores free), **byte-identical output at any thread count**, opt-out via `default-features = false` for sequential/wasm builds. Explicit SIMD was measured and rejected — no product `unsafe`. — **PUSH + tag `v0.7.0`**

### Phase 7.1: GGUF Reader-Generic Full Front Matter

**Goal:** Unblock `hf-fm` v0.11.2 (remote `GGUF` inspect) with full tensor-table
parity, not just the aggregate summary Phase 4.9's `inspect_gguf_from_reader`
(0.4.5) provides.

**Context.** `hf-fm`'s remote inspect for `NPZ` (v0.11.0) and safetensors
(v0.11.1) both render a full per-tensor table (name/shape/dtype/offset),
sourced from anamnesis's `inspect_npz_from_reader` / `parse_safetensors_header_from_reader`
— both already return the complete tensor list, not just aggregate stats.
`GgufInspectInfo` (the only reader-generic `GGUF` output that existed before
this phase) is deliberately summary-only — version/arch/tensor_count/total_bytes/
distinct-dtypes/alignment, no per-tensor list — because it was scoped as a
cheap inspect-before-parse *policy gate*, not a rendering source. Wiring
remote `GGUF` inspect on top of it alone would have made `hf-fm`'s `--tree`
/ `--dtypes` / `--filter` / per-tensor listing silently degrade for `GGUF`
specifically, the one format not at parity with its cached and sibling-remote
counterparts.

- [x] **`GgufFrontMatter`** promoted from an internal-only type to `pub`
  (`version`, `alignment`, full `metadata` table, full `tensor_infos` list) —
  the same shape `ParsedGguf::tensor_info()` / `::metadata()` expose for the
  mmap-backed path, now available over any `Read + Seek` source.
- [x] **`parse_gguf_front_matter_from_reader<R: Read + Seek>`** /
  **`_with_limits`** — thin wrappers over the existing `read_gguf_structure`
  core (no new parsing logic; substrate- and limits-equivalent with
  `inspect_gguf_from_reader` by construction).
- [x] **`GgufFrontMatter::inspect()`** — cheap reduction to the aggregate
  `GgufInspectInfo`, via the same shared `build_inspect_info` helper.
- [x] 5 new unit tests (`front_matter_from_reader_*`) + `fuzz_gguf_front_matter` target.

**Deliverable:** `anamnesis` v0.7.1 — reader-generic full `GGUF` front
matter, closing the parity gap `inspect_gguf_from_reader` left open. — **PUSH + tag `v0.7.1`**

**New dependencies:** None.

### Phase 7.2: GGUF-Reader Parallelisation + Fine-Tuning

**Goal:** A focused fine-tuning release between the front-matter patch ([Phase 7.1](#phase-71-gguf-reader-generic-full-front-matter), v0.7.1) and the Python bindings ([Phase 8](#phase-8-python-bindings-pyo3), v0.8.0). Two threads:

1. **GGUF-reader parallelisation** (deferred from Phase 7). The `convert` GGUF-*input* path (`read_gguf`) dequantised tensors single-threaded and did not even receive the caller's thread budget. Bring it under the same per-tensor parallel dispatch — same `ConvertOptions.threads` budget, same determinism contract (byte-identical across thread counts).
2. **Pre-bindings fine-tuning.** A deliberate stabilisation pass before the ~100× audience arrives at Phase 8: an ergonomics review of the `RememberOptions` / `ConvertOptions` surface, doc polish, and any small correctness/perf items surfaced by real use — so the Python bindings freeze a *settled* API rather than one still in motion.

> **⚠️ Two planning assumptions were corrected by measurement.**
> **(a) `ParsedGguf: Sync` was never a blocker.** This phase was scoped around needing it; a compile-time assertion showed it was *already* satisfied — every field (`Backing`, the metadata `HashMap`, the tensor-info `Vec`) is `Sync`, and `memmap2::Mmap` is `Send + Sync`. No `unsafe`, no marker impl. `tests/parallel_contract.rs` now asserts it so a future field addition fails by name rather than as an inscrutable closure bound.
> **(b) The win is ~1.9×, not the ~3–4× the safetensors path enjoys** ([`docs/perf-experiments.md`](docs/perf-experiments.md) Experiment 12). The hub owns a `Vec<u8>` **per tensor**, which is structurally Experiment 11's *`Vec`-per-task* case — and that experiment measured its ceiling at 2.2×, versus 2.9× for pre-allocated disjoint slices. The reader lands exactly there. Going faster means redesigning `Hub` toward one contiguous model-wide buffer: a memory-layout change with an API blast radius that also disturbs the Phase 6.14 copy-elimination work, so it is recorded as the known ceiling rather than attempted here. End-to-end `convert()` gains less again (1.19–1.36×) because writing the multi-`GiB` output is ~60 % of the wall clock and is inherently sequential — **Amdahl, not a defect**.

- [x] **Shared parallel dispatch (`src/parallel.rs`)** — one `map_indexed` helper replacing v0.7.0's inline `thread::scope` block, claiming work through an **atomic cursor** instead of contiguous equal-count chunks (GGUF tensor sizes are too skewed for a static split); index-tagged + sorted results, so ordering is independent of steal order *and* thread count; deterministic lowest-index error selection matching the sequential loop. Both the safetensors and GGUF paths now share one `// PARALLEL:` site — **commit**
- [x] **Measured `MIN_PARALLEL_BYTES` (4 MiB)** — the named size floor `CONVENTIONS.md` rule 3 requires and v0.7.0 left implicit. Calibrated, not guessed: a 4-worker scoped pool costs **236 µs** to spawn+join on Windows against ~1.05 GB/s of single-thread reader throughput → break-even ~0.5 MiB, taken with an ~8× margin — **commit**
- [x] **Parallel `read_gguf` + budget threaded through `read_hub`**, determinism-tested across `{1, 2, 4, 8, 16}` and the resolved default, for the `safetensors` / `gguf` / `bnb-nf4` targets — **commit**
- [x] **First quantised-GGUF convert coverage** — a coverage hole this phase surfaced: every existing GGUF-input convert test builds its fixture with `write_gguf`, which *rejects* quantised dtypes, so the branch being parallelised was exercised only against the gitignored multi-GiB local models and **never in CI**. Closed with a hand-rolled quantised-GGUF writer + a 17-tensor mixed fixture checked against the kernel directly — **commit**
- [x] **API/doc fine-tuning ahead of the bindings** — `RememberOptions::new()` + `with_threads` as a **builder** (breaking; aligns with `ConvertOptions`, one-line migration), `remember_with_progress_and_options` (progress *and* a budget were previously mutually exclusive), CLI `--threads` on `remember` / `convert` (the budget was unreachable from the CLI), and a corrected `ConvertOptions::threads` doc — **commit**
- [x] **`benches/convert.rs` (CodSpeed)** — whole-model groups at **1 and 4 threads**, closing the gap where Phase 7's headline speedup had no continuous regression guard; plus a **TSan job** at [`.github/workflows/tsan.yml`](.github/workflows/tsan.yml) — runnable, documented, but `workflow_dispatch`-only rather than gating: `-Zbuild-std` is unusable with `cargo test` ([cargo#13146](https://github.com/rust-lang/cargo/issues/13146)) and an uninstrumented `std` makes libtest itself report false races ([rust#39608](https://github.com/rust-lang/rust/issues/39608)), **resolved just after the tag**: a `--bin` harness plus an instrumented `std` gets it green, so the `CONVENTIONS.md` race-detector rule is now **satisfied** (the fix lands in v0.7.3; v0.7.2 shipped with it open) — **commit** — **PUSH + tag `v0.7.2`**

**Deliverable:** `anamnesis` v0.7.2 — GGUF-input conversions parallelised (**~1.9×** on the reader stage at the default budget, byte-identical at any thread count), a settled `RememberOptions` / `ConvertOptions` API ahead of the Python bindings, the first CI coverage of quantised-GGUF conversion, and continuous benchmarking + race detection for every threaded path. — **PUSH + tag `v0.7.2`**

**New dependencies:** None.

### Phase 7.3: Caller-Chosen Output Dtype (GGUF / `convert` path)

**Goal:** Make the dequantisation output type a **caller-chosen parameter** (`BF16`, `F32`, `F16`, and whatever comes later) instead of the hard-coded `BF16` the crate has emitted since its first commit. Ships as **`v0.7.3`** covering the `GGUF` / `convert` path, where the architecture already accommodates it; the `remember` path follows as [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path). Both land deliberately *before* [Phase 8](#phase-8-python-bindings-pyo3).

> **⚠️ Scoped into two tags by an audit finding, not by size alone.** The original single-phase plan assumed the cheap `GGUF` path and the `TargetDtype` public API were the same piece of work. They are disjoint. [`QuantScheme`](src/parse/safetensors.rs) shows `ParsedModel::remember`, the only consumer of `TargetDtype`, covers **four kernel families across seven quantised variants** (`FP8` as `FineGrainedFp8` / `PerChannelFp8` / `PerTensorFp8`, plus `Gptq`, `Awq`, `Bnb4`, `BnbInt8`) and **never reaches a `GGUF` kernel**: `GGUF` dequant is reachable only through `convert` ([`src/convert.rs`](src/convert.rs)) and the CLI, neither of which accepts an output-dtype parameter at all today.
>
> So the phase's *motivation* (the exactness table below, measured entirely on `gguf-py`) sits on one path and the API it is named after sits on the other. **v0.7.3 takes the `GGUF` / `convert` side**: the shared writer, all 24 `GGUF` kernel functions that come with it for free, a new output-dtype parameter on `ConvertOptions`, and the direct `F32`-vs-`gguf-py` cross-validation that realises the whole exactness claim. **[Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path) takes the `remember` side**: `TargetDtype::{F32, F16}` and the four families whose kernels fuse the narrowing into the loop body and therefore cannot reuse the writer.

**Why this is a real gap, not a nice-to-have.** `TargetDtype` has had exactly one variant since commit `cdb9331` (2026-03-21) — the commit that introduced `remember`. It was marked `#[non_exhaustive]` from that day, so the design always anticipated more variants; none ever arrived. Searching the ROADMAP, CHANGELOG and every design doc turns up **no note justifying `BF16` as the only output**: the sole written rationale ([`docs/python-interop.md`](docs/python-interop.md)) argues the *binding* must not silently widen `BF16 → float32`, which presupposes the choice rather than defending it. It was **assumed, not decided.**

**Prior art: the extension points were built on day two, then never used.** This was *anticipated* even though it was never *designed*. Within 48 hours of `TargetDtype` appearing, commit `29f85b1` (2026-03-22) added two changes whose CHANGELOG entries justify them **explicitly by future variants**:

- `FromStr for TargetDtype` — *"centralizes string-to-enum parsing so new variants cannot be silently missed in the CLI"*
- `derive_output_path` matching `TargetDtype` exhaustively — *"instead of a wildcard that would silently produce broken paths for future variants"*

Together with the day-one `#[non_exhaustive]`, that is **three separate pieces of scaffolding for output dtypes that never arrived**. They are all still in place and still load-bearing for exactly one variant: `FromStr` today has a single arm (`"bf16" =>`) and an error string reading *"supported target dtypes: bf16"*. Adding variants is therefore less "add a feature" than **"hang something on the hooks the crate has carried since its second day"**.

*(One correction to that account, found while auditing this phase: `derive_output_path` no longer matches `TargetDtype` directly. [`src/cli.rs`](src/cli.rs) derives the filename suffix from `target.to_string()`, so exhaustiveness now lives one level away, in the wildcard-free `Display` impl on [`src/model.rs`](src/model.rs). The guarantee survives intact, but a new variant has to reach `Display` before the output path is right, which is a less obvious coupling than the original CHANGELOG entry describes. Both sites are listed explicitly in [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path)'s bullets so neither is missed.)*

**Measured cost of the assumption** (`SmolLM2-135M-Q4_K_M`, gguf-py `float32` vs its round-to-nearest-even `BF16`):

| tensor | qtype | max rel err | mean rel err | exactly representable in `BF16` |
|---|---|---:|---:|---:|
| `token_embd.weight` | `Q8_0` | 3.891e-03 | 1.364e-03 | **3.31 %** |
| `blk.0.ffn_down.weight` | `Q6_K` | 3.891e-03 | 1.369e-03 | **3.29 %** |
| `blk.0.ffn_gate.weight` | `Q5_0` | 3.891e-03 | 1.308e-03 | 12.77 % |
| `blk.0.attn_k.weight` | `Q5_0` | 3.891e-03 | 1.210e-03 | 19.88 % |

**80–97 % of dequantised values are not `BF16`-representable and are rounded.** The arithmetic is forced: a `Q8_0` value is an `f16` scale (11-bit significand) × an `int8`, needing up to ~18 bits; `BF16` holds 8, `F32` holds 24. **`F32` is the only output width that does not add a rounding step of its own** (see *What "exact" does and does not mean here* below for where that stops short of mathematical exactness). The max relative error is exactly `2⁻⁸` — half a `BF16` `ULP`, as it must be.

The usual defence ("quantisation error dwarfs `BF16` rounding") holds for `Q4_K` and below but **does not hold for the high-precision types**: `Q8_0`'s own quantisation step is ~1/254 ≈ 0.39 % of the block max — the *same order* as `BF16`'s 0.39 % half-`ULP`. For `Q8_0`/`Q6_K` the crate is adding rounding comparable to the error the format exists to avoid.

This also sharpens what the crate's headline **"bit-exact, 0 `ULP`"** claim means: it is 0 `ULP` against *the reference rounded to `BF16`* — which is exactly how the fixtures are built — not against the true dequantised value.

**What "exact" does and does not mean here.** Two senses get conflated easily, and only the first is what this phase delivers:

1. **Exact against the reference.** `F32` output removes anamnesis's own narrowing step, so the emitted value *is* the `f32` that `gguf-py` (and `ggml-quants.c`) produce. This is the claim the phase makes and the claim the new cross-validation tests.
2. **Exact in the real-number sense.** True for the pure-product kernels, where every step is a multiplication of exactly-representable factors: `Q8_0` and `Q5_0` (an `f16` scale's 11 significand bits times a small int, ~18 bits) and `Q6_K` (11 + 7 + 6 = 24 bits, landing exactly on `f32`'s 24-bit significand at both of its two steps). **Not** guaranteed for the min-offset K-quants `Q2_K` / `Q4_K` / `Q5_K`, whose final `d·q - dmin·m` subtracts two `f32` values at different exponents and can itself round. There, `f32` is the reference's own value, not a mathematically exact one.

The deliverable is therefore worded as *removing a narrowing step*, not as *recovering the true value* for every kernel.

**Design: a template parameter, static inside and dynamic at the edge.** The output element type becomes a generic parameter, monomorphised exactly like a C++ template type argument, with a single runtime `match` at the public boundary so the CLI and the Phase 8 bindings (a dtype string) can still choose at run time. **The two CLI surfaces need different flag names**, because `--to` is already taken and means different things on each: `amn remember --to <dtype>` already selects an output dtype, so it simply gains `f32` / `f16` in [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path), while `amn convert --to <format>` selects an output *format*, so the dtype arrives beside it as `--out-dtype` in this phase.

```rust
/// The element type a dequant kernel writes. Monomorphised — no dynamic
/// dispatch, no per-element branch, and the kernels never name it.
pub trait OutputElement: Copy + Send + Sync {
    const BYTES: usize;
    const DTYPE: Dtype;
    fn write_le(value: f32, out: &mut [u8]);
}
// impls: Bf16Out (default, unchanged behaviour), F32Out, F16Out
```

**The architecture already fits this on the `GGUF` side, and the cost really is far lower than it looks there.** Every `GGUF` kernel writes into an `&mut [f32]` scratch and **never mentions `BF16`**; the narrowing happens at exactly **two call sites**, inside `run_legacy_kernel` and `run_super_kernel`, both calling the single `write_scratch_to_bf16` ([`src/remember/gguf.rs`](src/remember/gguf.rs)). Making that tiny writer generic (rather than the kernels) leaves **all 24 kernel functions untouched** (the 22 production block-quant kernels, plus the activation-only `Q8_1` / `Q8_K` that ship unit-tested but uncross-validated) and bounds monomorphisation to one small function per output type instead of 24 kernels × N types.

**It does not fit the other four families, and that is the whole reason for the split.** `f32_bits_to_bf16_bits` ([`src/remember/fp8.rs`](src/remember/fp8.rs)) is a shared *helper*, not a shared *writer*: `FP8`, `BnB`, `GPTQ`, and `AWQ` each call it from inside their own kernel body, with the `× 2` output-offset arithmetic woven through the loop nest (the `FP8` block path computes it at row, block, and remainder level). "Kernels untouched" is achievable for `GGUF` and impossible for those four, so they get their own tag with their own bullets. See [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path).

**Two things this unlocks beyond precision:**

1. **A strictly stronger correctness claim**, in sense 1 above: the cross-validation stops rounding gguf-py's `float32` down to `BF16` before comparing, so it tests the reference as the reference actually produces it.
2. **It de-risks Phase 8.** `NumPy` has native `float32` and `float16` but **no** `bfloat16`; the frozen `ml_dtypes` return contract exists solely to work around a limitation that an `F32`/`F16` output removes. A Python user who wants a plain `np.float32` array — i.e. most of them — would get one with no optional dependency. That payoff completes at [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path), since `remember` is the entry point the bindings expose; v0.7.3 delivers it for `convert` and establishes the trait the bindings will inherit.

- [x] **Dependency refresh + the two deliberate pins documented** — `cargo update` moved 52 packages to their latest semver-compatible versions, all transitive. `criterion` verified to stay major-5 (CodSpeed *walltime* fails to collect across a major mismatch) and `zip` held at v2 with v8 available, because it is the dev-only differential oracle the vendored `src/parse/zip.rs` is checked against; both rationales now sit in `Cargo.toml` beside the pins, since `cargo update` will keep reporting `zip` v8 forever (Phase 7.12 later removed `zip`, and its comment with it) — **commit**
- [x] **Rust Edition 2024** — `rust-version = "1.88"` already cleared the 1.85 floor, so the MSRV is unchanged. **One site changed meaning**: `src/parallel.rs`'s `handle.join()` was a `match` scrutinee whose temporary may carry a custom destructor, and 2024 drops it earlier (`tail_expr_drop_order`); binding it to a local pins the drop point under both editions, and the reordering was *checked* to be inert (no lock released, no message sent) rather than assumed. The rest is spelling: eight let-chain collapses now that they are stable, and `unsafe_op_in_unsafe_fn` made per-operation in the AVX2 experiment. Cargo's resolver moves to **v3** (MSRV-aware); it selected nothing new, so `Cargo.lock` is byte-identical across the flip. The rustfmt 2024 style edition lands as its **own** commit so the migration diff stays readable — **2 commits**
- [x] **The published crate drops the test corpus: 4.8 MiB → 0.60 MiB (8.0×)** — `tests/` joins `fuzz/` in `Cargo.toml`'s `exclude`. `tests/fixtures` alone was 6.33 MiB, 71 % of everything tracked and reachable from no consumer's build. The real motivation is not the download: the 10 MiB registry cap had begun to bound how wide the cross-validation goldens could be, which is backwards. A test corpus should be sized by the correctness claim it supports, the artefact by what consumers need. The corpus now ships via a **GitHub Release per tag** (the repo had none before), created by `publish.yml` *after* `cargo publish` succeeds, plus `scripts/verify-claims.{sh,ps1}` — **2 commits**
- [x] **`OutputElement` trait + generic `write_scratch`** — `Bf16Out` / `F32Out` / `F16Out`, replacing `write_scratch_to_bf16`; all 24 `GGUF` kernel functions untouched; `dequantize_gguf_to_bf16` / `dequantize_gguf_blocks_to_bf16` retained as thin `::<Bf16Out>` wrappers so nothing breaks — **commit**
- [x] **Generalise the fixed-width arithmetic the `GGUF` path hard-codes** — `validate_dequant_input`'s output length and 32-bit overflow guard are `n_elements × 2` and become `n_elements × E::BYTES`; both kernel runners size their block buffers from `E::BYTES` rather than a literal `QK × 2` — **commit**
- [x] **The streaming sink contract becomes dtype-dependent** — `dequantize_gguf_blocks_to_bf16` documents its sink as receiving 64 B per legacy block and 512 B per K-quant super-block, and those become `QK × E::BYTES`; public doc updated plus a test asserting the observed block length per output type, so a caller's `chunks_exact(2)` assumption fails loudly rather than silently truncating. *(Gap the original single-phase plan did not name.)* — **commit**
- [x] **Output dtype on the `convert` path, the parameter that does not exist yet** — `ConvertOptions::output_dtype` / `with_output_dtype` as a builder (matching `with_threads`), threaded through `read_gguf` / `read_hub` and both writers, replacing the hard-coded `Dtype::BF16` in [`src/convert.rs`](src/convert.rs) and [`src/cli.rs`](src/cli.rs); CLI `--out-dtype bf16|f32|f16` on `convert`, named that way because `convert --to` already means output *format*. Without this the new generic writer has **no caller**, since `TargetDtype` does not reach the `GGUF` path — **commit**
- [x] **Passthrough policy, stated rather than assumed** — `remember` and `convert` already emit mixed-dtype files, with dequantised tensors at `BF16` and passthrough tensors keeping their source dtype ([`src/model.rs`](src/model.rs)); decide and document that an `F32` request widens **dequantised tensors only** and leaves passthrough untouched, so nobody reads `--out-dtype f32` as "rewrite every tensor as `F32`" — **commit**
- [x] **~~`inspect`'s dequantised-size estimate made dtype-aware~~ — moved to [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path).** Found while implementing: [`src/inspect.rs`](src/inspect.rs) is `From<&SafetensorsHeader>` only and has **no `GGUF` path at all**, so the `num_elements × 2` estimate it carries governs the `remember` side. No `--out-dtype` can reach it under this phase's scope, and it becomes wrong only when 7.4 makes the `remember` output width variable — **re-scoped, not skipped**
- [x] **`F16` range policy plus tests, not just an accuracy number** — unlike `BF16`, `F16` does **not** share `f32`'s exponent range: `e8m0_to_fp32_half` spans `2⁻¹²⁸` to `2¹²⁷`, while `F16` saturates at 65504 and flushes to zero below roughly `2⁻²⁴`. Define and test the overflow / underflow behaviour (saturate, or refuse) before a real `MXFP4` or `IQ` file discovers it. `F16` is **not** uniformly the better 2-byte choice: it buys 3 significand bits and pays a far narrower exponent range — **commit**
- [x] **Cross-validation at `F32`, compared directly against `gguf-py` with no rounding step** — extend `tests/fixtures/gguf_reference/generate_gguf.py` to store `float32` goldens; it already asserts `f32.dtype == np.float32` before rounding, and the fixtures already carry the raw quantised bytes, so this needs no model re-download. **Budget for this failing, and do not treat it as a formality.** Every existing `GGUF` cross-validation rounds to `BF16` first and so discards 16 mantissa bits: no kernel's `f32` has ever been compared against the reference at full width. `Q4_K` and `Q6_K` were spot-checked during planning and associate identically to `gguf-py` (`(d·sc)·q`, and `d·sc·q - dmin·m`), but the remaining 22 of the 24 have not been audited (a different 22 from the production count above, which happens to coincide), and a stray float contraction on a `d·q - dm` line would be equally invisible today. Audit association order across all 24 as part of this step — **commit**
- [x] **`tests/peak_heap_gguf.rs`** — `dhat` peak-heap tests exist for `AWQ`, `GPTQ`, and `BnB` but **not** for `GGUF`, which is precisely the path whose output width is about to become variable; add one, parameterised over the output type, so the `# Memory` claims stay verified per dtype rather than per assumption — **commit**
- [x] **CodSpeed: guard the `BF16` path, record the `F32` cost** — the existing groups already guard the default path against a monomorphisation regression, and they do so precisely: `dequant_gguf_q4_k` drives `run_super_kernel` and `dequant_gguf_q8_0_ollama` drives `run_legacy_kernel`, the two call sites this phase makes generic, so **no new benchmark is needed for the regression guard**. What is missing is the cost curve for the new option: add an `F32` bench id inside `dequant_gguf_q4_k` (kernel level) and a sibling `convert_gguf_to_safetensors` id (end to end, where the doubled write meets the output stage Experiment 12 measured at ~60 % of wall clock). **No `F16` arm** — same width as `BF16`, so no bandwidth story, and its interesting properties (accuracy, exponent range) are tests rather than benchmarks. These arms **record rather than gate**, consistent with the capability-not-perf-claim framing below; the workflow runs `mode: walltime` on macro runners, so they report real memory-bandwidth cost instead of an instruction count that would hide it — **commit**
- [x] **Measure and record, but this is a capability, not a perf claim** — `F32` doubles output bytes on a path Experiment 12 showed is bandwidth-bound, so expect it to be **slower** than `BF16` and expect the Phase 7.2 threading ratios to shift. **That is not a blocker.** The [`CLAUDE.md`](CLAUDE.md) "no measured win → no commit" rule governs *perf-claim* commits; this phase claims **exactness**, not speed, and a correct-but-slower `F32` path is the point of it. Record the numbers in `docs/perf-experiments.md` as the honest cost of the new option, then optimise it as its own follow-up rather than gating the capability on it. Also verify binary-size growth from monomorphisation, and quantify `F16`'s accuracy gain (11-bit significand vs `BF16`'s 8) against the range cost measured above — **commit** — **PUSH + tag `v0.7.3`**

**Deliverable:** `anamnesis` v0.7.3 — the `GGUF` / `convert` output dtype is a caller-chosen parameter, and `F32` output drops anamnesis's own narrowing step so the result is the reference `f32` itself, validated against `gguf-py` with no rounding in between for the first time. — **PUSH + tag `v0.7.3`**

**Outcome (shipped as `v0.7.3`).** Every bullet above is done; the `inspect` one was re-scoped to [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path) with its reason recorded in place. Four results worth carrying forward:

1. **The `F32` cross-validation passed 22/22 on the first run**, exactly, with no tolerance. This phase's plan said to budget for it failing and not to treat it as a formality, so the null result is worth stating: all 22 production kernels already associate their arithmetic identically to `gguf-py`. Nothing needed fixing; what changed is that it is now *verified* rather than assumed, and that settles the association-order audit this phase asked for. The comparison was shown to have teeth rather than assumed to: **76.5 %** of the 1 441 792 reference values carry mantissa bits `BF16` cannot hold, and a one-bit mutation in a single golden fails exactly one element at 1 `ULP` while the `BF16` comparison stays green.
2. **Peak heap equals output exactly, at every width** (`0 B` of overhead, `dhat`, 45 M-element `Q4_K`), and the streaming entry point peaks at **`0 B`**. The `# Memory` claims are now confirmed literally rather than argued.
3. **`F32` costs 1.79× at the kernel and 1.54–1.61× end to end** against 2.00× of output bytes, so the cost is the doubled write and essentially nothing else. The Phase 7.2 threading ratio shifts 1.19× → 1.14× as a more bandwidth-bound path should; **do not quote Phase 7.2's ratios for `F32`**. The `BF16` default did not regress (`p = 0.41`, `p = 0.13`). See `docs/perf-experiments.md` Experiment 13.
4. **All three writers vectorise** (`Bf16Out` 8-wide AVX2, `F32Out` 8-wide stores, `F16Out` 4-wide `F16C`), which is the payoff for putting the loop on the trait rather than a per-element hook: three independent loops, three independent verdicts.

One correction to this phase's own text, for the next reader: "all 24 `GGUF` kernel functions untouched" is true of the kernel **bodies** (the bit manipulation, formulas and annotations are byte-identical) but not of their **signatures**, which thread `<E>` through. The economy the phase was built on holds; the wording overstated it slightly.

**New dependencies:** None (`half` already provides `f16`).

### Phase 7.4: Caller-Chosen Output Dtype (`remember` path)

**Goal:** Finish what [Phase 7.3](#phase-73-caller-chosen-output-dtype-gguf--convert-path) starts by extending the caller-chosen output dtype to `ParsedModel::remember`, which means filling in `TargetDtype::{F32, F16}` and making the four kernel families `remember` dispatches over (`FP8`, `GPTQ`, `AWQ`, `BnB`, spanning the seven quantised `QuantScheme` variants) generic over `OutputElement`. Ships as **`v0.7.4`**, still ahead of [Phase 8](#phase-8-python-bindings-pyo3), so the Python bindings freeze a settled dtype contract on **both** paths rather than a `BF16`-only one.

**Why this is the larger half.** Phase 7.3's cost is low because `GGUF` funnels all 24 of its kernel functions through one shared writer. These four families have no such funnel: each calls `f32_bits_to_bf16_bits` from inside its own hot loop, and each computes output offsets in units of 2 bytes at every level of its loop nest. Outside `GGUF` there are **five call sites of that helper, sitting inside eight distinct hot loops** (`FP8` reaches its through `e4m3_to_scaled_bf16` from four of them), so generalising means editing kernel bodies rather than a single helper. The `f32` values still exist and are still computed the same way, so the *idea* carries over unchanged; only the "one small function" economy does not.

- [x] **`TargetDtype::{F32, F16}` + the boundary dispatch** — the three `match target` sites in [`src/model.rs`](src/model.rs) (`remember_with_options`, the progress variant, and `remember_to_bytes`), plus the `FromStr` single `"bf16"` arm, its *"supported target dtypes: bf16"* error string, and the `Display` impl that [`src/cli.rs`](src/cli.rs)'s `derive_output_path` now depends on for its filename suffix — **commit**
- [x] **The four fused-narrowing families made generic over `OutputElement`** — `FP8` (`e4m3_to_scaled_bf16` and its four call sites, plus the row / block / remainder offset arithmetic), `BnB` (the `NF4`/`FP4` pass 2 and the `INT8` loop), `GPTQ`, and `AWQ`; existing `dequantize_*_to_bf16` entry points retained as `::<Bf16Out>` wrappers. **This is the bulk of the work across the 7.3 / 7.4 pair** — **commit**
- [x] **Output-side plumbing** — `build_views` hard-codes `safetensors::Dtype::BF16` for every dequantised tensor ([`src/model.rs`](src/model.rs)); CLI `--to f32` / `--to f16` on `remember`, which needs no new flag because `remember --to` already selects a dtype; plus the same passthrough policy Phase 7.3 documents for `convert`, applied and stated here — **commit**
- [x] **`# Memory` doc sections and `dhat` assertions made dtype-parameterised** — every one currently reads `2 × n_parameters` or, in code, `total_elements * 2`: three `# Memory` sections on `remember`, plus `tests/peak_heap_awq.rs`, `tests/peak_heap_gptq.rs`, and `tests/peak_heap_bnb_dq.rs` at two assertions each. [`src/lib.rs`](src/lib.rs) promises these are verified to the byte on the reference, so they have to be re-derived per output type, not merely reworded — **commit**
- [x] **Cross-validation at `F32` for all four families** — against the same Python references the `BF16` suites already use, with no rounding step in between; same caveat as Phase 7.3, in that rounding to `BF16` has been hiding 16 mantissa bits of any disagreement, so treat first-run failures as real findings rather than test bugs — **commit**
- [x] **CodSpeed: the guard is already in place, add one recording arm** — `benches/dequant.rs` already covers all four families (`FP8` per-tensor and fine-grained, `GPTQ`, `AWQ`, `BnB` `NF4` and `INT8`), so the `BF16` regression guard exists **before** these kernels are touched, which is the order that matters. Add a single sibling group `remember_f32_whole_model` in `benches/convert.rs` alongside the existing `remember_bf16_whole_model`, at the same 1-and-4-thread budgets. **Add rather than rename**: renaming the existing group would orphan its CodSpeed history, and that `BF16` series is exactly the baseline this phase must not regress. No `F16` arm, and these arms record rather than gate, per Phase 7.3 — **commit**
- [x] **`docs/python-interop.md` restated** — the frozen `BF16` return contract predates a caller-chosen dtype, and its argument (the binding must not silently widen `BF16` to `float32`) presupposes the choice rather than defending it. Restate it precisely: the binding still never widens, but the caller can now *ask* for `F32` or `F16` up front, which is what most `NumPy` users want and what removes the optional `ml_dtypes` dependency from the common path. This is the concrete Phase 8 de-risking the pair buys — **commit**
- [x] **Small adjacent fix, same surface** — `to_bf16_bytes` in [`src/convert.rs`](src/convert.rs) (the `bnb`-gated encode-side narrowing helper) **truncates** with `bits >> 16` while its own doc comment claims it matches the crate's `f32_bits_to_bf16_bits` convention, which rounds to nearest even; one of the two is wrong, so decide which and align them while the narrowing surface is already under the microscope — **commit**
- [x] **`inspect`'s dequantised-size estimate made dtype-aware** — *(moved here from [Phase 7.3](#phase-73-caller-chosen-output-dtype-gguf--convert-path) during implementation.)* [`src/inspect.rs`](src/inspect.rs) estimates output at `num_elements × 2` (and `byte_len × 4` for `BnB4`), and that figure feeds the [Phase 6.8](#phase-68-untrusted-input-resource-governance) inspect-before-parse policy gate. It belongs **here** rather than in 7.3 because `InspectInfo` is `From<&SafetensorsHeader>` only and has no `GGUF` path, so the estimate governs the `remember` side exclusively: it becomes wrong at the moment *this* phase makes that width variable, not before. Under-reporting by 2× in the one place whose entire job is telling a caller how big the result will be — **commit**
- [x] **Measure and record** — on the same capability-not-perf-claim footing as Phase 7.3: the `F32` and `F16` cost for each of the four families in `docs/perf-experiments.md`, plus the monomorphisation binary-size delta now that four kernel families rather than one writer are duplicated per output type. A slower `F32` path is expected and is not a blocker — **commit** — **PUSH + tag `v0.7.4`**

**Deliverable:** `anamnesis` v0.7.4 — the output dtype is a caller-chosen parameter on **every** path the crate exposes, `remember` included, and [Phase 8](#phase-8-python-bindings-pyo3) inherits a settled dtype contract where a Python caller asking for a plain `np.float32` array gets one with no optional dependency. — **PUSH + tag `v0.7.4`**

**Outcome (shipped as `v0.7.4`).** Every bullet above is done. Unlike Phase 7.3, whose `F32` cross-validation passed 22/22 on the first run, this phase's did **not**, and the failure was the most valuable thing in it. Six results worth carrying forward:

1. **The `F32` cross-validation found a real kernel defect, in `BnB` `INT8`.** anamnesis computed `w × (SCB / 127)`; `bitsandbytes` computes `(w × SCB) × (1/127)`. Same real number, same `BF16`, but **17610/65536 (26.9 %)** of elements differ by exactly 1 `ULP` at `F32`. Five releases of `BF16` cross-validation had reported 0 mismatches, because the divergence lives entirely in bits `BF16` discards. The constant is not the variable: `f32(7.874015718698502e-3)` and `f32(1.0/127.0)` are the same bits, now asserted at compile time. Fixed by matching the canonical association; **no `BF16` output byte changed**. This is the phase's headline, and it validates the plan's own instruction to budget for failure rather than treat the comparison as a formality.
2. **The other three families passed at `F32` on the first run** (`FP8` 7/7, `GPTQ` 4/4, `AWQ` 2/2, plus `BnB`'s six 4-bit fixtures). The comparison was shown to have teeth rather than assumed to: **38–98 %** of values across the fixtures carry mantissa bits `BF16` cannot hold, the low end being the `BnB` `FP4` pair whose 16-entry codebook lands on representable values more often.
3. **~~`MAX_OUTPUT_BYTES` widening~~ was not needed, and v0.7.3's prediction was wrong.** Phase 7.3 left a note in [`src/remember/output.rs`](src/remember/output.rs) expecting v0.7.4 to widen that `gguf`-gated constant once the four families went generic. It did not, and the gate is correct as it stands: these four families tile through an **`f32` scratch** and hand it to `OutputElement::write_scratch`, so their scratch is sized in `f32`s and never in output bytes. Only the `GGUF` runners build a byte tile up front, because their kernels write into a fixed `[f32; QK]` beside a materialised output buffer. `MAX_OUTPUT_BYTES` stays a `GGUF` concept, and the note now says so at the constant.
4. **`write_one` was designed, implemented, measured, and rejected on asm evidence.** A per-element trait hook would have been the obvious way to generalise a fused loop, but it de-vectorised `GPTQ` by **4.25×** and `FP8` by **1.46×** to scalar. `write_scratch` (a loop on the trait, not an element hook) is what ships, and the rejection is recorded at the trait so it is not re-proposed.
5. **The perf investigation surfaced a downstream bug worth more than the perf question.** Two benches disagreed by ~1.9× about whether the split was faster or slower; the tell was that the end-to-end path measured *faster per element* than a kernel it contains. Root cause: making `dequantize_*_to_bf16` an `#[inline]` generic wrapper let an external crate instantiate the generic locally, where four private helpers were opaque, so **any downstream caller was ~2.9× slower than v0.7.3**. Fixed by `#[inline]` on those helpers. Post-fix the split is a net win: `FP8` **2.2× faster** at the kernel and 1.8× whole-model, the other three paying an honest 1.06–1.15×. See `docs/perf-experiments.md` Experiments 14 and 15.
6. **A determinism test that had never entered the code it named.** `MIN_PARALLEL_BYTES` is 4 `MiB` of input and the `remember` determinism fixture was 32 bytes, so every thread-count assertion had been running the sequential path since Phase 7. The per-dtype test added here uses a fixture sized off the constant, and `remember_fixture_crosses_the_parallel_threshold` now asserts the gate is cleared rather than hoped for. `CONVENTIONS.md` § *Verify parallelism* point 5 made executable.

Two corrections to earlier text, for the next reader: the `VECTORIZED` annotation on `BnB4` pass 1 was malformed (it opened with neither `confirmed`, `scalar fallback`, nor `pending`, which is why the "resolve every pending" sweep never saw it) and its content still described the pre-v0.7.4 pass structure; and `GPTQ`'s pass-1 comment asserted the byte extraction was "hard to vectorize" when per-line disassembly shows it vectorises (4 × `vcvtdq2ps`, 4 × `vmovups`). `AWQ`'s otherwise-identical pass 1 genuinely does not, because its store index carries the `AWQ_ORDER` permutation. The two kernels are twins from pass 2 onward, not before it, and both sites now say so.

**New dependencies:** None (`half` already provides `f16`).

### Phase 7.5: PTH Reader-Generic Front Matter

**Goal:** Unblock `hf-fm` v0.11.4 (remote `.pth` inspect) with full
per-tensor-table parity, the same gap [Phase 7.1](#phase-71-gguf-reader-generic-full-front-matter)
closed for `GGUF` four phases earlier.

**Context.** `hf-fm`'s remote inspect renders a full per-tensor table
(name/shape/dtype) for every format it supports remotely — `NPZ` (v0.11.0),
safetensors (v0.11.1), and `GGUF` (v0.11.2, via Phase 7.1's `GgufFrontMatter`)
— sourced from an anamnesis reader-generic entry point that already returns
the complete tensor list. `.pth` is the one format still missing:
`inspect_pth_from_reader` ([Phase 4.10](#phase-410-reader-generic-pth-inspection))
is deliberately summary-only (tensor count, total bytes, distinct dtypes,
byte order), scoped as a cheap inspect-before-parse policy gate, not a
rendering source. `hf-fm`'s CLI dispatch already gates `.pth` to
`--cached`-only with an explicit "planned for v0.11.4" error message, and
its `inspect_pth_cached` function already contains the
`Vec<PthTensorInfo> → Vec<TensorInfo>` mapping loop the remote path will
reuse verbatim — the gap is entirely on the anamnesis side. Surfaced in
`docs/dogfooding-feedbacks/pth-front-matter-for-hf-fm-remote-inspect.md` (internal, not tracked in the repo)
while scoping `hf-fm`'s v0.11.4 roadmap line — written, and reviewed
line-by-line against the source tree, the same way [Phase 7.1](#phase-71-gguf-reader-generic-full-front-matter)'s
own dogfooding ask was.

**The full per-tensor data already exists and is thrown away.**
`inspect_pth_from_reader`'s current shape: `read_pth_archive_for_inspect`
(I/O — opens the ZIP, locates `data.pkl` / `byteorder`, enforces
`MAX_PKL_SIZE`) → `interpret_pickle_to_meta` (pickle VM, returns the
**full** `Vec<TensorMeta>` — name, shape, dtype, storage key/offset,
strides, for every tensor) → `build_pth_inspect_info` reduces that full
list down to four aggregate fields **and discards the per-tensor detail**
one call before returning. `PthTensorInfo` (name, shape, dtype, byte_len)
— the exact shape a caller like `hf-fm` needs — already exists as
`ParsedPth::tensor_info()`'s return type for the mmap-backed path; this
phase makes the same shape reachable from the reader-generic path.

- [x] **`PthFrontMatter`** (`tensors: Vec<PthTensorInfo>`, `big_endian: bool`)
  — the reader-generic counterpart to what `ParsedPth::tensor_info()`
  exposes for the mmap-backed path.
- [x] **`parse_pth_front_matter_from_reader<R: Read + Seek>`** /
  **`_with_limits`** — new public entry points. `read_pth_archive_for_inspect`
  grows a `limits: &ParseLimits` parameter, threaded to both the
  central-directory walk and `enforce_pkl_size_cap` (replacing the two
  hard-coded `ParseLimits::unbounded()` / `::default()` calls —
  behaviourally identical today since `ParseLimits::default() ==
  ParseLimits::unbounded()`, but the caller's tightened budget now reaches
  both checks for the new `_with_limits` entry point). A new private core,
  `read_pth_meta`, composes `read_pth_archive_for_inspect` +
  `interpret_pickle_to_meta` so both `inspect_pth_from_reader` and the new
  front-matter function share it by construction — mirroring
  `interpret_pickle_to_meta`'s own "shared by construction" rationale.
  `inspect_pth_from_reader` becomes a thin wrapper over the same core,
  matching the direction [Phase 7.1](#phase-71-gguf-reader-generic-full-front-matter)
  set for `GGUF`: summary delegates to the shared core rather than
  computing full detail and discarding it, while still calling the
  **unchanged** `build_pth_inspect_info(&meta, big_endian)` so its output
  stays provably byte-for-byte identical to today.
- [x] **`PthFrontMatter::inspect()`** — reduces to the aggregate
  `PthInspectInfo`, via a small dedicated reduction
  (`build_front_matter_inspect_info`, sourced from each `PthTensorInfo`'s
  precomputed `byte_len`) kept **separate** from the existing
  `build_pth_inspect_info(&[TensorMeta], ...)`. Not unified into one shared
  helper: `ParsedPth` deliberately keeps only the lean `TensorMeta` on the
  struct and builds the heavier `PthTensorInfo` (which clones every tensor
  name and shape) only on demand via `tensor_info()` — unlike `GGUF`, where
  `ParsedGguf` already stores `Vec<GgufTensorInfo>` eagerly, so
  `GgufFrontMatter::inspect()` and `ParsedGguf::inspect()` share
  `build_inspect_info` for free. Forcing `PthInspectInfo`'s existing two
  callers (`ParsedPth::inspect()`, `inspect_pth_from_reader`) through the
  heavier type would regress the summary-only mmap path's allocation
  profile for no benefit; two small, independently-obviously-correct
  reductions cost less than that regression.
- [x] 5 new unit tests in `src/parse/pth.rs` mirroring
  [Phase 7.1](#phase-71-gguf-reader-generic-full-front-matter)'s
  `front_matter_from_reader_*` set (empty dict, byteorder honoured,
  parse-error propagation, `DEFLATE` `data.pkl`, `PthFrontMatter::inspect()`
  tying to `inspect_pth_from_reader`), plus a
  `substrate_equivalence_front_matter_algzoo_fixtures` integration test in
  `tests/cross_validation_pth.rs` — sibling to the existing Phase 4.10
  `substrate_equivalence_algzoo_fixtures` test, but comparing
  `parse_pth_front_matter_from_reader(...).tensors` against
  `parse_pth(path).tensor_info()` field-by-field on all three real
  `AlgZoo` fixtures, so the populated-tensor case is exercised against real
  pickle data rather than only the hand-built empty-dict fixtures the
  in-module tests use. `tests/no_panic.rs`'s `pth_entry_points_never_panic`
  battery extended to both new entry points too (mirroring 0.7.1's own
  panic-freedom-coverage bullet for `GGUF`'s front matter).
- [x] `fuzz/fuzz_targets/fuzz_pth_front_matter.rs` + `fuzz/Cargo.toml`
  entry, mirroring `fuzz_gguf_front_matter.rs`. Exercises no new parsing
  logic (same pickle VM, same caps) — one more sibling target over the
  existing PTH fuzz corpus strategy (`fuzz_pth.rs`, `fuzz_pth_bytes.rs`,
  `fuzz_pth_limits.rs`, `fuzz_pth_parse.rs`).
- [x] `bench_pth_front_matter` in `benches/parsing.rs`, alongside the
  existing `bench_pth_inspect`, mirroring `bench_gguf_front_matter` next to
  `bench_gguf_inspect`. Reuses `build_pth_fixture()`'s existing
  `algzoo_rnn_small.pth`-based fixture (3 tensors, 555 bytes) — flagged in
  the dogfooding ask as reporting per-call latency dominated by fixed
  overhead rather than tensor-count throughput, unlike its `NPZ` /
  safetensors / `GGUF` siblings which scale a synthetic fixture to
  `N_TENSORS = 128`; not fixed here, since scaling it needs a from-scratch
  pickle encoder that is out of scope for this phase.
- [x] `src/lib.rs` — new items added to the `#[cfg(feature = "pth")] pub
  use` block and the crate-level doc's format-by-format list and
  reader-generic example, following the `GgufFrontMatter` precedent.
- [x] `CHANGELOG.md` — `[Unreleased]` → `Added` entry — **commit** —
  **PUSH + tag `v0.7.5`**
- [x] **At tag time:** add a `v0.7.5` entry to
  [`docs/validation.md`](docs/validation.md)'s Robustness hardening
  timeline, documenting the `build_pth_tensor_info` overflow-consistency
  fix found by the post-implementation `/code-review high` pass (see
  Outcome below) — that section's convention only documents already-tagged
  releases, so it's deliberately left off the checklist above and noted
  here instead of added now. `docs/rust-ecosystem-comparison.md` does
  **not** need a v0.7.5 entry: it's a dated competitor-landscape survey
  refreshed on its own cadence, and the direct GGUF precedent
  (`GgufFrontMatter`, v0.7.1) never appears in it either — checked, not
  assumed.

**Deliverable:** `anamnesis` v0.7.5 — reader-generic full `.pth` front
matter, closing the parity gap `inspect_pth_from_reader` left open, and
unblocking `hf-fm` v0.11.4's remote `.pth` inspect. — **PUSH + tag `v0.7.5`**

**Outcome (shipped as `v0.7.5`).** Every bullet above is done and
the full pre-commit gauntlet is green (`cargo build --features cli`,
`cargo fmt`, `cargo clippy --all-targets --all-features -- -D warnings`,
`cargo test --all-features` — 516 lib tests + all integration suites incl.
the new `substrate_equivalence_front_matter_algzoo_fixtures`, plus doctests,
all passing; `cargo doc --all-features` and `--features pth` alone both
clean under `RUSTDOCFLAGS="-D warnings"`). The byte-for-byte-identical-output
design for `inspect_pth_from_reader` (proved via `ParseLimits::default() ==
ParseLimits::unbounded()`, not merely assumed) held on the first try, and the
existing 90 `pth` unit tests plus 3 `AlgZoo` cross-validation fixtures all
stayed green throughout the refactor.

A follow-up consistency pass (`/code-review high` on the working-tree diff)
did surface one real bug, since fixed: `build_pth_tensor_info` (extracted
verbatim from the pre-existing `ParsedPth::tensor_info()`, unmodified in
this phase's first pass) short-circuited its element-count fold on the
first overflowing shape dimension via `try_fold` + `checked_mul`, so a
shape with a trailing **zero** dimension after an earlier overflow (e.g.
`[2^33, 2^33, 0]` — mathematically zero elements) reported `byte_len:
usize::MAX` instead of `0`. `build_pth_inspect_info` already folded every
dimension with `saturating_mul` and got this right, so wiring the two
together via `PthFrontMatter::inspect()` exposed a pre-existing latent
inconsistency in `ParsedPth::tensor_info()` that predates this phase: the
two "equivalent" reader-generic entry points could report `total_bytes`
differing by roughly `u64::MAX` on the same adversarial file. Fixed by
giving `build_pth_tensor_info` the same never-short-circuiting fold, with a
new regression test
(`front_matter_total_bytes_matches_inspect_on_overflowing_shape`) and a
`CHANGELOG.md` `### Fixed` entry. A second, smaller finding — a stale
`src/parse/zip.rs` doc comment claiming "the inspect paths pass
`ParseLimits::unbounded`", made inaccurate by the new bounded front-matter
path — was also corrected. Shipped as **v0.7.5** on
2026-08-18 (`31cb17e`), tagged and pushed.

**New dependencies:** None.

### Phase 7.6: API parity before the bindings

**Goal:** Give every verb the crate exposes **one shape across all four formats**, before [Phase 8](#phase-8-python-bindings-pyo3) freezes those shapes into a PyPI signature. Ships as **`v0.7.6`**, the last *API-shaping* tag of the 0.7 line ([Phase 7.7](#phase-77-settle-each-suppressed-site-on-its-own-measurement) follows it with kernel-internal work that changes no signature). Nothing here is a new capability: every item is an asymmetry the API grew while each format was added one phase at a time, plus one measured defect that ships today.

**Provenance.** Audited 2026-08-20 against `main` @ `31cb17e` (v0.7.5, tagged and pushed). This phase is the **complement** of `docs/EXTERNAL AUDIT/2026-08-17 AMN v0-7-4 PHASE-8-READINESS AUDIT AC OPUS.md` (private, not tracked in the repo), not a re-run of it. That audit checked the **hardening** prerequisites row by row (panic discipline, the `ParseLimits` choke point, pickle-VM governance, the error taxonomy, `Send + Sync`) and found them green; its single finding, F-1, is fixed in `0d84b7b`. What it did not examine is the axis this phase covers: **the shape of the public API itself** — which verbs exist for which formats, which types the crate hands back, and which of those can still grow a field. Re-verified green at the same commit before this phase was written: `cargo test --all-features` (exit 0), tag `v0.7.5` present on `origin`, and [Experiment 12](docs/perf-experiments.md)'s CI-contradicted threading figure now qualified.

**Why its own tag rather than a Phase 8 step.** Phase 8's own text argues the case: *"PyPI punishes signature churn far more than crates.io does"*, and its encode-surface bullet rejects option (a) precisely because it would mean **inventing Rust API under Python deadline pressure**. Every item below is Rust API. Doing them inside Phase 8 reproduces the failure mode that bullet was written to avoid, and it makes the first PyPI signature a transcription of four different per-format conventions. One phase, one tag, and Phase 8 then starts on Step 0 (the pitch) against a settled surface.

**Items 1–5 either ship broken today or become permanent the moment a wheel is published. Items 6–10 are cheaper and reversible, but every one of them is a first-contact experience for a `pip install` audience.**

- [x] **1. `GGUF` `remember` exists only inside the CLI, and it is measurably slower than the library path that produces the same bytes.** [`src/cli.rs`](src/cli.rs) `run_remember_gguf` (lines 634–754, **121 lines**) re-implements shape reversal, dtype mapping, dequant dispatch, `TensorView` assembly and `serialize_to_file`. [`src/convert.rs`](src/convert.rs) `read_gguf_as` (lines 834–912) does the same work **threaded** through `parallel::map_indexed`, generic over `OutputElement`, and under caller `ParseLimits`. The CLI copy is sequential and **never receives `--threads`**: the dispatch in `run_remember` calls `run_remember_gguf(path, output, target)` with no threads parameter, so `amn remember model.gguf --threads 8` is silently ignored. Measured on the audit machine, release build (`cargo build --release --features cli,gguf`, no `target-cpu=native`), wall clock via `Measure-Command`, same input and same output for both verbs:

  | Fixture | `amn remember --to bf16` | `amn convert --to safetensors --out-dtype bf16` | Ratio |
  |---|---|---|---|
  | `SmolLM2-135M-Instruct-Q6_K.gguf` (132 MiB), best of 3 | **237 ms** (237 / 245 / 314) | **171 ms** (171 / 176 / 199) | **1.39×** |
  | `Qwen2.5-1.5B-Instruct-IQ2_M.gguf` (574 MiB), best of 2 | **6032 ms** (6032 / 6201) | **2562 ms** (2562 / 2642) | **2.35×** |

  The two outputs are **`SHA-256` identical** (269 125 560 bytes for the SmolLM2 pair), which is what makes this a duplication rather than a difference: one operation, two implementations, and the flagship verb dispatches to the slower one. *Method caveat, stated so the fix commit does not inherit it:* the table is best-of-3 / best-of-2 wall clock taken to size the defect, **not** the best-of-5 `target-cpu=native` median [`CLAUDE.md`](CLAUDE.md) requires of a perf-claim commit; the fix ships under that rule with its own before/after numbers. **The Phase 8 consequence is sharper than the speed:** there is no library entry point for a `GGUF` `remember()` binding to call, so the binding would be the *third* implementation of this loop. Fix by moving the operation into the library (`ParsedGguf::remember` / `remember_with_options`, the `ParsedModel::remember` spelling) and routing the CLI at it, with an equivalence test pinning the byte-identical result above. **Peak heap is not part of the charge, and the phrasing matters**: this path collects a `Vec<(String, Vec<u8>, Vec<usize>, Dtype)>` over every tensor because `serialize_to_file` needs all views alive at once, but so does `ParsedModel::remember` (its own `# Memory` section puts the dequantised set at `O(target.byte_size() × n_parameters)`, streaming only the *write*), and so does `convert`'s hub. All three are whole-model resident, so routing the CLI at the library changes speed and thread control, not memory. Bounding that is [Phase 10](#phase-10-streaming-output)'s job, and this item only forbids doc comments that imply it is already done — **commit**
- [x] **2. A dequantised-size estimate exists for exactly one format, and `inspect` has no common shape across the four.** [`src/inspect.rs`](src/inspect.rs) `InspectInfo` (line 77) carries a dtype-aware `dequantized_size` **and** the `output_dtype` it assumed. Its three siblings carry neither, and share no trait: `GgufInspectInfo` ([`src/parse/gguf.rs`](src/parse/gguf.rs) line 952: `version`, `architecture`, `tensor_count`, `total_bytes`, `unknown_size_tensors`, `dtypes`, `alignment`), `PthInspectInfo` ([`src/parse/pth.rs`](src/parse/pth.rs) line 619: `tensor_count`, `total_bytes`, `dtypes`, `big_endian`), and `NpzInspectInfo` ([`src/parse/npz.rs`](src/parse/npz.rs) line 627: `tensors`, `total_bytes`, `dtypes`). **`GGUF` is where the omission bites hardest**, because it is the only format whose on-disk size does not predict its dequantised size: the ratio is per-kernel, so a `Q2_K` tensor and a `Q6_K` tensor of equal length expand by different multiples. That is precisely the number the [Phase 6.8](#phase-68-untrusted-input-resource-governance) inspect-before-parse gate exists to check, and the one a caller cannot derive. Phase 8 promises a binding where *"`inspect()` takes the **output dtype** and returns the estimate for *that* width"* and where a figure *"can never be read without its width"*; today that holds for one format in four, and Python needs a single return type. Two consequences in the same place, both fixed here: **(a)** `amn inspect` takes no dtype flag ([`src/cli.rs`](src/cli.rs) line 39, `Inspect { path }`), so the CLI's own gate is pinned to the `BF16` assumption, which is the identical bug class v0.7.4 fixed for `remember` and did not carry across, while the subcommand's help text already advertises *"size estimates"*; **(b)** [`docs/tutorials/inspect-before-you-parse.md`](docs/tutorials/inspect-before-you-parse.md) line 69 promises the reader a size *"both on disk and what it will become if you dequantize"*, then illustrates it with a `GGUF` for which only the on-disk figure exists. Decide the unified shape (a shared trait, or one `InspectInfo` with a format-tagged variant) here rather than letting the binding decide it by accident — **commit**
- [x] **3. `NPZ` has no in-memory or reader-based parse.** safetensors, `.pth` and `GGUF` each expose `parse_X_bytes`, `parse_X_from_reader`, and a `_with_limits` variant of both. `NPZ` exposes `parse_npz(path)` and `parse_npz_with_limits(path, limits)`, and nothing else. So [Phase 6.13](#phase-613-python-readiness-hardening)'s copy-based untrusted-input contract has **no `NPZ` instance**, and Phase 8's hardening step, *"route the binding's untrusted entry through 6.13's copy-based `parse_*_from_reader`"*, cannot be honoured for the format named in its **first** binding bullet (`parse_npz()`). The gap is ergonomic as well as architectural: a Python caller holds bytes (`io.BytesIO`, an HTTP response, a `datasets` blob) far more often than a path, and today has to write a temp file. Add `parse_npz_bytes` / `parse_npz_from_reader` plus their `_with_limits` forms, mirroring [`src/model.rs`](src/model.rs) lines 276–351; the machinery exists already, since `inspect_npz_from_reader` proves the container reader is reader-generic. **The same hole on the other verb, decided here rather than in glue:** `convert` is `Path` → `Path` only ([`src/convert.rs`](src/convert.rs) line 571), while the bytes-out family exists piecemeal elsewhere (`remember_to_bytes`, `pth_to_safetensors_bytes`, `npz_to_safetensors_bytes`, `write_bnb_nf4_safetensors_bytes`, `write_gguf_to_writer`). Either give `convert` an in-memory form or state on the record that conversion is a file-to-file operation, because a notebook caller will ask — **commit**
- [x] **4. The report structs the crate hands back are not `#[non_exhaustive]`, so item 2 cannot be fixed additively.** Inventory at `31cb17e`: **all 11 public enums** carry the attribute (`AnamnesisError`, `Dtype`, `QuantScheme`, `TensorRole`, `TargetDtype`, `ConvertTarget`, `GgufType`, `GgufMetadataValue`, `GgufMetadataArray`, `NpzDtype`, `PthDtype`), and so do the six option / stat types (`ParseLimits`, `InspectOptions`, `InspectInfo`, `RememberOptions`, `ConvertOptions`, `ConvertStats`). **28 public structs do not**; **22 of those have all-public fields**; and **20 of those 22 are values the crate returns**: `TensorEntry`, `SafetensorsHeader`, `GptqConfig`, `AwqConfig`, `BnbConfig`, `GptqCompanions`, `AwqCompanions`, `Bnb4Companions`, `GgufTensorInfo`, `GgufTensor`, `GgufInspectInfo`, `GgufFrontMatter`, `NpzTensor`, `NpzTensorInfo`, `NpzInspectInfo`, `PthTensor`, `PthTensorInfo`, `PthInspectInfo`, `PthFrontMatter`, `BnbNf4WriteStats`. `InspectInfo` was marked at v0.7.4 with the comment *"`#[non_exhaustive]` since v0.7.4: the Python bindings freeze this shape in Phase 8, and a struct whose fields are all `pub` cannot otherwise gain one without a breaking change"*: the reasoning is exactly this item's, and it was applied to exactly one struct. Adding `dequantized_size` to `GgufInspectInfo` (item 2) is a breaking change unless the attribute lands first, so **this item gates that one**. **Two exclusions, deliberately.** `BnbWriteInput` and `GgufWriteTensor` are *caller-constructed inputs*, where `#[non_exhaustive]` would break the callers who have to build them: leave them, or give them constructors first. `ParsedModel` (one private field) and `ParsedGguf` / `ParsedPth` (all fields private) are already unconstructible from outside, so the attribute would only forbid exhaustive destructuring; low value, but decide it explicitly rather than by omission — **commit**
- [x] **5. Nothing in the API can be cancelled, and `convert` cannot even report progress.** The progress hook is `F: FnMut()` returning `()` ([`src/model.rs`](src/model.rs) lines 750 and 783): it can count tensors and cannot say *stop*. `convert()` has no hook at all. Phase 8's hardening step commits to **releasing the GIL** during large `parse` / `remember` / `convert`, and a released GIL means `KeyboardInterrupt` is not delivered until Rust returns, so a notebook user cannot `Ctrl-C` a multi-minute conversion and a web worker cannot honour a request timeout. Neither the roadmap nor the external audit raises this. It is Rust API, and the callback shape is already public, so settle it here: give the callback a return type that can request cancellation (`ControlFlow`, or `crate::Result<()>` so the reason surfaces as an ordinary `Err`), and give `convert` the same hook. Cancellation must not leave a half-written output file behind silently: decide and document whether the partial file is removed or left to the caller — **commit**
- [x] **6. Format detection is `pub(crate)`, and `parse()` means something different in the library than on the command line.** `Format` and `detect_format` live at [`src/convert.rs`](src/convert.rs) lines 294 and 351, both `pub(crate)`. A polymorphic Python `inspect(path)` or `parse(path)`, which is what `amn` already offers and what a Python caller will assume, has nothing to call, so the binding would re-sniff by extension inside PyO3 glue. Promote both, or expose a `detect_format` returning a public enum. **The naming trap is the sharper half:** `anamnesis::parse()` is **safetensors-only** while `amn parse` dispatches over four formats ([`src/cli.rs`](src/cli.rs) line 241, `run_parse`). Binding `parse()` to the Rust function would give Python a function that rejects three of the four supported formats under the crate's most obvious name, permanently. Decide the Python spelling here, in Rust, and record it — **commit**
- [x] **7. No `inspect` entry point accepts `ParseLimits`, while the README calls the recommended one "bounded".** All three summary readers are limit-free by identical design comment: `inspect_npz_from_reader` ([`src/parse/npz.rs`](src/parse/npz.rs) line 773, passing `ParseLimits::unbounded()` at line 778), `inspect_gguf_from_reader` ([`src/parse/gguf.rs`](src/parse/gguf.rs) line 2308), and `inspect_pth_from_reader` ([`src/parse/pth.rs`](src/parse/pth.rs) line 2644). The **decision** is defensible: report the totals, let the host apply its own policy, then parse under limits. The **wording** is not. [`README.md`](README.md) lines 129–132 present exactly this call as *"Inspect cheaply: header-only, **bounded**"* inside the flagship untrusted-input recipe. It is bounded only by the permanent floors, and for `NPZ` that floor is `ZIP_MAX_ENTRIES = 1 << 20` ([`src/parse/zip.rs`](src/parse/zip.rs) line 103), so a hostile archive can force a million-entry central-directory walk, a per-entry `NPY` header read bounded only by `NPY_MAX_HEADER_BYTES = 1 << 20` ([`src/parse/npz.rs`](src/parse/npz.rs) line 48), and a `Vec<NpzTensorInfo>` the caller cannot cap, on the call the documentation tells a multi-tenant host to make **first**. That inverts [Phase 6.8](#phase-68-untrusted-input-resource-governance)'s own thesis, which is that a caller can always tighten. `GGUF` and `.pth` at least have a bounded alternative in `parse_*_front_matter_from_reader_with_limits`; `NPZ` has none. Either add `_with_limits` variants to the three inspects (preferred: it is the same one-parameter change [Phase 7.5](#phase-75-pth-reader-generic-front-matter) already made to `read_pth_archive_for_inspect`), or correct the README's word and name the floors that do apply. Phase 8's *"surface `ParseLimits` to Python callers"* needs the first answer — **commit**
- [x] **8. `NPZ` rejects Fortran-order arrays, which `NumPy` itself writes.** [`src/parse/npz.rs`](src/parse/npz.rs) lines 804 and 944 return `Unsupported` when the `NPY` header says `fortran_order: True`. `np.savez("w.npz", w=x.T)` writes exactly that, because a transposed 2-D view is `F`-contiguous and `numpy.lib.format` records the order it finds. Harmless while the audience was Rust consumers of `C`-order SAE archives; a first-contact failure for a `pip install anamnesis-quant` user on a file `NumPy` wrote unprompted. Support it (a read-time transposition for rank 2, with an explicit `Unsupported` for higher ranks if the general case is not worth it yet) or decide against it on the record, but decide before the wheel rather than after the first issue — **commit**
- [x] **9. `amn remember file.npz` errors on an operation the library performs.** [`src/cli.rs`](src/cli.rs) line 459 rejects `NPZ` with *"NPZ tensors are already full-precision; no dequantization or conversion needed"*, while `npz_to_safetensors` is exported and `amn convert file.npz --to safetensors` does the conversion. The `.pth` arm of the same `match` resolves the identical tension the opposite way, accepting the dtype as vacuous because refusing it would be *"hostile"*. A Python `remember()` has to pick one of these behaviours for all formats: pick it here, and make the CLI and the library agree — **commit**
- [x] **10. Doc rot that reaches users.** Phase 7.5 shipped as PTH reader-generic front matter, but **15 occurrences across 8 source files** ([`src/cli.rs`](src/cli.rs), [`src/lib.rs`](src/lib.rs), [`src/parse/mod.rs`](src/parse/mod.rs), [`src/parse/gguf_write.rs`](src/parse/gguf_write.rs), [`src/parse/pth.rs`](src/parse/pth.rs), [`src/lethe/mod.rs`](src/lethe/mod.rs), [`src/lethe/bnb.rs`](src/lethe/bnb.rs), [`src/lethe/round_trip.rs`](src/lethe/round_trip.rs)) still say `Phase 7.5` where they mean the encode-kernel completion that is now [Phase 8.5](#phase-85-lethe-encode-completion), as do 3 files under `docs/`. The crate contradicts itself in user-facing text: `src/cli.rs` line 79 tells `--help` readers that quantised `GGUF` emit is *"deferred to Phase 7.5"* while [`src/convert.rs`](src/convert.rs) lines 66 and 88 say Phase 8.5, and one `gguf_write` error string ships `"requires Phase 7.5 encoders"` to end users (asserted on by its own test, so the test moves with it). All of it renders on docs.rs. Also add the `## [Unreleased]` section [`CHANGELOG.md`](CHANGELOG.md) currently lacks: it is the external audit's standing observation, and release-checklist step 3 has nothing to rename without it. *(Two stale lines in this file were corrected when this phase was written rather than deferred into it: the status header's "pending release as v0.7.5", and Phase 7.5's tail claiming its changes sit uncommitted.)* — **commit** — **PUSH + tag `v0.7.6`**

**Outcome (shipped as `v0.7.6`, 2026-08-21).** All ten items are done, in eight
commits on `phase-7.6`. Eight results worth carrying forward:

1. **The measured gap was smaller than the audit's figure, and that is the
   point of re-measuring.** Item 1 shipped at **1.24×** (`SmolLM2-135M-Q6_K`,
   241 → 194 ms) and **2.23×** (`Qwen2.5-1.5B-IQ2_M`, 5854 → 2631 ms), medians
   of 5 with `target-cpu=native`, against the audit's best-of-3 default-build
   1.39× / 2.35×. Output is `SHA-256`-identical before and after on both, so
   this is the same computation on more threads. Recorded as Experiment 16.
2. **Items 2 and 7 turned out to be one API decision and shipped as one
   commit.** A dtype-aware estimate and a caller `ParseLimits` are two knobs on
   the same call; giving each its own entry point would have meant a 2×2
   explosion across four formats. `InspectOptions` carries both, and there is
   one `_with_options` per inspect. The cost is that `InspectOptions` is no
   longer `Copy` (it holds a `ParseLimits`, which is `Clone`-not-`Copy` by
   design) and the family takes `&InspectOptions`; callers add one `&`.
3. **The `GGUF` estimate is exact, not approximate.** It is asserted equal to
   the tensor-data byte count `remember` then writes, at all three widths —
   which is the bar for a figure a host gates on, and a stronger claim than the
   phase asked for.
4. **`#![deny(warnings)]` caught a silent-orientation bug in item 8.** The first
   Fortran-order version called `to_c_order` unconditionally; the build failed
   with *"field `fortran_order` is never read"*, which is precisely a
   transposition applied to every C-order array in the world: plausible numbers
   in the wrong places, not a crash. The lint floor earned its keep.
5. **Per-axis builds caught three feature-gate slips the union build could
   not.** A `#[cfg(feature = "pth")]` that migrated onto the wrong function
   while a neighbour was inserted; `SliceSource` / `strip_archive_prefix` gated
   `pth`-only when the shared detector needs them under `npz`; and
   `write_safetensors_bytes` dead under `--no-default-features`. Same discipline
   the MSRV job exists for, applied to features.
6. **The rustdoc feature-combo sweep caught four broken intra-doc links** that
   `--all-features` alone could not see, including one genuinely ambiguous
   `[`parse`]` (both a function and a module) now spelled `fn@crate::parse`.
7. **Two items were resolved by deciding rather than coding, and both are
   recorded in the source.** The `parse()` naming asymmetry is documented on
   `Format` rather than fixed, because renaming the library function would break
   every consumer for a cosmetic gain. And `convert`'s in-memory form *was*
   built (item 3's second half) once the `NPZ` byte parsers made all four
   readers byte-capable — the earlier "record it as file-to-file" option became
   unnecessary.

8. **A consistency pass over the phase's own diff found two real defects**, not
   just tidiness, which is the argument for running one at all. Cancellation was
   not observed when the work list was **empty** — an unquantised safetensors
   model has no quantised entries, so `remember` on one dispatched over nothing
   and a cancelled run wrote its file anyway, contradicting the unconditional
   guarantee `CancelToken` documents. And `detect_format_from_bytes` walked a
   `ZIP` central directory unbounded, *including from inside `convert_bytes`
   where the caller's limits were in scope* — the same inversion item 7 had just
   removed from the summary `inspect` calls, reintroduced on a new entry point in
   the same release. Both are fixed and pinned. The other five findings were a
   duplicated width dispatch this phase introduced, an under-counted `# Memory`
   note, three intra-doc links to functions the phase deleted (invisible to the
   rustdoc sweep because they sit on `pub(crate)` items), an over-stated
   exactness claim, and one ASCII arrow.

**Deviations from the plan, stated plainly:** items 2 and 7 share a commit
(point 2 above); the inspect entry points are spelled `_with_options` rather
than `_with_limits`, because one options object carries both knobs; and
`convert_bytes` shipped rather than being deferred, which the plan left open.
Nothing was dropped.

**Deliverable:** `anamnesis` v0.7.6 — every verb has one shape across all four formats: `remember` is a library operation for `GGUF` as it already is for safetensors and `.pth`, `parse` accepts bytes and readers for `NPZ` as it already does elsewhere, `inspect` answers *"how big at the width I intend"* for every format rather than for one, the types the crate returns can grow a field without a breaking change, and a long-running call can be cancelled. [Phase 8](#phase-8-python-bindings-pyo3) then writes bindings over a settled surface instead of deciding Rust API inside PyO3 glue. — **PUSHED + tagged `v0.7.6`**

**Explicitly out of scope for v0.7.6:**

- **Per-tensor streaming output.** Item 1 rewrites the path that would benefit most and item 5 adds a hook to the same long-running calls, but neither bounds peak heap: `convert`'s hub, `ParsedModel::remember`'s dequantised set, and the `GGUF` `remember` loop are all whole-model resident. Streaming stays [Phase 10](#phase-10-streaming-output); this phase only forbids doc comments that imply otherwise.
- **The encode surface (`forget()` / `TargetKernel`).** [Phase 8](#phase-8-python-bindings-pyo3)'s second bullet already owns that decision, and its recommended option (c) needs nothing from this phase.
- **Zero-copy `NumPy` arrays.** Deferred by [`docs/python-interop.md`](docs/python-interop.md), and unchanged by anything here.

**New dependencies:** None.

### Phase 7.7: Settle each suppressed site on its own measurement

**Goal:** Retire the `clippy::chunks_exact_to_as_chunks` question by **measuring every suppressed site and letting each number decide**, rather than by migrating them on a shared theory. Ships as **`v0.7.7`**. It was planned to close the 0.7 line; [Phase 7.8](#phase-78-close-out-audit-duplication-and-leftovers)'s close-out audit, `v0.7.8`, does.

**This phase was re-scoped mid-flight, and the reason is the most useful thing in it.** It began as "finish the migration across the five remaining sites, on the mechanism the `GPTQ` spike proved". Item 1 was placed first as a deliberate falsification gate, on the reasoning that `AWQ` is `GPTQ`'s structural twin and should reproduce its result. **It did not.** `GPTQ` gained `9.87 %` from the change; `AWQ` lost about `45 %` from the identical change. The premise was 1 for 2, with the failure larger than the success, so the phase stopped predicting and started measuring.

| | `GPTQ` (item 0) | `AWQ` (item 1) |
|---|---|---|
| Source change | four-stream migration | four-stream migration |
| `BF16`, x86-64 paired | *(not measured; predates the harness)* | **+48.8 / +49.7 / +43.1 %** |
| `BF16`, aarch64 walltime | **-9.87 %** | **+30.6 %** |
| aarch64 instruction count | fell | **fell** |
| Verdict | kept | **suppression kept** |

**Three instrument failures had to be fixed before any of that could be seen**, and each was found by the item it blocked:

1. **The benchmarks could only see `BF16`.** Every dequant group called a `_to_bf16` entry point, so the arbiter was blind to `F32` and `F16` — two thirds of the `OutputElement` surface. Fixed in item 1a: 13 new arms, 9 to 22 ids.
2. **Two benchmarks were reporting a false 34 % regression** on pull requests that changed no `src/` file, and their two measurement bases disagreed by ~2x. Fixed in item 11.
3. **The arbiter measured the wrong architecture.** CodSpeed's walltime instrument is `aarch64`-only, with no self-hosted option; the crate is developed and released on x86-64. Fixed by the new harness below.

**The instrument now, and its measured floor.** [`benches/ab.rs`](benches/ab.rs) is a *paired* harness built on `tango-bench`: both versions are loaded together and interleaved sample by sample, so drift applies to both sides and cancels. It runs **on x86-64, locally, in about 30 seconds**. Calibrated against an export of byte-identical source, because an instrument whose floor is unknown is not an instrument:

| Instrument | Floor on identical code | Architecture | Turnaround |
|---|---|---|---|
| **`benches/ab.rs` (paired, tango)** | **~2 %** | **x86-64** | **~30 s** |
| CodSpeed walltime | ~4 % | `aarch64` only | ~18 min |
| Local criterion (pointwise) | 10-23 % | x86-64 | minutes |

Three arms earned a significance star while nothing had changed, so **a `*` means "significant given the sampling", not "real"**. Anything under ~2.5 % is no signal; 5 % is the threshold worth acting on.

**And the disassembly is demoted with it.** Instruction counts fell on `aarch64` at *every* `AWQ` width while wall clock rose ~30 %, and fell on x86-64 at two widths of three while wall clock rose ~45 %. **A static instruction count is not a proxy for wall clock, not even on the architecture being timed.** It explains a result; it never decides one. That is the phase's most transferable finding and it belongs in `CONVENTIONS.md` (item 10) regardless of what else ships.

**What this means for the remaining sites.** The four-stream migration is *unpredictable per kernel*: it helped `GPTQ` and hurt `AWQ`, and the only structural difference between them is `AWQ`'s `AWQ_ORDER` scatter in pass 1. So no site may be migrated on the strength of another's number. That was an expensive rule when each answer cost 18 CI minutes on the wrong architecture; at 30 seconds on the right one it is simply the cheap and correct way to work. **The remaining items are experiments, not commitments, and a suppression that survives its own measurement is a result rather than a failure.**

#### Settled

- [x] **0. `GPTQ`, and the `OutputElement::Tile` machinery.** `Tile` / `split_tiles` / `write_tile` landed with `GPTQ`'s four-stream migration at `-9.87 %` on `aarch64`; that module carries no suppression. Shipped after the `v0.7.6` tag, so it released as part of `v0.7.7` and is recorded under `[0.7.7]` in [`CHANGELOG.md`](CHANGELOG.md). **Its number survives the re-scope; the reasoning quoted beside it does not** — it was a `BF16`-only measurement partly justified by instruction counts, which item 1 then showed can point the wrong way — **`6550c26` / `b5be59b`, merged `de9f390`**
- [x] **1a. The benchmarks could only see `BF16`.** All six migration-relevant groups gained `_f32` and `_f16` arms, plus an `_f16` arm for `dequant_gguf_q4_k`, whose output goes through the `write_scratch` item 2 rewrites. The arms **record rather than gate**: `BF16` stays each group's guard, being the default width and the one every historical number is quoted at — **merged `b925dbc`**
- [x] **11. Two benchmarks were poisoning the instrument.** The file-writing groups cannot see the parallel path (`167.45` vs `168.47 ms` across thread budgets; `315.39 ms` at *both* at `F32`), and their two measurement bases disagree by ~2x. They now sit behind a `bench-fileio` feature CI does not enable, and still run under `cargo bench --all-features`. `convert_bytes_gguf_to_safetensors` remains the real CI guard at a genuine **4.62x** — **merged `3807c88`**
- [x] **1. `AWQ` is settled: the migration is slower, and the suppression stays.** Measured on both architectures, reproduced three times on x86-64. The comment in [`src/remember/awq.rs`](src/remember/awq.rs) now records what was measured rather than what was predicted, and says plainly that both disassemblies pointed the wrong way — **commit**
- [x] **13. The instrument itself.** [`benches/ab.rs`](benches/ab.rs) added, with its floor calibrated and written down; CodSpeed demoted from judge to watchman by removing its `pull_request` trigger, and its workflow header now states what `aarch64` bare metal is **not** — not Apple Silicon (different microarchitecture, `ARMv8.2+` hardware `FP16`, macOS not Linux) and not the whole story — **commit**

#### Open, each now a 30-second experiment

- [x] **2. `write_scratch`, the shared narrowing writer. MEASURED, NOT TAKEN.** Migrating all three narrowing loops, paired harness on x86-64, two runs: `bnb_int8` `BF16` **+37.7 % / +31.7 %** and `F32` **+17.8 % / +13.4 %**, against `gptq_int4` `F16` **-10.6 % / -10.0 %**. Everything else moved inconsistently between runs, **including every `gguf_q4_k` arm** — worth recording, because all 24 `GGUF` kernel functions reach their output through this writer and yet showed nothing. A +32 % regression on the default width of one kernel is not paid for by a 10 % gain on the least-used width of another. The suppression stays, now on its own attribution rather than inherited from the `FP8` family revert — **commit**
- [x] **3. The `FP8` family. MEASURED, NOT TAKEN — and v0.7.6's figure was overstated.** `fp8_fine` `BF16` **+3.21 % / +4.56 %**, reproduced, with no effect anywhere else including the `per_tensor` arms that share the same function. So migrating this module costs about **+3 to +5 %, not the +18 % to +21 %** v0.7.6 recorded: that larger figure was a pointwise reading at a 10-23 % floor and was mostly noise. Still a measured loss with no compensating gain, so the loop stays — but the number is now small enough to be worth re-testing if the surrounding code changes shape — **commit**
- [x] **4. The `BnB` family. MEASURED AND TAKEN — the phase's one migration win beyond `GPTQ`.** `bnb_int8` at `F16`: **-5.22 %, -2.87 %, -5.96 %** across three runs, all significant at a 2.5 % threshold, with no reproduced regression at any width or in any other family. v0.7.6 had declined this *despite* a favourable -7.6 % reading, correctly, because that sat inside an instrument whose error the same run demonstrated at +10.6 % on byte-identical source. A ~2 % floor resolves it. `bnb.rs` now carries **no suppression at all**, and its `VECTORIZED:` annotation was re-read against the new loop shape rather than left describing the old one — the counts are no longer uniform across `E` and are now listed per width. Bit-exact: 700 tests pass — **commit**
- [x] **5. `convert.rs::to_bf16_bytes`. UNMEASURABLE, and recorded as that rather than as "measured slow".** The function is private, so the bench crate cannot call it; the only public path that reaches it (`convert_bytes` into `ConvertTarget::BnbNf4`) also parses, builds the hub and runs the `NF4` encode, in which this loop is a small enough fraction that a 5 % change lands below the harness's own ~2 % floor. **A benchmark that cannot resolve the effect is not evidence**, and building one anyway would have dressed a guess as a measurement. No inference is available from the measured sites either, since this phase's whole finding is that the migration is unpredictable per site. To settle it, give the narrowing a callable seam rather than a bigger benchmark — **commit**
- [x] **6. The fourteen test and bench crates. SWEPT ENTIRELY — the rationale did not describe the code.** Their blanket `#![allow]` rested on the claim that they *"mirror the kernel loops [they] exercise"*. **They do not.** Every one of the 35 sites is a cold assertion loop decoding output bytes (`chunks_exact(2)` over `BF16` pairs, `chunks_exact(4)` over `F32` words) or a fixture builder, at a **concrete** width — never `VECTOR_TILE * E::BYTES`, and mirroring no hot loop at all. So there was nothing to preserve: all 14 migrated, all 14 suppressions deleted, and the `#![allow(unknown_lints)]` MSRV guards carried alongside them went too, having had no other referent. Verified on MSRV 1.88 without them — **commit**
- [x] **7. v0.7.6's comments corrected, and its internal contradiction resolved.** Each of the six sites now states what was measured, on which architecture, with which instrument (items 1-5). The `FP8` contradiction is settled by measurement rather than by picking a side: `fp8.rs` claimed the regression was *"isolated to this module"*, `output.rs` that it *"could not be isolated away from here"*, and measuring each separately shows **both were overstating** — the module's own cost is ~+3-5 %, not +18-21 %. Also corrected here: [`src/remember/gptq.rs`](src/remember/gptq.rs) still predicted that `AWQ` *"should follow"* and cited falling instruction counts as corroborating evidence. `AWQ` refuted the first and item 1 refuted the second — **commit**
- [ ] **8. RETIRED, and recorded rather than dropped.** This item asked us to attribute a consistent `-4.16 %` that `dequant_gguf_q4_k` showed on CodSpeed while untouched. It existed to protect a number CodSpeed was about to adjudicate. CodSpeed no longer adjudicates anything (item 13), and the effect was its own layout noise on an architecture we do not release from, so the question no longer gates a decision. **It is not resolved, only de-prioritised**, and the `~4 %` figure it produced survives as that instrument's measured floor in the table above — **no commit**
- [x] **9. `docs/perf-experiments.md` Experiment 17.** The per-site table, the three measured instrument floors, the three instrument defects found on the way, and the finding that outlives the phase: an instruction count is not a proxy for wall clock. Written up as a *negative* result in the majority — 3 losses, 1 unmeasurable, 2 wins — which is the point of that file — **commit**
- [x] **10. [`CONVENTIONS.md`](CONVENTIONS.md) amended, and the *Benchmark evidence* section rewritten around which instrument may decide what.** Its rules go 5 to 9, adding: **(6)** state the instrument's floor and measure it against identical source, with the three floors tabulated and the warning that a significance marker means "significant given the sampling", not "real"; **(7)** a static instruction count never decides a perf question, on any architecture, with `AWQ`'s numbers as the worked example; **(8)** the architecture a number came from is part of the number; **(9)** measure the site you changed, not a sibling, with untouched kernels as controls. `MEASURED-REVERT` grows from four required parts to six — instrument and architecture, and *what shape was measured* — and **"unmeasurable" is established as a legitimate verdict** that must not be written as "measured slow" — **commit**
- [x] **12. `F16` output costs 2x to 3x `BF16` at the same width — on BOTH architectures, which the plan had wrong.** This item was scoped as an `aarch64` finding with Apple Silicon as the open question. Measuring x86-64 with the paired harness shows **the same penalty there**: `gguf_q4_k` 25.70 to 79.87 ms (**3.11x**), `bnb_int8` 24.84 to 76.95 ms (**3.10x**), `gptq_int4` **2.71x**, `awq_int4` **2.65x**, `fp8_fine_grained` **2.48x**, `bnb_nf4` **2.47x**, `fp8_per_tensor` **2.02x**, against `aarch64`'s 2.10x-2.93x on the same seven kernels (criterion medians, not the paired harness — see below). **Deliverable (a) is answered in the negative, and usefully so:** the `aarch64` inlining failure is *not* the lever, because x86-64 already has the inline and still pays 2x to 3x. Two different mechanisms give the same magnitude — x86-64's `vcvtps2ph` takes a 128-bit source, so the narrowing runs **4 lanes** where `BF16`'s bias-and-shift runs **8**; `aarch64` simply does not inline `F16Out::write_scratch` at all. The conversion is the cost, not the call, so no cheap fix exists and none is attempted. **Deliverable (b) ships:** [`F16Out`](src/remember/output.rs) gains a `# Cost` section with the table, both mechanisms, and the Apple Silicon question left explicitly open. [`F32Out`](src/remember/output.rs) is quantified in passing too — it costs **1.09x to 1.63x**, *less* than its 2x byte ratio implies, because it skips the narrowing `BF16` performs. **And a methodological correction was needed to get these numbers:** the first cut read absolute times off the paired harness, which samples adaptively for *differences between binaries* and whose printed magnitudes swing 50-100 % run to run. A width ratio is a *within-binary* comparison with no layout term, so a criterion median is the correct statistic. **A paired harness answers "is A faster than B", not "how long does A take"** — **commit** — **PUSH + tag `v0.7.7`**

**Outcome (shipped as `v0.7.7`, 2026-08-22).** Every item is done except the retired one. **The phase answered its question in the negative and is more valuable for it.** It set out to finish a migration on a shared theory; it ends having established that the theory does not generalise, having found and fixed three defects in its own measuring apparatus, and having retired a rule the project had been relying on. Eight results worth carrying forward:

1. **Of six suppressed sites, two migrations are wins, three are measured losses, one is unmeasurable.** `GPTQ` `-9.87 %` and `BnB` `INT8` `-3` to `-6 %` at `F16` shipped; `AWQ`, `write_scratch` and `FP8` kept their suppressions on their own numbers; `convert.rs::to_bf16_bytes` is recorded as **unmeasurable**, which is a different claim from "measured slow" and is now a permitted verdict in [`CONVENTIONS.md`](CONVENTIONS.md).

2. **Identical source changes to near-identical kernels gave opposite answers.** `GPTQ` and `AWQ` differ only by `AWQ`'s `AWQ_ORDER` scatter; the same four-stream migration gained one 9.87 % and cost the other ~45 %. **No site may be migrated on a sibling's number**, and that is the phase's central finding.

3. **A static instruction count never decides a perf question**, on any architecture, including the one being timed. `AWQ`'s `aarch64` counts fell at *every* output width while its wall clock rose ~30 %. The rule this phase started under — "neutral ships only if the disassembly improves" — was retired by its own evidence. Instruction counts explain; they never adjudicate.

4. **The measuring apparatus was wrong in three independent ways, each found by the item it blocked.** The benchmarks could see only `BF16`, two thirds of the `OutputElement` surface being invisible (item 1a, 13 arms added). Two file-writing benchmarks reported a false 34 % regression on pull requests touching no `src/` file, and disagreed with themselves by ~2x between measurement bases (item 11). And the arbiter measured `aarch64` while the crate is developed and released on x86-64.

5. **Every instrument must state its floor, measured against byte-identical source.** Paired harness ~2 %, CI walltime ~4 %, local pointwise criterion 10-23 %. A significance marker means "significant given the sampling", not "real": the paired harness starred three arms while nothing had changed. v0.7.6's `+18 %` to `+21 %` `FP8` figure was mostly floor — the real cost is `+3` to `+5 %`.

6. **Tools answer different questions, and using one for the other is a defect.** [`benches/ab.rs`](benches/ab.rs) resolves *differences between binaries* and its absolute magnitudes swing 50-100 % between invocations; a width *ratio* is a within-binary comparison with no layout term, so it wants a criterion median. This phase published a table from the wrong one and corrected it, which is why both harnesses now say in their own docs what they may and may not be quoted for.

7. **`F16` output costs 2.02x to 3.11x `BF16` at identical output width**, on both architectures — slower even than `F32`, which writes twice the bytes, because the cost is the conversion and not the traffic. Nothing had ever said so: `F16Out`'s documentation discussed range and precision at length and speed not at all. It now carries the table, and so do the CLI reference, the FAQ and the output-dtype tutorial.

*Postscript (v0.7.8): points 7 and 8 predate [issue #11](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/11)'s Apple Silicon measurement. On an M3 Pro, `F16` costs 0.94x to 2.59x `BF16` rather than 2x to 3x, and the `BnB` `INT8` change is ~4.8 % faster at `F16` (but ~5.2 % slower at `F32`); see [Experiment 18](docs/perf-experiments.md). The two points are kept as written, as the record of what was known at the tag.*

8. **One change ships knowingly imperfect, and says so in three places.** `BnB` `INT8` at `F16` is ~5 % faster on x86-64 and ~21 % slower on `aarch64`. The `aarch64` hardware reachable here is Linux server-class ARM *without* hardware `FP16`; Apple Silicon has `ARMv8.2 FEAT_FP16` and is unmeasured. Reverting on a proxy would be as unevidenced as shipping on one, so it ships disclosed — in [`src/remember/bnb.rs`](src/remember/bnb.rs), in [`CHANGELOG.md`](CHANGELOG.md) with a recommendation to pin `0.7.6`, and in [issue #11](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/11) with a reproduction, a calibration step and a thermal-throttling warning for laptops.

**Deviations from the plan, stated plainly:** item 1a (the width arms) and item 13 (the harness and CodSpeed's demotion) were not in the plan and were added when the items they blocked surfaced them; item 8 was **retired rather than completed**, because it existed to protect a number the demoted instrument was about to adjudicate; item 5's planned `convert_bytes` path benchmark was *not* built, because it could not have resolved the effect and building it would have dressed a guess as a measurement. Nothing was dropped silently.

**Deliverable:** `anamnesis` v0.7.7 — every `chunks_exact_to_as_chunks` suppression in `src/` is either deleted on its own measurement or kept with a comment recording what was measured, on which architecture, with which instrument; the fourteen test and bench crates carry none at all, their stated rationale having been false about the code it guarded; and the project has a paired x86-64 harness that answers the next such question in 30 seconds. — **PUSHED + tagged `v0.7.7`**

**Explicitly out of scope for v0.7.7:**

- **Migrating a site because a sibling improved.** The whole finding is that this does not transfer. `GPTQ` kept its migration and `AWQ` did not, from identical source changes.
- **Anything that changes output bytes.** Every item is a codegen-shape change behind unchanged arithmetic; the `cross_validation_*` suites are the gate.
- **Chasing the `AWQ_ORDER` explanation.** It is the only structural difference between the twins and therefore the likely cause, but confirming it is a research task, not a release item. Record the hypothesis; do not spend the tag on it.
- **A continuous x86-64 service.** [Bencher](https://bencher.dev) plus a dedicated runner would reconstruct CodSpeed on the right architecture, and its generic JSON adapter accepts external measurements where CodSpeed's action has no such input at all. Worth its own decision, not this tag's.

**New dependencies:** `tango-bench` (**dev-dependency only**, so no consumer of the crate acquires it). Verified to build on MSRV `1.88`.

### Phase 7.8: Close-out audit (duplication and leftovers)

**Goal:** Close the 0.7 line with a whole-tree audit for duplicated code and things left behind, so that [Phase 8](#phase-8-python-bindings-pyo3) binds a surface with no copies to drift apart and no stale claims to inherit. Ships as **`v0.7.8`**. The audit report is `docs/EXTERNAL AUDIT/2026-09-26 AMN v0-7-7 V0-7-8-CLOSEOUT AUDIT AC OPUS.md` (private, not tracked in the repo); items below carry its IDs. Merged to `main`, following the report's section 11 order.

- [x] **1. Shared test and bench helpers.** `tests/common/` (bf16 comparison, fixture readers, BnB fixture parser, builders, dhat helpers, adhoc timing) and `benches/common/` (the Knuth filler, now shared rather than copied). BnB's signed-zero comparison rule became an explicit named option instead of a silent fork. `bench_pth_adhoc` is `#[ignore]`d and gained the download recipe `.gitignore` promised; the CLI tests build their binary through `CARGO_BIN_EXE_*`, retiring CLAUDE.md's pre-build step: **`6a4759b`, `e1c475f`, `5bd2c52`**
- [x] **2. Hardening found where copies had drifted.** Duplicate `.pth` `data.pkl` / `byteorder` rejected on every path (parse and inspect had picked different copies) (H-1); `dequantize_bnb4_double_quant` regained the weight-length check its siblings kept (H-2); the `ollama:` resolver can no longer be steered out of the model cache (H-3); a stated `Parse` versus `Io` contract on `AnamnesisError`, honoured by the ZIP reader, the `.pth` reader and `NPZ` (H-4); one zero-correct element-count rule for every format (H-5); `cargo install` no longer ships the TSan harness (H-6): **`944a8ab`, `f8b2e04`, `364f458`, `c7a7606`, `cdcdebc`**
- [x] **3. Library deduplication, cold paths only.** Shared GPTQ/AWQ scale unpack; one safetensors view builder and error map for every writer; `NpzDtype::to_dtype` / `to_safetensors_dtype`; GGUF wire constants and type tables shared between reader and writer; the CLI on the library's dtype parser and path derivation; small leftovers (a stale `allow`, unreachable branches, one budget check): **`88c68f7`, `9cce397`, `b36f5ac`, `248afc0`, `89e1478`, `b894f34`**
- [x] **3a. Two consolidations reverted on measurement.** The paired harness, run against `main` as a no-regression guard, measured moving GPTQ's entry validation into a shared helper at **+69 %** on `gptq_int4_bf16` (five runs; not rescued by `#[inline]`) and the BnB NF4 consolidation at **+4.5 / +5.3 %** (medians of 10). Both are restored in place with a comment citing the numbers; the release as committed measures flat on all 21 arms. Recorded as [Experiment 19](docs/perf-experiments.md), and in `CLAUDE.md` / `CONVENTIONS.md` as a rule: a change inside a kernel module gets the paired check even when it claims nothing: **`50e7f9d`, `f4dad83`**
- [x] **4. Rustdoc.** A swallowed *Quick Start* heading and two public methods rendering the wrong doc on docs.rs; `F16` "saturates" (it overflows to infinity); v0.7.3-era `convert` scope; missing `Cancelled` in `# Errors` and in the frozen Python table; stale plan tense across `zip.rs`, `limits.rs` and the GGUF modules. Plus one hardening found while fixing a doc: the `.pth` reader paths now honour `max_decompression_ratio`: **`9618c2b`, `9715e2b`**
- [x] **5. Docs.** CodSpeed resumed with its `paths:` filter, and every doc describing it made to agree; `verify-claims` labelled the wrong suite as the FP8 check, and four crate-size figures disagreed; planning documents for shipped work archived to `docs/archive/` and excluded from the crate; `amn --help`, the user docs (`F16` / `F32` costs platform-qualified, `cli-reference`, `lethe-encode-guide`, Python taxonomy with `Cancelled`), the developer READMEs, and the CHANGELOG's Apple Silicon bullet: **`d6a3644`, `52d950d`, `3340f7a`, `6b47797`, `e23e8d5`, `9145704`**
- [x] **6. This roadmap.** Phase 7.7 no longer claims to close the 0.7 line; its duplicate pre-ship deliverable is gone; Phase 7.6's result count and tag marker are corrected; Phase 8 records what Phase 7.6 settled and carries the audit's breaking API items into the freeze: **`767bd24`**
- [x] **7. CI and fuzz.** A `--no-default-features` clippy run in CI on both toolchains; two new fuzz targets reaching the dequant kernels and the whole `convert_bytes` pipeline, with one shared `derive_limits`: **`f3e8fae`**
- [x] **7a. The fuzz campaign, run in WSL.** Both new targets crashed within three minutes on real panics (a duplicate `.pth` tensor name into the upstream serializer; `"gptq_bits": "0"` dividing by zero), fixed and pinned in `tests/fuzz_regressions.rs`; the rerun and the four other unrecorded targets are clean. `CLAUDE.md` now records where `cargo-fuzz` runs: **`6a73524`, `ba3a9d6`, `8f4e7ab`, `d20dbd0`**
- [x] **7b. Phase 8 readiness fixes.** Cancellation honoured on every `convert` input, worker panics re-raised, bounded pickle error messages, 32-bit builds (CI-checked), wider contract tests, `python-interop.md` corrected: **`6283314`, `0330c83`, `03d5e12`, `ba054be`**
- [x] **7c. Consistency pass on this phase's Rust.** Found a third route to the same upstream panic (`remember`'s `.qweight` rename colliding with a plain `.weight`), duplicate `NPZ` array names still resolved last-wins, a Windows drive-prefix escape in the `ollama:` spec check, a `BnB-NF4` cancel that the docs promised but the code did not honour, and two error strings garbled by a lost line continuation; all fixed with tests: **`917bee8`, `34f93a2`, `b9a16ff`, `f5cb039`**
- [x] **Release.** `Cargo.toml` bumped to `0.7.8`, `## [Unreleased]` renamed, the release gauntlet clean on stable and MSRV 1.88, `scripts/verify-claims.sh` clean from a fresh checkout, then pushed and tagged `v0.7.8` (published 2026-09-26). The push also ran CodSpeed again, which records the `aarch64` baseline: **`2f83222`**

**Explicitly out of scope for v0.7.8:** the breaking API asymmetries the audit found (listed under Phase 8 below, for the freeze), any change whose purpose is speed, and chasing the mechanism behind Experiment 19.

### Phase 7.9: Security hardening

**Goal:** Close the findings of the 2026-09-28 security audit before [Phase 8](#phase-8-python-bindings-pyo3) hands `convert_bytes` to Python servers. Ships as **`v0.7.9`**. The audit report is `docs/EXTERNAL AUDIT/2026-09-28 AMN v0-7-8 SECURITY-HARDENING AUDIT AC OPUS.md` (private, not tracked in the repo); items below carry its IDs, plus **N-1**, found by the design review of these fixes.

**Threat model.** Unchanged from the v0.6.x hardening line: every input byte is hostile, and the contract is a clean `Err`, never a panic, abort, unbounded memory or super-linear work. What is new is *where* it is enforced. The v0.6.x work bounded what the parsers read and hold; this audit found that nothing bounded what the crate **materialises afterwards** (`ParsedPth::tensors()`, the `convert` hub, dequantised output, the writers). Four small files exploited that gap: a zero-stride `.pth` that aborts the process, GGUF tensors that alias one data range or inherit a huge alignment, and a Fortran-order `NPZ` whose transposition is quadratic.

**Design.**

- **Charge before materialising.** Parsed models keep the caller's `ParseLimits`; every materialising call sizes its owned output from metadata first, charges it against `max_total_bytes` once, then allocates. `inspect`'s figure and the charge come from the same size function, so a host that gates on `inspect().dequantized_size <= max_total_bytes` is never refused later.
- **Structural rules at parse time, always on.** A `.pth` view may not materialise more bytes than its storage holds; a `.pth` may not materialise more than 16 times its storage bytes in total; GGUF tensor data ranges may not overlap and `general.alignment` must be a power of two; `.pth` and `NPY` ranks are capped at 64; a STORED ZIP entry must declare equal sizes.
- **Attacker text is escaped at `Display`**, once, for every error, and bounded where it enters.
- **No kernel changes.** Bounds are enforced before dispatch, so the dequant kernels and their measured performance are untouched.

**Items** (one commit per ID on `phase-7.9-security`, merged `--no-ff`):

- [x] **M-4.** `SECURITY.md` and private vulnerability reporting: **`b4e105f`**
- [x] **M-5, L-7.** `publish.yml` split into `verify` / `publish` / `release` jobs, so no third-party build code runs while the job holds `id-token: write`; `--locked` throughout: **`9ad7d11`**
- [x] **L-5.** CodSpeed installs a pinned `cargo-codspeed` and keeps no git credentials: **`d71fb22`**
- [x] **L-6.** Scheduled `cargo-deny` in its own workflow (`fuzz/Cargo.lock` turned out to be gitignored, so there was nothing tracked to refresh): **`4e9c718`**
- [x] **I-6.** `verify-claims.sh` logs to a `mktemp` file: **`ec90fc6`**
- [x] **H-1.** `.pth` views may not expand beyond their storage (a 380-byte file aborted the process): **`cd1ef0e`**
- [x] **N-1.** `.pth` rank capped at 64; size-1 dimensions no longer drive the strided copy: **`176a844`**
- [x] **I-9.** An empty non-contiguous `.pth` tensor is no longer an error: **`1f6c395`**
- [x] **M-1.** `inspect` counts GPTQ/AWQ packed weights (it under-reported 4-bit models 8×): **`52cc84d`**
- [x] **L-3, M-2.** Materialisation charged to `max_total_bytes`; permanent `.pth` materialisation ratio: **`81863c0`**
- [x] **H-2.** GGUF: overlapping tensor ranges rejected, power-of-two alignment, the writer no longer inherits the source alignment: **`45c8003`**
- [x] **H-3.** `NPY` rank capped at 64; the Fortran-order transposition no longer scales with rank: **`510277d`**
- [x] **M-6.** A STORED ZIP entry must declare equal sizes; DEFLATE arrays are read incrementally: **`b94682a`**
- [x] **L-2.** One `byteorder` cap on every `.pth` path: **`9d844ad`**
- [x] **L-1.** The pickle `MARK` stack is capped: **`7cde16a`**
- [x] **M-7.** safetensors: `max_item_count` applies; companion lookups are no longer quadratic: **`dbcdcfd`**
- [x] **M-3.** Error messages and CLI output escape control and bidi characters, and bound attacker text: **`e12d0d1`**
- [x] **M-8.** Atomic writes; `-o` equal to the input refused; the CLI no longer overwrites without `--force`: **`f66d052`**
- [x] **L-4.** Thread spawn failure degrades instead of panicking; the budget is clamped to the hardware; workers stop after the first failure: **`a045c24`**
- [x] **I-4.** The `ollama:` manifest read is bounded: **`d015aa4`**
- [x] **Docs.** README, tutorial, FAQ, validation timeline, Python interop, CLI reference, `CONVENTIONS.md`, fuzz status: **`f8b6b14`**
- [x] **Release.** `Cargo.toml` bumped to `0.7.9`, `## [Unreleased]` renamed, the release gauntlet clean on stable (791 tests) and MSRV 1.88, `scripts/verify-claims.ps1` clean on all 11 suites from a clean checkout, then pushed, tagged `v0.7.9` and published 2026-10-01 through Trusted Publishing (`verify`, the approved `release` environment, `publish`, then the GitHub Release): **`00d58c2`**

**Outside the crate, same phase:** the `verify` / `publish` / `release` split applied to candle-mi, hf-fetch-model and hypomnesis; GitHub settings (private vulnerability reporting, secret scanning with push protection, Dependabot alerts, `main` and `refs/tags/v*` rulesets) on all four repositories.

**Explicitly out of scope for v0.7.9:** anything that changes output bytes of an accepted file, any change whose purpose is speed, a scheduled fuzz CI job (I-5), signed tags and provenance attestations (I-3), and `overflow-checks` in the `python` profile (I-1, which needs its own measurement).

### Phase 7.10: GGUF NVFP4, Q1_0 and Q2_0 (issue #15)

**Goal:** Read the three `ggml_type`s upstream `ggml` added after anamnesis's type table was written, `NVFP4` (40), `Q1_0` (41) and `Q2_0` (42), and make sure the next ones cannot arrive unnoticed; then read `NVFP4` in the other form it ships in, NVIDIA's `ModelOpt` safetensors. Ships as **`v0.7.10`**. Found by [issue #15](https://github.com/mi-for-the-rust-of-us/anamnesis/issues/15): `amn inspect` refused `distaste447/zeta-2.1-NVFP-GGUF` with `unknown ggml_type discriminant 40`, and because the refusal came while reading the tensor-info table, nothing about the file could be read at all. `NVFP4` alone is on 100+ Hub repositories.

**Design.**

- **Parse and dequantise all three**, with block layouts from `ggml-common.h` at llama.cpp `37b53fd`: `NVFP4` 64 elements in 36 bytes (four `UE4M3` scales, one per 16 elements, over `MXFP4`'s doubled `E2M1` codebook, with a per-sub-block nibble order), `Q1_0` 128 elements in 18 bytes, `Q2_0` 64 elements in 18 bytes. The first block sizes other than 32 and 256, so they get a new const-generic runner; the two existing runners are left untouched.
- **The dispatcher keeps its wildcard, on measurement.** Naming every scalar type instead, so a new variant could not compile without a kernel decision, cost `gguf_q4k_f16` +5.17 % on the paired harness ([Experiment 20](docs/perf-experiments.md)); the guarantee moved into an exhaustive test-only `match`.
- **`NVFP4`'s second, per-tensor scale is folded in by `remember` and `convert`.** NVIDIA's format keeps it as a separate `F32` `<stem>.scale` tensor, which llama.cpp multiplies in at inference time. Left out, every weight of `zeta-2.1` would have been 400 to 11 000 times too large. One function decides the pairing for both the hub and `inspect`; the kernel API stays the raw block decode.
- **Goldens from ggml's own C.** `gguf-py` cannot quantise the three types or dequantise `Q1_0`/`Q2_0`, so a small harness (`tests/fixtures/gguf_reference/ggml_ref/`) runs `quantize_row_*_ref` and `dequantize_row_*` at the pinned commit, and the generator now checks every `GGUF` golden against it.
- **Drift is checked, not discovered.** A snapshot of upstream's `enum ggml_type` is tested against the parser offline, and compared with llama.cpp `master` weekly.
- **`NVFP4` in safetensors, from NVIDIA's own reference.** `ModelOpt` checkpoints (`nvidia/Llama-3.1-8B-Instruct-NVFP4`) pack the same 4-bit `E2M1` values differently from `ggml`: interleaved nibbles, a standard `float8_e4m3fn` scale per 16 values, a per-tensor `F32` scale multiplied in first. Dequantised behind a new `nvfp4` feature and cross-validated against `modelopt`'s `NVFP4QTensor.dequantize`; recognised, and refused by name, without it.
- **Two older safetensors bugs, found on the way.** A tensor named like a scale was a quantisation companion by its name alone, so a plain model's `logit_scale` or `layer_scale` was silently dropped; and `ModelOpt` `NVFP4` read as fine-grained `FP8`, or as unquantised without `bnb`.

**Items** (one commit each on `phase-7.10-gguf-types`, merged `--no-ff`):

- [x] **Parse.** The three variants, their sizes, and `GGUF_TYPE_COUNT` 32 → 35 with a test that `inspect_index` is dense and in bounds (an index past the bitmap would have panicked `inspect`); the issue's reproducer through every entry point: **`3259ab8`**
- [x] **Kernels.** `NVFP4`, `Q1_0`, `Q2_0` on a new 64/128-element runner; the `UE4M3` decode as an exact 256-entry const table; the dispatcher's wildcard kept after the paired harness measured its removal at +5.17 % ([Experiment 20](docs/perf-experiments.md)): **`34fa177`**
- [x] **Upstream drift check.** `scripts/ggml-types.sh`, `tests/fixtures/ggml_types.txt` pinned to `37b53fd`, `tests/gguf_type_snapshot.rs`, and the weekly `.github/workflows/ggml-drift.yml`: **`0d00874`**
- [x] **Fuzz campaign.** The five `GGUF`-reaching targets seeded with the new types, about 20.5 M executions, clean: **`79f931f`**
- [x] **`NVFP4` per-tensor scale fold.** Folded in `remember` / `convert`, left out of the output, counted in `ConvertStats::folded_scales`; checked against zed-industries' original `BF16` weights (least-squares scale 0.995 to 0.998, correlation 0.9955): **`6c523d3`**, fuzz re-run over it **`a7e26e2`**
- [x] **Canonical fixtures.** The ggml C harness; synthetic `NVFP4` / `Q1_0` / `Q2_0`, a real `zeta-2.1` slice and its folded twin; 25 of 25 kernels cross-validated, every earlier golden confirmed against the C: **`41fcf30`**
- [x] **Scale-named tensors kept; `ModelOpt` `NVFP4` recognised.** A scale is a companion only when a quantised tensor exists for it (`google/siglip-base-patch16-224` had been losing `logit_scale`); `QuantScheme::Nvfp4` detected under every feature set: **`912d51a`**
- [x] **A reproducible `GGUF` speed table.** Matched protocols for anamnesis and `gguf-py` (20 warm-up, 200 timed calls); the old table, single cold calls timed in parallel tests, is replaced: **`294b018`**
- [x] **`ModelOpt` `NVFP4` dequantisation** (`nvfp4` feature). Bit-exact against `modelopt` 0.47.0 on a real `q_proj`, mutation-checked three ways; the whole tensor tracks the original `BF16` weights at a correlation of 0.9960; about 21× faster than `modelopt`: **`3393058`**
- [x] **Docs.** CHANGELOG, this roadmap, README, validation, FAQ, tutorials, the `GGUF` sourcing reference, `verify-claims`, and the draft reply closing issue #15: **`11ca01c`**
- [x] **Panic-freedom battery.** `tests/no_panic.rs` gains crafted `GGUF` files of types 40/41/42 with every `.scale` shape the fold applies or must refuse, crafted and real `ModelOpt` `NVFP4` layers, and the new public kernels called with lengths and shapes that disagree; three planted panics, one per new path, each caught: **`e6c12eb`**
- [x] **Bench arms.** The four new kernels at all three widths in the paired harness (`benches/ab.rs`, 33 arms) and the `criterion` suite `CodSpeed` runs (`benches/dequant.rs`, 34 ids); `nvfp4` added to both targets' required features and to every command that builds them: **`6af10b0`**
- [x] **The drift check runs before its first Monday.** `schedule` and `workflow_dispatch` only fire from the default branch, so the job had never run; path-filtered `push` / `pull_request` triggers now run it on any change to the check, and its two anonymous failures (master unresolvable, nothing extracted) are named: **`1712ef8`**
- [x] **Release.** Branch merged `--no-ff` (`5509850`), `Cargo.toml` bumped to `0.7.10` (`82a41b1`), the release gauntlet clean on stable (827 tests) and MSRV 1.88, `scripts/verify-claims.ps1` clean on all 12 suites from a clean checkout. CI then failed on the bump: Rust 1.99, released three days earlier, added `clippy::assert_is_empty`, and the local gauntlet had run on 1.98.1. Fixed in 14 test assertions (`e6ccf3b`), then tagged `v0.7.10` on that commit and published 2026-10-01 through Trusted Publishing; issue #15 answered and closed. **Correction to `e6ccf3b`'s message:** it attributes the bimodal timings of the new `GGUF` arms to how each binary loaded; another project and the GPU were running on the machine during those runs, which is the likelier cause. Its conclusion (no regression: the touched kernels and the control flat, both binaries in both modes) stands. **`e6ccf3b`**
- [x] **CodSpeed once per release.** The suite reached ~25 minutes, and release day ran it three times; it now runs only for the version-bump push to `main` (or by hand), and a newer run cancels an older one: **`2515c3a`**

**Explicitly out of scope for v0.7.10:** encode for the three `GGUF` types ([Phase 8.5](#phase-85-lethe-encode-completion) Step 6b) and for `ModelOpt` `NVFP4`; the mislabelled "safetensors header error" prefix and the 300 s wall-clock download timeout in `hf-fm`, which belong to hf-fetch-model and are written up in its dogfooding notes for the release that adopts anamnesis 0.7.10.

### Phase 7.11: GGUF F8_E4M3

**Goal:** Read `ggml_type` 43, `F8_E4M3`, which upstream `ggml` added at llama.cpp `1b6935b`. Ships as **`v0.7.11`**. Found by the weekly drift check on its second Monday, 2026-11-02, though not cleanly: `ubuntu-latest` had moved to `ubuntu-26.04` that week, whose uutils `sort` refused the extraction script's `-t=`, so the job blamed the header and compared nothing. Run locally, the comparison showed one new type. Until this phase a `GGUF` holding one `F8_E4M3` tensor is refused while its tensor-info table is read, exactly as issue #15's file was.

**Design.**

- **Dequantised, not passed through.** Upstream files `F8_E4M3` as a scalar (`is_quantized = false`, block size 1, one byte per element, no scale). anamnesis classes it as quantised so `remember` / `convert` widen it like every other sub-16-bit type, as they already do for a safetensors `F8_E4M3` tensor; a pass-through would leave unscaled `FP8` in a `remember` output and be refused by the `NPZ`, `.pth` and `GGUF` targets. The reverse direction, writing `F8_E4M3` into a `GGUF`, is [Phase 8.5](#phase-85-lethe-encode-completion) Step 6c.
- **One decoder for all `FP8`.** The kernel reuses `fp8::e4m3_to_f32_bits`, the safetensors path's branchless decode. ggml returns a positive `NaN` for both `NaN` codes and anamnesis keeps the sign; `OCP` leaves that to the implementation, and the cross-validation contract already treats any two `NaN`s as equal.
- **Runs of 256, not one call per element.** The streaming contract promised one sink call per block, which for a one-element block is one call per element. Both shapes were built and timed on the paired harness: runs of 256 won by 20 to 46 % at every output width ([Experiment 21](docs/perf-experiments.md)), so the contract gains a stated exception for block-size-1 types.
- **Out of line, on measurement.** Inlined into the dispatcher, the new kernel moved the untouched `gguf_q1_0_f32` into a bimodal +2.5 %; `#[inline(never)]` took every `GGUF` arm back to -1.6 % to 0.0 % against the parent (Experiment 21).
- **Its per-tensor scale is folded, like `NVFP4`'s.** Found by the consistency pass after the first commits: llama.cpp's converter keeps a per-tensor-scaled `FP8` weight as `F8_E4M3` and writes its `weight_scale` as `<stem>.scale` (one value, or one per expert), and llama.cpp groups the type with `NVFP4` as "scaled low precision". Without a fold, `remember` would have written such weights without their scale. The pairing rule becomes type-neutral (`tensor_scale_pairs`, still shared by `inspect` and the hub); `NVFP4`'s fold path is left byte for byte as it was, and `F8_E4M3`'s calls the kernel once per scale slab so a 256-element run never straddles two scales.
- **An exhaustive golden.** The format is 256 codes, so the fixture is all of them, tiled past one run, with the golden from ggml's own C at `1b6935b` and `gguf-py` required to agree. The C harness moves from `37b53fd` to `1b6935b`, and regenerating re-checks every earlier `GGUF` golden against the newer C.

**Items** (on `phase-7.11-gguf-f8-e4m3`, merged `--no-ff`):

- [x] **The drift check runs on uutils, and names its failures.** `sort -t '=' -k2,2n` instead of `-t=`; download, extraction and empty output fail separately. RUSTSEC-2026-0429, a fourth extraction-only `zip` advisory, accepted with the other three: **`c80f707`**
- [x] **Parse and kernel.** The variant, its sizes, `GGUF_TYPE_COUNT` 35 → 36; the snapshot regenerated from `1b6935b`; `tests/gguf_new_types.rs` walks 43 through every entry point and moves the refused sentinel to 44. Runs of 256 on the shared `FP8` decode, `#[inline(never)]`, `chunks_exact` kept over `as_chunks` on measurement, the streaming contract's exception documented and pinned by a test; bench arms in `benches/ab.rs`; [Experiment 21](docs/perf-experiments.md): **`2f80d72`**
- [x] **Canonical fixture.** The C harness and the `gguf-py` pin at `1b6935b`; the exhaustive fixture (all 256 codes, 1061 elements), `gguf-py` equal to the C; mutation-checked in both kernel loops (1024 and 37 mismatches); all 28 `GGUF` goldens re-checked at `1b6935b`, 26 regenerated byte for byte and the two `zeta-2.1` ones from their committed bytes: **`e97b263`**
- [x] **Panic-freedom battery.** Crafted type-43 files (whole, all-`NaN`, short data, beside a `.scale`) and the kernel called with lengths and counts that disagree, around the 256-element run edge: **`fac9120`**
- [x] **Fuzz campaign.** The five `GGUF`-reaching targets seeded with type 43, about 16.9 M executions, clean: **`07629f3`**
- [x] **Docs.** CHANGELOG and this roadmap (**`528bd7e`**); README, validation, the tests and benches READMEs, `verify-claims`, and a `dequant_gguf_f8_e4m3` group in `benches/dequant.rs` (37 ids): **`07629f3`**
- [x] **Per-tensor scale fold.** `tensor_scale_pairs` covers `F8_E4M3`; `dequantize_f8_e4m3_scaled` folds per expert slab; the one-value, per-expert (427-element slabs) and near-miss tests; a canonical folded fixture (all 256 codes × three expert scales, golden = ggml's C decode × scale), mutation-checked; the panic-freedom battery gains per-expert and over-long scales; the CLI line is type-neutral: **`65319ea`**
- [x] **Fuzz re-run over the fold.** `fuzz_convert_bytes` (0.33 M runs, coverage 5169 → 5305) and `fuzz_gguf_limits` (0.67 M) seeded with scaled `F8_E4M3` files, one-value and per-expert; clean: **`0b8add2`**
- [x] **Speed-table row, and the table re-measured.** A real-data `F8_E4M3` fixture and its folded twin (`RedHatAI/Llama-3.2-1B-Instruct-FP8`, golden = ggml's C, the fold also equal to `PyTorch`'s); the whole table re-timed in one session, best-of-5 medians, `gguf-py` at `1b6935b` (which now dequantises `Q1_0`/`Q2_0`), after controls failed to reproduce 2026-10-01 and a paired check cleared the code (`IQ1_M` -4.46 %, `Q8_0` -0.45 %): **`009effb`**
- [x] **Release.** Branch merged `--no-ff` (`15c69c8`), with Dependabot's actions bump (PR #16, `3633f33`); `Cargo.toml` bumped to `0.7.11` (`161b15e`); the release gauntlet clean on stable 1.99.1 (834 tests) and MSRV 1.88. `scripts/verify-claims` from a clean checkout passed all 12 suites but exposed two faults of its own, fixed before the tag (`aad1554`): the `.ps1` aborted under Windows PowerShell 5.1, and its "stronger check" (`pip install gguf`, `--upgrade`) checked nothing, PyPI's `gguf` 0.19.0 lacking `Q2_0` and `F8_E4M3` and every fixture being v2 already. CI green, tag `v0.7.11`, published through Trusted Publishing 2026-11-07, GitHub Release created.

**Explicitly out of scope for v0.7.11:** writing `F8_E4M3` into a `GGUF` (Phase 8.5 Step 6c), and closing the gap between this kernel (about 55 ms on the synthetic layer at `BF16`) and the safetensors per-tensor `FP8` kernel (about 39 ms), which would be a perf-claim change of its own.

### Phase 7.12: Drop the `zip` dev-dependency

**Goal:** Remove the `zip` crate from the repository, and check the vendored ZIP reader ([Phase 6.12](#phase-612-vendored-zip-container-reader)) against archives written by the tools that write real model files, not by `zip`. Ships as **`v0.7.12`** (planned as 7.11 until `F8_E4M3` took that number). The trigger is the scheduled `cargo-deny` run of 2026-10-19, which failed on RUSTSEC-2026-0367 and -0368 against `zip` 2.4.2; RUSTSEC-2026-0369 followed the same week, RUSTSEC-2026-0429 on 2026-11-02, and RUSTSEC-2026-0545 and -0548 failed the run of 2026-11-23. The first four concern `ZipArchive::extract` / `ZipStreamReader::extract`, which nothing in the repository calls; 0545 is in the WinZip AES reader, compiled only with the `aes-crypto` feature, which the repository does not enable; 0548 is in `ZipStreamReader`, which nothing uses. `zip` is a dev-dependency that `cargo install` never builds, so `ac83d12` (the first three), `c80f707` (0429) and the stopgap of 2026-11-28 (0545, 0548) accepted them in `deny.toml`. That six-entry ignore list is what this phase empties.

**Why not just bump `zip`.** The only fix the advisories name is `zip` >= 9.0.0 (>= 9.0.5 for 0548), six majors on from the held v2. The bump would clear them, but it ports every fixture and the oracle onto an API that shipped six patch releases in its first eight days, and it leaves the oracle with the weakness it already has. Reading the differential suite again shows that weakness: every archive in `assert_matches_zip_crate` and `differential_random_archives` is written by `zip`'s own `ZipWriter`, so the suite proves that the vendored reader agrees with `zip` *on archives `zip` wrote*. It never sees the two writers anamnesis actually meets: PyTorch's `torch.save`, whose writer pads the local-header extra field so each entry's data is 64-byte aligned (the local-versus-central extra-length case that `data_start` parity exists to catch), and Python's `zipfile` under `numpy.savez`, which forces ZIP64 on every entry (`force_zip64=True`, numpy gh-10776). This is the [canonical-fixture rule](#phase-69-quantized-dequant-bit-exactness-dogfooding-fixes) one level down: the reference answer should come from the library that produces the files.

**Design.**

- **A test-only writer makes the inputs.** A small writer in `src/parse/zip/test_writer.rs` (STORED entries, DEFLATE through the `flate2` already in the tree, ZIP64 on request), declared under `#[cfg(test)]` by `zip.rs` and included by `#[path]` from `tests/common` and `benches/common`, (first placed in `tests/common/`, it moved because the published crate ships `src/` and `benches/` but not `tests/`, so an include reaching into `tests/` would not compile from the crate), replaces `ZipWriter` at its 42 call sites (counted 2026-12-05; the "100+" first estimated here counted lines, not writers) in the `#[cfg(test)]` modules of `npz.rs`, `pth.rs`, `zip.rs` and `convert.rs`, in `tests/common/builders.rs`, `tests/common/pth.rs` and `tests/peak_heap_zip_metadata.rs`, and in `benches/parsing.rs`. It needs no independence: once the reader is checked against the corpus below, the writer only produces inputs and no longer decides what is correct.
- **The reference answers come from the real producers.** `tests/fixtures/zip_reference/generate_zip.py`, following the other `*_reference` generators, writes a corpus with Python's `zipfile` (STORED, DEFLATE, forced ZIP64, an archive comment), `numpy.savez` / `savez_compressed` and `torch.save`. For every entry it records name, method, sizes, CRC and data offset (`header_offset` plus the local header's own name and extra lengths, read from the bytes) in a manifest, which the Rust tests check the vendored reader against. A probe on 2026-12-05 (Python 3.14.0, numpy 2.4.2, torch 2.10.0) confirmed what that covers and the `zip`-written archives never did: `numpy.savez` and `zipfile`'s `force_zip64` put a 20-byte ZIP64 extra field in the local header only, and `torch.save` sets the data-descriptor flag and writes a ZIP64 end-of-central-directory record even for a tiny file. Four real `.pth` / `.npz` fixtures committed in `tests/fixtures` join the corpus: the three AlgZoo `.pth` and the Gemma Scope `.npz`. The fuzz-regression `.pth` stays out, because it is a libFuzzer mutation whose CRC no longer matches, and so are the three `pth_benchmark/` models, which are gitignored, so no committed manifest can name them. Info-ZIP and 7-Zip, first listed as optional, are left out: three independent writers already cover the layouts that matter.
- **The random sweep keeps its coverage.** `differential_random_archives` draws from a fixed-seed LCG, so its 256 archives are the same on every run; generated once by the script under the same spec, they give exactly the coverage the live sweep gave, now from an independent writer. The Rust side regenerates the spec and checks each archive encodes it, which also proves the port.
- **The claim is verifiable.** The corpus check becomes the 13th suite of `scripts/verify-claims`, so a consumer can run it from a release tarball like the dequantisation goldens.
- **Malformed-input tests stay on the Rust writer.** The truncation and `ParseLimits` tests only need some valid archive to break, so they need no corpus.
- **`tests/peak_heap_zip_metadata.rs` loses its `ZipArchive::new` arm.** That arm existed to measure the Phase 6.12 before/after (337 → 41 B/entry), which is recorded; the vendored arm stays as the memory regression guard, with an absolute bound in place of the comparison it can no longer make.
- **`fuzz_zip` is unaffected.** It targets the vendored reader and never depended on `zip`; its seeding notes in `fuzz/README.md` use no `ZipWriter`-built seeds (checked 2026-12-05).

The plan, its done criteria and its status: [`docs/archive/PLAN-v0.7.12.md`](docs/archive/PLAN-v0.7.12.md).

**Items** (on `phase-7.12-drop-zip`, one commit per step of the plan, merged `--no-ff`):

- [x] **Writer.** The test-only writer, with its own round-trip tests through the vendored reader, including ZIP64 and DEFLATE. **`d1c37a8`**; moved to `src/parse/zip/test_writer.rs` in the consistency pass, **`710ff6c`**
- [x] **Corpus and manifest.** `generate_zip.py`, the corpus, the manifest, and the 256-archive sweep regenerated from the LCG spec; the Rust side checks every entry of every archive against the manifest; `verify-claims` gains the suite. **`e46b0e1`**
- [x] **Port the fixtures.** Every `ZipWriter` call site moved to the test-only writer; the `.npz` / `.pth` / `convert` suites unchanged in what they assert. In-crate **`0b49247`**, out-of-crate **`ffaa9d7`**
- [x] **Drop `zip`.** Removed from `[dev-dependencies]`, together with the "held at v2" comment; the `flate2` dev-dependency comment, which explains a backend pulled in through `zip`, rewritten for what still needs it; `src/error.rs`'s note on `ZipError` and `fuzz_zip`'s header updated. **`6cd371d`**
- [x] **Empty the `deny.toml` ignore list.** All six removed (RUSTSEC-2026-0367, -0368, -0369, -0429, -0545 and -0548), `cargo deny check` clean with no ignores. **`6cd371d`**
- [x] **Consistency pass.** A fresh-eyes review of the branch, the code and every document before the merge. **`710ff6c`**; a pre-merge documentation check refreshed the CodSpeed statements made stale on 2026-11-28, **`e4c2138`**
- [x] **Packaging fixes found on the way.** `benches/dequant.rs` read its `Ollama` fixture from `tests/` with `include_bytes!`, so that bench did not compile from the published crate (since v0.7.3); it now loads the fixture at run time and skips the group when `tests/` is absent. `package.homepage` is dropped: it repeated `repository`, and cargo's `redundant_homepage` lint warned about it on every build. **`997a392`**; CI's new `packaged` job builds every target from the unpacked crate, **`faa4d1a`**
- [x] **Seeded `fuzz_zip` campaign.** 180 s from the ten `zip_reference/` archives alone: 541 k runs, no crash; the real-producer seeds reach about 470 edges the earlier campaigns had not (coverage 2216 → 2686 on replay): **`3829224`**
- [x] **The crate's contents as an allowlist.** `Cargo.toml`'s `exclude` became an `include` list (`src/`, `benches/`, README, CHANGELOG, licences, SECURITY), which takes the `.crate` from 920 KiB to 588 KiB; ROADMAP, `docs/` and the repository tooling stay in the repository, and the README says where to read the docs. The `packaged` CI job now fails above 1 MiB, the figure the README quotes: **`3b21b05`**
- [x] **Release.** Branch merged `--no-ff` (PR #18, `18cb778`). Bumping surfaced one more fault, fixed before the bump (`22630b4`): `float8` had been a runtime dependency since the first commit, its only use a test, which cargo 1.100's `unused_dependencies` lint reported; it is a dev-dependency now. `Cargo.toml` bumped to `0.7.12` (`7228328`); the release gauntlet clean on stable 1.100.1 (841 tests) and MSRV 1.88, `cargo publish --dry-run` 54 files / 588.9 KiB; `scripts/verify-claims` from a clean checkout passed all 13 suites, `lib/zip_corpus` included. CI green, tag `v0.7.12`, published through Trusted Publishing 2026-12-06 (599,936 bytes on crates.io, against 920 KiB on the branch before the allowlist), GitHub Release created.

**Explicitly out of scope for v0.7.12:** any change to the reader's code in `src/parse/zip.rs` (a corpus disagreement is a bug to fix in its own commit and listed here, not folded into the port), any change whose purpose is speed, and replacing `zip` with another ZIP crate such as `rc-zip`, which would trade one dependency for another without making the reference answers come from the real producers.

### Phase 7.13: GGUF PTQ1_0

**Goal:** Read `ggml_type` 143, `PTQ1_0`, which upstream `ggml` added at llama.cpp `dc93509` ([llama.cpp#29672](https://github.com/ggml-org/llama.cpp/pull/29672), merged 2026-12-14). Ships as **`v0.7.13`**, together with the `serde_json` floor already on `main` (`0cf931c`). Found by the weekly drift check, cleanly this time: its scheduled run of 2026-12-15 compared the snapshot with llama.cpp master `0da2b84` and reported exactly one new line, `GGML_TYPE_PTQ1_0 = 143`. A file holding the type is on the Hub already: `prism-ml/Ternary-Bonsai-2-27B-gguf` ships a 5.54 GiB `PTQ1_0` file, which `hf-fm` 0.14.0 (anamnesis 0.7.12) cannot even `inspect` (`unknown ggml_type discriminant 143`), as issue #15's file could not be.

**Design.**

- **`TQ1_0`'s packing at a group of 128.** A 28-byte block is `qs[24]` (five base-3 digits per byte), `qh[2]` (four per byte) and an `f16` scale, and decodes to `{-d, 0, +d}` at 1.75 bpw. Each digit goes through `TQ1_0`'s own `decode_pow3_ternary`; only the chunking differs, and the output order follows it: ggml walks `qs` in a 16-byte chunk and then an 8-byte one (its stages are `{32, 16, 8}`, and 24 bytes do not fill the 32 stage), each chunk emitting digit `n` of all its bytes before digit `n + 1`. The kernel runs on the 64/128-element runner `Q1_0` already uses and writes each chunk as rows of digits with iterators, so it needs neither an index per element nor `TQ1_0`'s `needless_range_loop` allowance. It has no per-tensor scale: a `.scale` beside a `PTQ1_0` weight is not folded.
- **Discriminant 143 is past the `0..64` that three exhaustiveness tests walked.** `ggml_type_tables_round_trip`, `inspect_index_is_dense_and_in_bounds` and `every_quantized_type_has_a_kernel` iterated `0..64`, so a type at 143 would have compiled without ever being reached by them (their counts would have caught it, not their walks). They walk `0..=255` now, as the snapshot test already did. 44 to 142, which upstream leaves unassigned, stay refused, 142 included: it is the `PQ2_0` that Prism's fork writes and upstream did not take ([llama.cpp#29077](https://github.com/ggml-org/llama.cpp/pull/29077) proposed both types and was closed), and the same Hub repository ships one.
- **Goldens from ggml's C at `dc93509`, and every earlier one re-checked there.** The C harness and the `gguf-py` pin move from `1b6935b` to `dc93509`. Between that merge and `master` on 2026-12-19 the type enum did not change, and `ggml-common.h` changed only in compiler pragmas and CUDA/SYCL macros.
- **Three fixtures, each with a job.** A seeded synthetic slice, on which ggml's C quantiser and `gguf-py`'s write the same bytes (upstream's PR claims it; the generator now holds it to it). A real slice, `output.weight` of `Ternary-Bonsai-2-27B` at revision `839bd57`, written by Prism's fork before the merge: every one of its `qs` and `qh` bytes is one a `PTQ1_0` encoder writes, so the file is consistent with the merged layout, not only decodable. And an exhaustive table, every `qs` and `qh` byte value under scales no quantiser writes (`±0`, subnormals, `±max`, `±inf`, `NaN`), which pins the arithmetic as well as the order: a zero digit must stay `0 × d`.

**Items** (on `phase-7.13-gguf-ptq1-0`, merged `--no-ff`):

- [x] **Parse and kernel.** The variant, its sizes, `GGUF_TYPE_COUNT` 36 → 37; the three walks widened to `0..=255`; the snapshot regenerated from `dc93509`; `tests/gguf_new_types.rs` walks 143 through every entry point and refuses 36, 44, 142, 144 and 255. The kernel on the 128-element runner, `#[inline(never)]` as a precaution; bench arms in `benches/ab.rs`, and the paired no-regression check against `0cf931c`: inlined, `gguf_q2_0` and `gguf_f8_e4m3` read +0.46 % and +1.00 %, under the harness's ~2 % floor, and +0.34 % and +0.11 % out of line, the kernel's own arms not moving ([Experiment 22](docs/perf-experiments.md)): **`f440fc0`**
- [x] **Canonical fixtures.** The C harness and the `gguf-py` pin at `dc93509`; the synthetic, real and exhaustive fixtures, 0 ULP in `BF16` and bit for bit in `F32`; mutation-checked (chunks swapped, digits byte-major, `qh` bytes swapped, a zero digit written as `+0.0`, the last caught only by the exhaustive fixture); all 31 earlier `GGUF` goldens re-decoded by the C at `dc93509`, equal bit for bit: **`808d078`**
- [x] **Panic-freedom battery.** Crafted type-143 files (whole, all bits set, half a block, data cut short, beside a `.scale`), the kernel called with lengths and counts that disagree around its 28-byte block, and a planted panic caught by three of the battery's tests: **`6b5810a`**
- [x] **Fuzz campaign.** The five `GGUF`-reaching targets seeded with type 143, alone and beside a `.scale`, about 19.6 M executions, clean: **`d39473b`**
- [x] **Docs.** CHANGELOG (**`f440fc0`**, **`808d078`**) and this roadmap (**`8794363`**); README, validation, FAQ, the `GGUF` sourcing reference, the tests, benches and fuzz READMEs, [Experiment 22](docs/perf-experiments.md), `verify-claims`, and a `dequant_gguf_ptq1_0` group in `benches/dequant.rs` (40 ids). The speed table was re-measured in full on 2026-12-19 rather than patched, the machine having drifted since 2026-11-07 (anamnesis +6.4 % median, `gguf-py` +5.9 %); `PTQ1_0` reads 10.4 µs against `gguf-py`'s 501.9 µs on the real slice (48.3×) and 10.5 against 293.7 on the synthetic one (28.0×): **`d39473b`**
- [x] **Release.** Branch merged `--no-ff` (`f497def`). A changelog fix first (`39e24d0`: `serde_json`'s three advisories named from the advisory database, none reachable from anamnesis's own graph). The bump commit (`7f8c5e4`) sets `Cargo.toml` to `0.7.13`, takes `rustix` 1.1.6 for RUSTSEC-2026-0486 (the lockfile's only other change, edited by hand so that `windows-sys` users stay at 0.61.2), dates the CHANGELOG and rotates the README banner. The release gauntlet clean on stable 1.100.1 (846 tests) and MSRV 1.88, `cargo publish --dry-run` 54 files / 593.3 KiB, `scripts/verify-claims` from a clean checkout passed all 13 suites. CI, ThreadSanitizer, Dependencies and CodSpeed green; tag `v0.7.13`, published through Trusted Publishing 2026-12-19 (604,447 bytes on crates.io), GitHub Release created.

**Explicitly out of scope for v0.7.13:** writing `PTQ1_0` into a `GGUF` ([Phase 8.5](#phase-85-lethe-encode-completion) Step 6d), and `PQ2_0` (142) until upstream defines it.

### Phase 8: Python Bindings (PyO3)

**Goal:** Expose anamnesis to the Python ecosystem via `pip install anamnesis-quant` (see Step 0 for why the distribution name differs from the crate). Phases 1–7 give anamnesis the fastest dequantization (2.7–54× vs PyTorch), the fastest NPZ parser (17.7× vs npyz), PyTorch `.pth` parsing, GGUF support, BnB encoding, the `convert()` pipeline scaffold, and — from the immediately preceding [Phase 7](#phase-7-cpu-simd-pass) — multi-threaded dequant whose ~3–4× speedup **survives wheel distribution** (threads work regardless of the wheel's `target-cpu`, unlike compile-time SIMD). Python bindings multiply the audience by ~100×, replacing ad-hoc dequantization scripts across the ML community. By shipping after the format conversion scaffold, `pip install anamnesis` exposes `convert()` from day one; the remaining encode-side targets (GGUF / FP8 / IQ / TQ / MXFP4) light up at v0.8.5 / Phase 8.5 through the same Python API once those kernels land.

**Approach:** Use [PyO3](https://pyo3.rs/) + [maturin](https://github.com/PyO3/maturin) to build a native Python extension. The Python API should mirror the Rust library API closely: `parse()`, `inspect()`, `remember()`, `convert()`, `parse_npz()` (on `forget()`, see the prerequisite audit below — it does not exist yet). Returns NumPy arrays (via `numpy` interop) or raw bytes, following the ownership / `BF16` contract frozen in [Phase 6.13](#phase-613-python-readiness-hardening) Step 4 **and restated for the caller-chosen dtype in [Phase 7.4](#phase-74-caller-chosen-output-dtype-remember-path)**. Ships as a wheel on PyPI.

**Prerequisite audit (performed 2026-08-15, immediately after the v0.7.4 release).** Phase 6.13 was explicitly a Python-readiness phase, and its guarantees were re-verified green against the released tree rather than assumed:

| Prerequisite | Where it lives | Verified by |
|---|---|---|
| `[profile.python]`, `panic = "unwind"` | `Cargo.toml` | `tests/panic_profile.rs` (3) |
| Copy-based, mmap-free parse paths (no uncatchable `SIGBUS`) | `parse_bytes` / `parse_*_from_reader` | `tests/parse_owned_path.rs` (11) |
| Owned extraction outlives a dropped `Parsed*` | `Cow::into_owned` on every borrow path | `tests/python_ownership_contract.rs` (4) |
| Never panics on hostile input | every parse entry point | `tests/no_panic.rs` (8) + `tests/fuzz_regressions.rs` + `cargo fuzz` |
| Error hierarchy to map onto | `Parse`, `Unsupported`, `LimitExceeded`, `DisallowedGlobal`, `Cancelled`, `Io` | all six in `src/error.rs`, with the frozen Python table and (since v0.7.8) the `Parse` versus `Io` contract |
| `ParsedModel: Sync` (needed to release the GIL and still thread) | `src/model.rs` | `tests/parallel_contract.rs` |
| Caller-chosen output dtype on **both** paths | `TargetDtype`, `ConvertOptions::with_output_dtype` | v0.7.3 + v0.7.4 |

**Two gaps the audit found, both of which change this phase's scope:**

1. **`ParsedModel::forget()` and `TargetKernel` do not exist.** The encode surface today is free functions (`encode_bnb4`, `encode_bnb_int8`, `write_bnb_nf4_safetensors`, …) plus `ConvertTarget::BnbNf4` on the `convert` path. [Phase 8.5](#phase-85-lethe-encode-completion) step 7 says it will *extend* a `forget()` dispatch "introduced in Phase 5" — Phase 5 introduced neither. Each phase assumed the other had built it. Resolved below by making the decision explicit rather than by inheriting a non-existent API.
2. **This phase's bullets predated v0.7.3 / v0.7.4** and described a `BF16`-only world in which `ml_dtypes` is the main path. That is now inverted: a caller asks for `f32` and needs no optional dependency at all, which was the entire payoff the 7.3 / 7.4 pair was meant to buy. The bullets below are rewritten accordingly.

**A later audit, 2026-08-20 against `31cb17e`, found ten more, and they are not in this phase.** Where the 2026-08-15 audit and the external 2026-08-17 one both checked *hardening* prerequisites and found them green, the third checked the **shape of the public API** this phase has to mirror, and found it grew per-format: `GGUF` `remember` exists only inside the CLI, `NPZ` has no bytes or reader parse, a dequantised-size estimate exists for one format in four, twenty returned structs cannot grow a field without a breaking change, and nothing can be cancelled once the GIL is released. All ten ship first, as [Phase 7.6](#phase-76-api-parity-before-the-bindings) / `v0.7.6`, for the reason this phase's own encode-surface bullet gives: Rust API decided under Python deadline pressure is how a PyPI signature goes wrong permanently. **Read that phase before starting Step 0** — items 2, 5, 6 and 7 there settle questions several bullets below currently assume are already settled.

**Re-read at the v0.7.8 close-out (2026-09-26): what has been settled since the bullets below were written.** Phase 7.6 shipped the API parity this phase assumed, so read these facts over the bullets rather than the bullets alone:

- **`inspect()`:** every format, not just safetensors, has a dtype-aware `_with_options` inspect behind the sealed `InspectSummary` trait, and `InspectOptions` carries `ParseLimits` as well as the output dtype.
- **Hardening:** a `CancelToken` exists and is polled once per tensor; releasing the GIL should come paired with wiring it to `KeyboardInterrupt`, which is the `Cancelled` row of the frozen exception table in `src/error.rs`. That file also now states which faults are `Parse` (`ParseError`) and which `Io` (`OSError`).
- **Entry points:** `detect_format` / `Format` are public, `parse_npz_bytes` / `parse_npz_from_reader` exist, and `GGUF` `remember` is a library operation.

**Carried into the API freeze from the close-out audit** (breaking, or new API, so deliberately not done in a patch release). Each one is a place where `src/python.rs` would otherwise become a third copy of something:

1. No library-level format dispatch: the `match detect_format` for parse / inspect / remember lives only in `src/cli.rs`. Add `inspect_path` / `remember_path` so the CLI and the binding share one.
2. Two dtype vocabularies: `RememberOptions` / `InspectOptions` take `TargetDtype`, `ConvertOptions::with_output_dtype` takes `Dtype` (15 variants, rejected at run time). Converge on `TargetDtype`.
3. Ten `*_to_bf16` wrappers duplicate the generic entry points. Bind only the generic form; consider `#[deprecated]` at 0.8.
4. Three spellings of `.pth` to safetensors (`pth_to_safetensors`, `ParsedPth::to_safetensors`, `convert`). Pick one for the binding.
5. Format asymmetries: path-based inspect only for `NPZ`, front matter only for `GGUF` and `.pth`, `parse_npz*` returning a bare `HashMap`, `ParsedGguf::tensors()` skipping silently where `ParsedPth::tensors()` returns `Result`, `_with_limits` versus `_with_options`, and `GgufTensorInfo::byte_len` an always-`Some` `Option<u64>`.
6. `lethe::round_trip` exports two panicking test helpers, always on. Move them behind `cfg(test)` or a `testing` feature; never bind them.
7. CLI helpers in the public API (`parse_gguf_kv_arg`, `parse_gguf_metadata_json`) and the BF16-only `convert::derive_output_path`.
8. `OutputElement` exposes kernel plumbing (`write_scratch`, `split_tiles`, `write_tile`, `Tile`) on a sealed trait.
9. No progress hook on `GGUF` `remember` (additive; could ship any time).
10. A `DEFLATE` `data.pkl` inspects successfully and fails every parse path. Decide one behaviour.

**Added by the Phase 8 readiness review (2026-09-26)**, after the small non-breaking findings were fixed in v0.7.8 (cancellation on every `convert` input, worker panics re-raised, bounded pickle error messages, 32-bit builds, wider contract tests):

11. No public, owned, per-tensor result for `remember`: `ParsedModel::remember_to_bytes` returns a whole serialised file, the mixed-dtype per-tensor form lives in the `pub(crate)` `convert` hub, and `ParsedModel` has no raw tensor accessor. A `remember()` returning NumPy arrays needs one (new API).
12. `resolve_ollama_model` reads `OLLAMA_MODELS` and the home directory at call time; with the `GIL` released, a Python thread writing `os.environ` races libc. Call it with the `GIL` held, or add a variant taking the root.
13. Each call spawns up to `min(cores, 4)` workers, so N concurrent Python calls use 4N threads. Expose `threads=` and document it.
14. `format_bytes` (a CLI display helper) sits in the crate root; do not bind it.

- [ ] **Step 0 — write the pitch, before any code and before the API decisions** (`docs/python-pitch.md`, ~half a page) — **this is deliberately the first bullet, and the ordering is the point.** Every other phase in this roadmap starts with code because the audience was already known: Rust consumers with a problem anamnesis uniquely solves. Phase 8 does not have that luxury, for a reason recorded plainly below. The pitch must answer four questions in a form a stranger can read in a minute: **who is this for, what problem do they have today, what do they type, and why not just use Python.**

  **Why it gates the API rather than describing it.** The very next bullet is an irreversible decision about the encode surface, and it cannot be made sensibly in the abstract: "convert models in my pipeline" and "load quantised weights into NumPy" are different products implying different signatures. Positioning first, signature second. A pitch is a paragraph you rewrite for free; a published PyPI signature is permanent.

  **The load-bearing caution: the Rust argument does not transfer.** [`docs/rust-ecosystem-comparison.md`](docs/rust-ecosystem-comparison.md) establishes that anamnesis is *unique* in Rust — and it excludes Python tooling **by design**, in its own Scope line. On PyPI the competition is `bitsandbytes`, `GPTQModel`, `AutoAWQ` and `gguf-py`: all of which exist, work, and are what people already have installed. **Phase 8 moves anamnesis from "the only option" to "a better option", which is a bigger market and a harder sell.** Do not reuse the matrix's framing; it will read as a Rust-crate argument to a Python audience and land as nothing. Build the pitch on the three things that survive the move:
  - **One API across five families** (`FP8` / `GPTQ` / `AWQ` / `BnB` / `GGUF`) instead of four libraries with four conventions.
  - **Measured speed against the tool they would otherwise use** — 2.7–54× vs PyTorch CPU, 1.11–6.75× vs the closest Python default on `convert`. Benchmarked against the real alternative, not a strawman.
  - **Exactness, stated as the counterintuitive fact it is:** anamnesis on CPU is bit-identical to `bitsandbytes`' **CUDA** kernel, whose own **CPU** kernel double-rounds and diverges by 1 `ULP` on ~19 % of elements. *GPU-kernel-exact results without a GPU*, and more exact than the reference library's own CPU path. This is measured and committed (`tests/fixtures/bnb_reference/generate_bnb.py`), and it is the single most attention-earning claim available.

  **Pre-empt the CPU perception problem explicitly.** An ML audience reads "CPU-only" as "slow" regardless of workload shape, so the pitch must say why it is a design choice: dequantisation is **memory-bandwidth-bound, not compute-bound** (Experiments 10, 11, and v0.7.4's 2.03×-vs-3.75× threading result all measure this), the dataflow is disk → RAM → disk so a GPU round trip adds PCIe transfers that typically cost more than the arithmetic they accelerate, VRAM is the binding constraint anyway (a 70B model at `F32` is ~280 GB, more than any single GPU), and a CPU-only wheel installs on every runner, container, laptop and ARM Mac with no CUDA matrix. Note the coherence rather than leaving it to look accidental: the one place a GPU genuinely helps is calibration-based encode (`GPTQ`/`AWQ` Hessians and activation statistics), which [Phase 8.5](#phase-85-lethe-encode-completion) already puts out of scope for exactly that reason. Left implicit, "CPU-only" reads as an apology instead of a decision.

  **Distribution name, decided 2026-08-15: `anamnesis-quant`** (import `anamnesis_quant`). Not a preference — **`anamnesis` is already taken on PyPI** (v1.0.4, "Object serialisation to/from HDF5 and via MPI"), as are `lethe` and `amn`, so a distinct distribution name is forced. `anamnesis-quant` keeps the brand, avoids shadowing the existing package, and buys the search term users actually type; `-py` / `-pyo3` suffixes were rejected as implementation details with no keyword surface. The Rust crate keeps the name `anamnesis` unchanged.

  The output is the file the wheel ships as its README and PyPI `long_description`, so it is written once and reused rather than restated — **commit**
- [ ] **Decide the encode surface before any binding is written** — the audit above found no `forget()` to bind. Three options, and the choice is load-bearing because PyPI punishes signature churn far more than crates.io does: **(a)** build `ParsedModel::forget(TargetKernel)` now, in Rust, and bind it (moves Phase 8.5 step 7's dispatch work forward into this phase); **(b)** bind only `convert(..., target="bnb-nf4")`, which is the encode path that genuinely ships today, and add `forget()` to Python at v0.8.5 alongside the kernels that make it worth having; **(c)** bind `forget()` now with a deliberately narrow `kernel="bnb-nf4"` argument, accepting that every 8.5 kernel widens the accepted value set but never changes the signature. **Recommendation: (c)**, because it is the only one that neither invents Rust API under Python deadline pressure nor forces a breaking change at v0.8.5 — a widening enum of accepted strings is additive. Whichever is chosen, record it here and fix [Phase 8.5](#phase-85-lethe-encode-completion) step 7's claim that Phase 5 introduced the dispatch — **commit**
- [ ] PyO3 module scaffold (`src/python.rs`) — feature-gated behind `python`; `crate-type = ["cdylib", "rlib"]` (the `rlib` so the existing Rust test suite still links against the same crate) — **commit**
- [ ] `parse_npz()` binding — returns `dict[str, NpzTensor]` with NumPy-compatible arrays — **commit**
- [ ] Safetensors `parse()` + `inspect()` bindings — `inspect()` takes the **output dtype** and returns the estimate for *that* width, mirroring `InspectOptions::with_output_dtype` (v0.7.4). This is not cosmetic: `dequantized_size` feeds the [Phase 6.8](#phase-68-untrusted-input-resource-governance) inspect-before-parse gate, and a `BF16` estimate understates an `f32` request by exactly 2×. v0.7.4 shipped that very bug in the CLI (`amn remember --to f32` reported the `BF16` size) and fixed it; do not reintroduce it in Python. The returned object must also carry the dtype the figure assumed, so a number can never be read without its width — **commit**
- [ ] **`remember()` / `convert()` bindings, with the output dtype as a first-class parameter** — `remember(path, to="bf16"|"f32"|"f16")` and `convert(path, to=<format>, out_dtype=...)`, matching the Rust spelling on each path (`--to` selects a dtype on `remember` because there is no format to choose; `--out-dtype` on `convert` because `--to` is already the format). The returned array's dtype must reflect what was **actually produced**, never a fixed assumption. Passthrough tensors keep their source dtype, so a `remember()` result is legitimately a **mixed-dtype mapping** and the binding must surface it as such rather than flattening it — flattening would either invent precision or discard it. No "give me whatever is cheapest" mode: the caller chooses, or gets the documented `bf16` default — **commit**
- [ ] **Hardening for untrusted input (binding-specific) — wiring the [Phase 6.13](#phase-613-python-readiness-hardening) core into PyO3:** map each `AnamnesisError` variant to its Python exception (`ParseError` / `UnsupportedError` / `LimitExceededError` / `SecurityError` / `OSError`) per the 6.13-frozen hierarchy, so a multi-tenant backend distinguishes *413* (limit hit) from *400* (malformed) from a flagged hostile pickle — never a dead worker; route the binding's untrusted entry through 6.13's copy-based `parse_*_from_reader` (no mmap → no uncatchable `SIGBUS`) and build the `cdylib` with `panic = "unwind"` (6.13 Step 3); expose `inspect()` prominently as the recommended *first* call (the [Phase 6.8](#phase-68-untrusted-input-resource-governance) inspect-before-parse policy gate) and surface `ParseLimits` to Python callers; **release the GIL** during large `parse`/`remember`/`convert` so one tenant's parse does not stall others; add a binding-level fuzz/smoke test asserting *malformed bytes → Python exception, never a process exit*. — **commit**
- [ ] **Wheel baseline / multiversioning decision — `x86-64-v3` primary + SSE2 fallback:** a PyPI wheel cannot use `target-cpu=native`, so a default x86-64 wheel ships the SSE2 baseline and loses the AVX2 throughput the headline numbers are measured at. Build the **primary x86-64 wheel for the `x86-64-v3` micro-architecture level** (`-C target-cpu=x86-64-v3` → AVX2 / FMA / BMI via auto-vectorisation across *every* kernel, not just the Phase 7 pass-2 writer), and ship a **second `x86-64-v1` (SSE2) fallback wheel** for pre-2013 CPUs; document the support policy ("requires AVX2; SSE2 fallback wheel available") in the README and wheel metadata. Note Phase 7 shipped **multi-threading, not a runtime SIMD dispatcher** (explicit SIMD measured null — Experiment 10), so the SSE2 fallback wheel gets **no auto-AVX2 rescue** on vectorisable code — it is simply slower there. What *does* carry across every wheel is the **~3–4× threading win**, which is independent of `target-cpu`, so even the v1 fallback wheel gets the phase's headline speedup. **ARM / aarch64** wheels need no special handling — NEON is baseline in aarch64, so auto-vectorisation applies automatically and the threading win is architecture-independent.

  **Qualify the threading number before repeating it on PyPI.** The "~3–4×" is measured on the `remember` path and holds there (CodSpeed, v0.7.4: `remember_bf16_whole_model` 78.17 → 20.83 ms, **3.75×**). It does **not** hold end-to-end on `convert`: the same run measured `convert_gguf_to_safetensors` at **1.00×** from 1 to 4 threads (167.60 → 168.41 ms), where [Experiment 12](docs/perf-experiments.md) recorded 1.26–1.36× locally. The likely cause is that the output write is ~60 % of that path's wall clock (Amdahl) and CI storage is slower still, but it is unexplained rather than explained. **Resolve it or qualify Experiment 12 before a PyPI page advertises a single blended figure**, and note the third case while you are there: `F32` scales at only **2.03×** against `BF16`'s 3.75×, because twice the output bytes hits the memory-bandwidth ceiling sooner. One number does not describe all three paths — **commit**
- [ ] `maturin` build config, PyPI packaging, CI workflow — the wheel build selects `--profile python` (`panic = "unwind"`), which `tests/panic_profile.rs` already guards; a wheel built on `release` would be an uncatchable-abort regression that no Rust test can see, so assert the profile in the workflow itself — **commit**
- [ ] **Python test suite — validate against the same fixtures the Rust suites use, at every output dtype** — the cross-validation corpus lives in `tests/fixtures/` and is **excluded from the published crate** (it ships via the GitHub Release per tag), so the Python tests run from a repo checkout, not from an installed wheel. Assert the three properties the Rust side already pins, now through the binding: output dtype is what was requested; passthrough tensors keep their source dtype; output is byte-identical across thread counts. Add the binding-level hostile-input smoke test (malformed bytes → Python exception, **never** a process exit) called for in the hardening step. **Needs `ml_dtypes` installed** to exercise the `bf16` return path — it is absent from the current dev environment, so add it to the Python dev requirements rather than discovering it mid-step — **commit**
- [ ] **Reference docs — Python FAQ section + `pip`-to-NumPy tutorial (mirroring [hf-fetch-model](https://github.com/mi-for-the-rust-of-us/hf-fetch-model)'s `docs/` system).** *This is the second half of a split: the **positioning** half is Step 0 and lands first, because it gates the API; what remains here is reference material, which can only be written once the API exists.* Do not restate the pitch — link it, and cover what it deliberately omits. Add a **Python section** to `docs/FAQ.md` (install; *"why is the wheel slow on my old CPU?"* → the `x86-64-v3` + SSE2-fallback policy from the wheel-baseline step; which exception to catch, per the [Phase 6.13](#phase-613-python-readiness-hardening) `ParseError` / `LimitExceededError` / `SecurityError` hierarchy; **which dtype to ask for, and why `ml_dtypes` is usually unnecessary**) plus a `docs/tutorials/` walkthrough (`pip install` → `inspect()` at the width you intend → first dequantized NumPy array).

  **The `ml_dtypes` framing is inverted from what this bullet originally said**, and the inversion is the point of the 7.3 / 7.4 pair. The old plan promised an entry on *"how to get a `bf16` NumPy array via `ml_dtypes`"*, written when `BF16` was the only thing a dequantising call could return. Post-v0.7.4 the primary answer is that a NumPy user asks for `f32` and gets a native `np.float32` array with **no optional dependency at all**; `ml_dtypes` is the niche path for callers who specifically want `bfloat16` back, and the no-silent-widening rule still forbids upcasting behind their back. Lead with the choice, not with the workaround. Reuse the [Choosing an output dtype](docs/tutorials/choosing-an-output-dtype.md) tutorial v0.7.4 shipped rather than restating it: the Python chapter should link it and cover only what differs (NumPy dtype mapping, the `ml_dtypes` fallback, the mixed-dtype dict a `remember()` returns). Built on the `docs/python-interop.md` design note from [Phase 6.13](#phase-613-python-readiness-hardening) Step 4, and reusing the FAQ/tutorial conventions (`STYLE CONVENTIONS` block, freshness marker, 30-second answer, bash + PowerShell commands) the sibling hf-fetch-model docs already follow. *(The general `docs/FAQ.md` + `docs/tutorials/` scaffold for Rust/CLI users lands earlier as a non-versioned docs chore; this step adds the Python chapters.)* — **commit** — **PUSH**

**Deliverable:** `anamnesis` v0.8.0 — **`pip install anamnesis-quant`** works, with a pitch that states who it is for before it states what it does, the full conversion matrix exposed, the **caller-chosen output dtype on both the `remember` and `convert` bindings** (so a NumPy user gets a native `np.float32` array with no optional dependency), an `x86-64-v3` wheel that delivers the advertised AVX2 throughput (SSE2 fallback wheel for older CPUs), and Python user docs (FAQ section + `pip`-to-NumPy tutorial). — **PUSH + tag `v0.8.0`**

**New dependencies:** `pyo3`, `numpy` (PyO3 interop), feature-gated behind `python`. The Python-side `ml_dtypes` is **optional and no longer on the common path**: since v0.7.4 a caller who wants a native NumPy dtype asks for `f32` or `f16` up front, and `ml_dtypes` is needed only to return `bfloat16` itself. It remains a dev-requirement for the test suite, which must still exercise that path.

**Explicitly out of scope for v0.8.0:**

- **Zero-copy arrays.** [`docs/python-interop.md`](docs/python-interop.md) defers them deliberately: a NumPy `base` `PyCapsule` holding the owning `Parsed*` is a real copy-elision win and a use-after-free footgun if the lifetime wiring is ever wrong. First wheel copies; zero-copy is a later opt-in, never the default.
- **Encode kernels beyond `BnB`.** They land at [Phase 8.5](#phase-85-lethe-encode-completion) and light up through whatever encode surface the first bullet settles on, without a signature change.

### Phase 8.5: Lethe Encode Completion

**Goal:** Close the encode-side coverage gap left by Phase 5's narrow first cut. `v0.5.0` ships **BnB** encode (`NF4` / `FP4` / `INT8`) plus the round-trip validation harness; this phase extends that harness to every other codebook-style kernel family already supported on the decode side: **FP8** (Phase 1), **GGUF legacy block** + **K-quants** (Phase 4), and **GGUF IQ-quants** + **TQ** + **MXFP4** (Phase 4.5) + **NVFP4** / **Q1_0** / **Q2_0** (Phase 7.10). After this release, anamnesis can encode into every block-quant format it can decode — closing the loop that the Phase 6 conversion matrix opened against the BnB-only encode side, and giving Phase 8's Python bindings a complete encode surface.

**Approach:** Mirror the Phase 4 / Phase 4.5 playbook on the encode side. Every kernel here is a codebook-LUT inversion (find the nearest entry in a fixed table) plus a per-block scale derivation (per-row absmax, per-block max, or sub-block stats). The encode loop body is structurally identical across families; only the codebook constants and the per-block scale formula differ — exactly the same pattern that justified collapsing six decode-kernel families into Phase 4.5.

Each kernel reuses the round-trip harness from Phase 5 (`lethe::round_trip`, today `assert_bnb4_decode_encode_round_trip` / `assert_bnb_int8_decode_encode_round_trip`, generalised as each family needs it) (the codebook itself is the oracle for codebook-LUT kernels — no external Python reference needed for the round-trip). Each kernel ALSO ships a cross-validation test against the same Python reference used on the decode side: `gguf.quants.quantize()` for the GGUF families (legacy block, K-quants, IQ, TQ, MXFP4), and `torch.float8_e4m3fn` / `torch.float8_e5m2` casts for FP8. Fixtures are the existing `bartowski/...` GGUF slices and the seven FP8 model slices from Phase 1 — no new downloads.

**Why now (not earlier):** sequencing this *after* Phase 8 means the full `parse → remember → forget → convert → bind` chain has already been validated end-to-end through Python on a single quant family (BnB). Architectural mistakes in `lethe/` would have been caught by then. Phase 8.5 is then a focused encode-completion sweep against a stable architecture rather than co-evolving with one.

- [ ] **Step 1 — `FP8` encode (`E4M3` + `E5M2`, per-tensor / per-channel / fine-grained block schemes)** (`src/lethe/fp8.rs`) — three encode flows mirroring the v0.1.0 decode kernels: per-tensor (single scale), per-channel (one scale per row, `[N,1]`), and fine-grained 128×128 block scales. For each scheme, `scale = absmax / fp8_max` at the appropriate granularity, divide and round-to-nearest-even via `float8::F8E4M3::from_f32` (and `F8E5M2::from_f32` for the E5M2 variant). The round-trip harness asserts `decode(encode(x)) ≈ x` to within FP8 representation error (FP8 is lossy by construction); the *re-encode* path on the existing 7 FP8 fixtures DOES require bit-exactness — `encode(decode(q)) == q` once the scales stabilise. Cross-validation against `torch.float8_e4m3fn` cast on 256×256 slices from the existing `Llama-3.2-1B-Instruct-FP8`, `Qwen3-1.7B-FP8`, and `EXAONE-4.0-1.2B-FP8` fixtures. ~600 LOC, ~3 effort units — **commit**

- [ ] **Step 2 — GGUF legacy block encode (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`)** (`src/lethe/gguf_legacy.rs`) — six encode kernels for the 32-element legacy block family. Per-block absmax → `d` (block scale); divide and round each element to the nearest signed integer in the block-type's bit width; pack low/high nibbles for the 4-bit and 5-bit variants exactly inverting the decode-side unpack. `Q*_1` variants additionally derive `m` (block min) for asymmetric quantisation, mirroring the `(scale, min)` pair the decode side reads. Reuses the legacy-block runner that Phase 4 introduced (`run_legacy_kernel`) on the encode side. Cross-validation against `gguf.quants.quantize()` on the same `bartowski/SmolLM2-135M-Instruct-GGUF` slices used for decode-side validation. ~800 LOC, ~4 effort units — **commit**

- [ ] **Step 3 — GGUF K-quants encode (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`)** (`src/lethe/gguf_kquants.rs`) — six encode kernels for the 256-element super-block family. Per-block absmax → top-level `d`; per-sub-block `(scale, min)` derivation matching the decode-side `get_scale_min_k4` 6-bit packed-scale layout. `Q3_K` requires the inverse of the `kmask1`/`kmask2` permute (`q3_k_pack_scales` mirroring the existing `q3_k_unpack_scales`); a private `#[inline]` helper with its own unit tests, same pattern as the decode side. Reuses every constant table already ported from `ggml-common.h`. Cross-validation against `gguf.quants.quantize()` on the existing `bartowski/TinyLlama-1.1B-Chat` and `SmolLM2-135M-Instruct` slices. ~1200 LOC, ~5 effort units — **commit**

- [ ] **Step 4 — IQ4 + IQ2 family encode (`IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`)** (`src/lethe/gguf_iq.rs`) — five codebook-LUT encode kernels. `IQ4_NL` / `IQ4_XS` walk the 16-entry `kvalues_iq4nl` codebook finding the nearest signed value per element, then pack into the existing low/high-nibble layout. `IQ2_XXS` / `IQ2_XS` / `IQ2_S` walk the 256 / 512 / 1024-entry signed-vector grids (`IQ2XXS_GRID`, `IQ2XS_GRID`, `IQ2S_GRID`) finding the nearest 8-element signed-vector entry per source chunk, then pack the index plus the matching `ksigns_iq2xs` sign mask into the block's `qs` / `qh` / `scales` fields. Lattice search is the new primitive; a single `nearest_signed_vector_index` helper covers all three IQ2 variants by varying grid size. Cross-validation against `gguf.quants.quantize()` on the existing `bartowski/Mistral-7B-Instruct-v0.3-GGUF` slices. ~1500 LOC, ~7 effort units — **commit**

- [ ] **Step 5 — IQ3 + IQ1 family encode (`IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ1_M`)** (`src/lethe/gguf_iq.rs`) — four codebook-LUT encode kernels with two new wrinkles. `IQ3_XXS` / `IQ3_S` reuse the lattice-search helper from step 4 against the 256-entry `IQ3XXS_GRID` and 512-entry `IQ3S_GRID`; `IQ3_S` additionally inverts the unusual odd-integer scale formula `d × (1 + 2·nibble)` and the low/high nibble pairing across two consecutive sub-blocks. `IQ1_S` / `IQ1_M` use the 2048-entry `IQ1S_GRID` plus the `±IQ1S_DELTA = 0.125` *additive* bias — encode subtracts the bias before nearest-grid lookup, instead of IQ2/IQ3's multiplicative ±1 sign. `IQ1_M`'s scattered-`f16` super-scale layout (no top-level `d`) requires the inverse pack of the four-byte `scales[8]`-as-`f16` reconstruction. Cross-validation on the existing `bartowski/Mistral-7B-Instruct-v0.3-GGUF` slices (`IQ3_XXS` and `IQ3_S` ride the same shared file as decode-side step 3; `IQ1_S` / `IQ1_M` use their dedicated fixtures). ~1300 LOC, ~6 effort units — **commit**

- [ ] **Step 6 — TQ + MXFP4 encode (`TQ1_0`, `TQ2_0`, `MXFP4`)** (`src/lethe/gguf_tq.rs` + `src/lethe/mxfp4.rs`) — three encode kernels sharing the synthetic-fixture validation pattern the decode side established for the same kernels. **TQ:** per-block absmax → `d`; map each element to `{-1, 0, +1}` via threshold `d/2`; for `TQ1_0` re-pack five ternaries per byte using base-3 multiplication (inverse of the `pow3` decode trick); for `TQ2_0` re-pack four ternaries per byte using plain 2-bit packing. **MXFP4:** per-block absmax → `e: u8` (E8M0 byte exponent) via a new `f32_to_e8m0_half` helper (inverse of the existing `e8m0_to_fp32_half`); divide each element by the half-scale, find nearest entry in the 16-entry signed `K_VALUES_MXFP4` codebook, pack low/high nibbles. Reuses the `run_legacy_kernel` outer-loop runner. Synthetic-fixture cross-validation against `gguf.quants.quantize()` (Python supports both, mirrors Phase 4.5 step 5/6). ~600 LOC, ~3 effort units — **commit**

- [ ] **Step 6b: `NVFP4`, `Q1_0` and `Q2_0` encode** (`src/lethe/nvfp4.rs` + `src/lethe/gguf_legacy.rs`), added by [Phase 7.10](#phase-710-gguf-nvfp4-q1_0-and-q2_0-issue-15) when the decode side learned the three types upstream `ggml` introduced in 2026. **`NVFP4`:** per 16-element sub-block, derive a `UE4M3` scale from the sub-block absmax and map each element to the nearest entry of the doubled `E2M1` codebook `MXFP4` already uses, then pack with the per-sub-block nibble order (low nibbles at `j`, high at `j + 8`) that the decode kernel inverts. **`Q1_0` / `Q2_0`:** an `f16` scale per 128- / 64-element block and a 1- or 2-bit code per element, packed least significant first. **Reference:** `ggml-quants.c::quantize_row_{nvfp4,q1_0,q2_0}_ref`. `gguf-py` implements none of the three quantizers, so the cross-validation oracle is ggml's own C, through the harness Phase 7.10 built for the decode fixtures (`tests/fixtures/gguf_reference/ggml_ref/`).

- [ ] **Step 6c: `F8_E4M3` emit**, added by [Phase 7.11](#phase-711-gguf-f8_e4m3). The `GGUF` writer learns `ggml_type` 43 in both directions it can arise: a hub `F8E4M3` tensor (from a safetensors `FP8` checkpoint) is a lossless byte copy when it carries no scale, and `F32` / `BF16` / `F16` input encodes through `E4M3FN` round-to-nearest-even with saturation to ±448 and `NaN` → `0x7F`. **Reference:** `ggml-impl.h::ggml_fp32_to_f8_e4m3` through `quantize_row_f8_e4m3_ref`, cross-validated through the `ggml_ref` harness on the exhaustive code table and a seeded `F32` slice. The scale question for a scaled safetensors `FP8` tensor (fold it into the values, or refuse) is decided in this step, not assumed.

- [ ] **Step 6d: `PTQ1_0` encode**, added by [Phase 7.13](#phase-713-gguf-ptq1_0). Per 128-element block, `d` is the absolute maximum as `f16`; each element rounds `x / d` to `{-1, 0, +1}`, and the digits are packed five per `qs` byte over a 16-byte and an 8-byte chunk and four per `qh` byte, most significant first, each byte stored as `⌈q · 256 / 243⌉`. **Reference:** `ggml-quants.c::quantize_row_ptq1_0_ref`. `gguf-py` implements the same quantiser and writes the same bytes (checked on Phase 7.13's synthetic fixture), so both oracles are available.

- [ ] **Step 7 — `forget()` dispatch + `forget` CLI subcommand + cumulative cross-validation** (`src/lib.rs` + `src/cli.rs`) — **correction, found by [Phase 8](#phase-8-python-bindings-pyo3)'s prerequisite audit on 2026-08-15: neither `TargetKernel` nor `ParsedModel::forget()` exists.** Phase 5 shipped the encode *kernels* (`encode_bnb4`, `encode_bnb_int8`) and the `lethe::bnb_writer` surface, reachable from the high level only as `ConvertTarget::BnbNf4`; it never introduced a `forget()` dispatch for this step to extend. So this step **creates** that dispatch rather than widening it, unless Phase 8 already did so under its own first bullet — check there before starting. Introduce the `TargetKernel` enum and `ParsedModel::forget()` covering every kernel landed in steps 1–6, plus the `amn forget model.safetensors --to <kernel> -o out.gguf` CLI subcommand (alias `quantize`). The cross-validation suite is the cumulative roll-up of every per-step cross-validation test — bit-exactness contract holds at 0 ULP for the codebook-LUT kernels (steps 2–6) and within FP8 representation error for the FP8 path (step 1). Mirrors the v0.4.2 closeout step from Phase 4.5. ~300 LOC, ~2 effort units — **commit** — **PUSH + tag `v0.8.5`**

**Deliverable:** `anamnesis` v0.8.5 — Lethe encode completion. Every block-quant format anamnesis can decode out of can now also be encoded into. Combined with Phase 6's any-to-any conversion CLI and Phase 8's Python bindings, `pip install anamnesis-quant` ships a complete read/write/convert matrix for the GGUF + FP8 + BnB universe — the first time any tool, Rust or Python, has covered all three families end-to-end. — **PUSH + tag `v0.8.5`**

**New dependencies:** None. Reuses the `lethe/` namespace (introduced in Phase 5), the `gguf` and `bnb` feature gates, `half`, and `float8`. Codebook constants from Phase 4.5 are reused verbatim — encode-side helpers live alongside them in the existing `iq_grids` submodule.

**Explicitly out of scope:**

- **GPTQ encoding** — requires a calibration dataset and OBQ/Hessian-based weight optimisation. Calibration-aware quantisation is a fundamentally different architecture (gradient computation, per-layer quant search) and belongs in its own dedicated phase, not in the codebook-LUT family of Phase 8.5.
- **AWQ encoding** — same reason as GPTQ; needs activation statistics from a calibration loop.
- **Big-endian GGUF v3 emit** — mirrors the Phase 4.5 deferral on the decode side. No committed target.

### Phase 9: Emerging Quantization Formats

**Goal:** Extend coverage to newer quantization formats that currently have zero Rust implementations. Prioritized by ecosystem adoption (HuggingFace model count as of March 2026).

**Landscape (March 2026):**

| Format | HF Models | Ecosystem | Rust Status |
|--------|-----------|-----------|-------------|
| EXL2 | ~4,775 | ExLlamaV2-only (GPU, hobbyist/local) | None |
| HQQ | ~190 | Transformers, vLLM (calibration-free) | mistral.rs only (inference-coupled) |
| AQLM | ~120 | Transformers, vLLM (academic, sub-2-bit) | None |

**Note:** EXL2's successor (EXL3) is emerging. HQQ and AQLM have strong technical merits but very low adoption. These formats are monitored; implementation is deferred until adoption grows or a concrete downstream need arises.

- [ ] EXL2 dequantization — mixed-bitrate (2–8 bpw), ExLlamaV2 binary format — **commit**
- [ ] HQQ dequantization — half-quadratic quantization, 1–8 bit, calibration-free — **commit**
- [ ] AQLM dequantization — additive quantization, sub-2-bit with vector codebooks — **commit**
- [ ] Cross-validation for each format — **commit** — **PUSH**

**Deliverable:** `anamnesis` v0.9.0 — emerging format coverage. — **PUSH + tag `v0.9.0`**

### Phase 10: Streaming Output

**Goal:** Drop peak heap from `O(total_dequantised_size)` to `O(largest_tensor_BF16)` for whole-model dequantisation paths (`ParsedModel::remember` and the `amn remember model.gguf -o out.safetensors` CLI). Unblocks 70 B+ model conversion on commodity hardware (≤ 32 GB) where the current eager-buffering approach OOMs. This phase also completes the `remember_to_<destination>` family begun in [Phase 6.8](#phase-68-untrusted-input-resource-governance): it adds the streaming `remember_to_writer` and the per-tensor `remember_to_sink` (`RememberSink`), so an embedder like candle-mi can load a dequantised model with peak ≈ one tensor — the streaming complement to 6.8's eager `remember_to_bytes`.

**Background:** The dequantisation kernels already provide streaming entry points — [`dequantize_gguf_blocks_to_bf16`](src/remember/gguf.rs) is `O(one block)` per call, and the `FP8`/`GPTQ`/`AWQ`/`BnB` kernels emit one tensor at a time. The orchestrators do not stream: [`ParsedModel::remember_bf16_inner`](src/model.rs) accumulates every dequantised tensor's `Vec<u8>` into a `dequantized_data: Vec<(name, bytes, shape)>` and then hands all `TensorView`s to `safetensors::serialize_to_file` simultaneously. The same pattern lives in [`src/cli.rs::run_remember_gguf`](src/cli.rs). The `safetensors` 0.4 crate's writer **already streams tensor bodies** (one `BufWriter::write_all` per tensor inside `serialize_to_file`) — the eager buffering is ours, not the crate's.

**Approach:** Implement a custom `View` impl whose `data()` lazily dequantises a single tensor on demand, paired with an iterator that yields `(name, LazyView)` derived from the parsed model. The crate's `prepare()` step only needs `data_len()` / `dtype()` / `shape()` for the header — all deterministic and cheap. Hand the iterator to `safetensors::serialize_to_file`; the writer pulls bytes per tensor and drops them after each `write_all`. Peak heap drops to `O(largest_tensor_BF16)` — for a 70 B model's biggest layer (~500 MB BF16) this fits on commodity hardware. True per-block O(1) streaming is **out of scope** for Phase 10 — it would require a custom safetensors writer (the `View` trait returns a single `Cow<[u8]>`, not a stream) and the per-tensor variant is sufficient for every model size in current circulation.

- [ ] **`LazyDequantView<'a>` type** in `src/remember/streaming.rs` — implements `safetensors::tensor::View`, captures a borrow into the parsed model + the per-tensor metadata needed to dispatch into the right kernel, and returns `Cow::Owned(dequantised_bytes)` from `data()` on demand — **commit**
- [ ] **`ParsedModel::remember_to_writer<W: Write>`** — streams lazy views to any writer (file via `serialize_to_file`, or any `Write`), peak `O(largest_tensor_BF16)`. Rewrite `remember()` (file) and 6.8's eager `remember_to_bytes` to delegate here so existing call sites pick up the win automatically. Names the streaming member of the `remember_to_<destination>` family introduced in [Phase 6.8](#phase-68-untrusted-input-resource-governance) — **commit**
- [ ] **`ParsedModel::remember_to_sink` (the `RememberSink`)** — the per-tensor, *no-framing* member: a `FnMut(&str name, &[usize] shape, &[u8] bf16) -> Result<()>` callback invoked once per dequantised tensor, so an embedder (candle-mi) assembles directly into its own tensors with **no intermediate safetensors buffer** — peak ≈ one tensor + the host's model. The streaming-in-memory complement to 6.8's eager `remember_to_bytes`; mirrors the existing [`dequantize_gguf_blocks_to_bf16`](src/remember/gguf.rs) sink shape — **commit**
- [ ] **GGUF CLI streaming path** — refactor `run_remember_gguf` in `src/cli.rs` to drop the `tensor_data: Vec<(...)>` accumulator in favour of a lazy iterator. Same `LazyDequantView` infrastructure — **commit**
- [ ] **Peak-heap regression tests via `dhat-rs`** — assert peak heap ≤ `2 × largest_tensor_BF16 + small_constant` on a representative 7 B fixture (FP8 + GGUF). Reuses Phase 6.5 dhat-rs infrastructure — **commit**
- [ ] **Cross-format correctness sweep** — re-run every Phase 1–4.5 cross-validation test against the streaming output path; output bytes must be byte-identical to the eager path on the same input — **commit** — **PUSH + tag `v0.10.0`**

**Deliverable:** `anamnesis` v0.10.0 — peak heap drops from `O(model_size)` to `O(largest_tensor)` for whole-model dequantisation. 70 B+ models become convertible on commodity hardware. All existing public APIs preserved (`remember()` becomes a thin wrapper). — **PUSH + tag `v0.10.0`**

**New dependencies:** None at runtime. Reuses the Phase 6.5 `dhat-rs` dev-dependency for peak-heap assertions.

**Out of scope:**

- **True per-block O(1) streaming** — requires a custom safetensors writer (the `View::data()` method returns `Cow<[u8]>`, not a stream). Per-tensor lazy dequant covers every plausible model size; per-block remains a Future Directions item if real-world peak-heap measurements after Phase 10 ever show insufficient headroom.
- **`WASM32` linear-memory adaptation** — WASM32's 4 GB memory cap is independent of `usize` typing; supporting it requires WASM64 or a fundamentally different I/O model. Listed under Future Directions.

### Future Directions

The following are potential extensions beyond Phase 10, listed for context. They will be promoted to full phases when a concrete need arises.

- **Model surgery** — extract specific layers, merge LoRA adapters with base weights at the file level, split/shard for distributed loading
- **Quantization quality analysis** — per-layer distortion reports, optimal mixed-precision selection, diff two quantized versions of the same model
- **WASM target** — compile anamnesis to WASM for browser-based model inspection (drop a safetensors file, see tensor layout and quantization scheme instantly)
- **GPU-accelerated dequantization** — compute shader (wgpu/Vulkan) kernels for dequantization hot loops, for cases where the Phase 7 CPU SIMD pass is still insufficient (e.g., bulk 70 B-parameter conversions on a workstation with an idle GPU)
- **Pickle GLOBAL safety scan** — the `.pth` parser already enforces a strict GLOBAL allowlist (`is_allowed_global`, weights-only-equivalent) and **fails closed** on a disallowed callable. Expose a *non-failing* scan path that enumerates every GLOBAL the pickle references (allowed + disallowed) so a consumer can render a load-safety verdict — *"only tensor-reconstruction globals (safe)"* vs *"references `posix.system` — arbitrary-code-execution risk under `torch.load(weights_only=False)`"*. Pure metadata over the already-parsed opcode stream (no extra I/O); the Phase 6.11/6.12 resource governance means the scan itself can't be DoS'd by a crafted file. Surfaced by the June 2026 ecosystem survey — `llm_hunter` explicitly *disclaims* pickle-opcode/threat analysis and HuggingFace's scanning is Python/server-side, so this is the Rust-native, offline piece. **Consumer:** hf-fetch-model's `inspect <repo> file.pth` safety line (tracked in its cache-management roadmap)

---

## 4. Key Design Decisions

### Framework-agnostic output

anamnesis outputs standard safetensors files (for dequantization) and raw byte arrays with shape/dtype metadata (for NPZ). It never depends on candle, burn, or tch. Any framework can consume its output.

### Parse-first architecture

Every code path begins with parsing. The `parse/` module is the foundation; `remember/`, `lethe/`, and `inspect` are built on top. This is not incidental — it reflects the design principle that you cannot remember what you have not first parsed.

### Feature gates per format

Each quantization scheme and container format is behind its own feature flag. Users pay only for what they need. Default: `fp8` only.

### No GPU dependency

All operations are pure CPU. FP8 dequantization is bit manipulation, not matrix multiplication. This keeps the crate lightweight and universally deployable.

### SIMD strategy

Conversion loops process billions of elements and are embarrassingly parallel
(each element is independent). The strategy is layered:

1. **Phase 1: SIMD-friendly scalar code.** Write loops that follow the
   CONVENTIONS.md SIMD-friendly rules (contiguous slices, no branches,
   `chunks_exact`, hoisted invariants, separate input/output buffers).
   Verify auto-vectorization with `cargo-show-asm`. This requires **no
   `unsafe`**, no nightly, no extra dependencies, and builds on stable Rust.
   The compiler typically emits AVX2 on x86-64 (Intel + AMD) and NEON on ARM.

2. **If benchmarks demand more: hand-written intrinsics** behind a `simd`
   feature gate. `#[target_feature(enable = "avx2")]` + runtime
   `is_x86_feature_detected!` dispatch, with the scalar path as fallback.
   One dedicated module (`src/remember/simd.rs`), tested against the scalar
   reference. Requires `unsafe` (see CONVENTIONS.md `// SAFETY:` rules).

3. **Not pursued: `std::simd` (portable SIMD).** Requires nightly Rust, which
   would virally infect downstream crates (candle-mi, hf-fetch-model). If
   `std::simd` stabilizes, it becomes the preferred path and replaces both
   the scalar and intrinsic implementations.

Coverage: AVX2 covers all Intel + AMD CPUs since ~2015. NEON covers Apple
Silicon and ARM servers. The scalar fallback covers everything else.

### Error type

A single `AnamnesisError` enum with variants per failure category:
- `Parse { reason }` — format decoding failures (including `NPZ`/`NPY` and `ZIP` errors)
- `Unsupported { format, detail }` — recognized but unimplemented format
- `Io(std::io::Error)` — file system errors

---

## 5. Relationship to Other Projects

### hf-fetch-model

Download crate. Depends on anamnesis for `--dequantize` and `download_and_parse_npz()`. anamnesis provides the format intelligence; hf-fetch-model provides the network I/O. See hf-fetch-model v0.8.0 roadmap.

### candle-mi

MI framework. anamnesis intersects with candle-mi in two ways:

1. **NPZ migration.** candle-mi contained a tightly-coupled NPZ parser for Gemma Scope SAE weights. Phase 3 of anamnesis replaces it. Migration design: `candle-mi/design/migrate-npz-to-anamnesis.md`. `anamnesis` v0.3.0+ provides `parse_npz()` with a `From<AnamnesisError>` bridge to `MIError`. Target: candle-mi v0.1.5.

2. **Auto-config extensions.** The FP8 test models chosen for anamnesis Phase 1 validation introduce two new architectures that candle-mi should support:
   - **`exaone4`** (`LGAI-EXAONE/EXAONE-4.0-1.2B-FP8`) — LLaMA-like with alternating sliding window / full attention ("LLLG" pattern). Close to Gemma 2's alternating scheme. Requires a new `parse_exaone4()` in `config.rs`.
   - **`qwen3`** (`Qwen/Qwen3-1.7B-FP8`) — extends `qwen2` with QK LayerNorm (`q_norm` / `k_norm` per layer). Requires a new `parse_qwen3()` in `config.rs` and handling the extra norm tensors in the forward pass.

   These extensions benefit candle-mi independently of anamnesis — both model families are mainstream and worth supporting regardless.

### candle

HuggingFace's Rust ML framework. anamnesis outputs standard safetensors that candle can load directly. No dependency in either direction — anamnesis reads the safetensors format, not candle's tensor types.
