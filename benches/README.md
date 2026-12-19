# anamnesis benchmarks

This directory holds `criterion`-driven runtime benchmarks for the
crate's hot paths. Phase 6.5 of the ROADMAP introduces them as
dev-only infrastructure (zero impact on the published crate) for
two purposes:

1. **Regression detection** — `criterion` baselines the first run,
   then statistical-significance-tests every subsequent run against
   that baseline. Significant slowdowns are flagged in the report.
2. **Public credibility** — every "anamnesis is X× faster than
   <tool>" claim in `README.md` and `docs/perf-experiments.md` should
   trace back to a number measurable from this directory.

The bench sources ship in the published crate, so that the explicit
`[[bench]]` entries in `Cargo.toml` resolve, but a consumer's build
never compiles them. They depend at compile time on nothing outside
`benches/` and `src/` (which is why the shared `ZIP` writer lives in
`src/`, see below), and at run time on no external fixture beyond what
is already checked into `tests/fixtures/`. The one bench that reads
such a fixture, `dequant_gguf_q8_0_ollama`, loads it from disk rather
than embedding it, and skips itself when `tests/` is absent, as it is
in the published crate.

---

## File layout

| File | Scope | Run command |
|---|---|---|
| `dequant.rs` | Dequantisation kernels (decode side) — `FP8` per-tensor / fine-grained, `GPTQ` `INT4`, `AWQ` `INT4`, `BnB` `NF4`, `BnB` `INT8`, `GGUF` `Q4_K`, since **v0.7.10** `GGUF` `NVFP4` / `Q1_0` / `Q2_0` and `ModelOpt` `NVFP4`, since **v0.7.11** `GGUF` `F8_E4M3`, and since **v0.7.13** `GGUF` `PTQ1_0`, plus the real-world `GGUF` `Q8_0` slice from the `Ollama`-distributed `llama3.2:1b` fixture. Each family carries `_f32` and `_f16` arms beside its `BF16` one since **v0.7.7** — 40 ids in total | `cargo bench --features gptq,awq,bnb,gguf,nvfp4 --bench dequant` |
| `parsing.rs` | Header / metadata-only parses for the four supported tensor formats vs an `fs::read` baseline at the same fixture | `cargo bench --features npz,pth,gguf --bench parsing` |
| `convert.rs` | **Whole-model, multi-threaded** paths — in-memory `convert_bytes()` and `FP8` safetensors → `BF16` `remember_to_bytes`, each at **1 and 4 threads**. The two *file-writing* groups sit behind the `bench-fileio` feature and are **not run in CI**; see below | `cargo bench --features gguf --bench convert` |
| `ab.rs` | **Paired A/B harness** (`tango-bench`) — the instrument that decides whether a kernel change is faster. Loads both versions and interleaves them, so drift cancels. Not a `criterion` bench and not part of the statistical run | see [A/B comparisons](#ab-comparisons) |

### Why `convert.rs` benchmarks each path twice

`dequant.rs` times one kernel on one tensor and `parsing.rs` times a
header parse; neither spawns a thread. So until Phase 7.2 the ~3–4×
that Phase 7 shipped had **no continuous regression guard** — it was
only ever verified by hand.

The `threads_1` / `threads_4` pair is the point. A change that
silently serialises the dispatch keeps every absolute time plausible
but collapses the ratio, which a single-budget benchmark would report
as a uniform slowdown indistinguishable from a slower kernel.

Two caveats worth knowing before reading the numbers:

- **`convert_gguf_to_safetensors` includes the output file write.**
  `convert()` is the only public entry to the `GGUF` reader, and it
  writes a file. That write is a large constant both budgets pay, so
  the visible ratio (~1.25×) understates the dequant stage's own
  ~1.9×. The stage-isolated figure comes from the `#[ignore]`d
  `src/convert.rs::hub_scaling_bench`, which can reach the private
  `read_hub` — a bench target cannot. See
  [`docs/perf-experiments.md`](../docs/perf-experiments.md)
  Experiment 12.
- **`remember_bf16_whole_model` touches no filesystem** (it returns a
  `Vec<u8>`), so it is the cleaner of the two and the one that tracks
  Phase 7's headline number.

> **If you retune `parallel::MIN_PARALLEL_BYTES`, re-check the fixture
> sizes in `convert.rs`.** The dispatch runs sequentially below that
> threshold, so an undersized fixture makes *both* budgets take the
> sequential path — the benchmark then looks healthy while measuring
> nothing. An early draft of the file did exactly that.

**Phase 8.5 forecast:** when the encode-side kernels land (`FP8`,
`GGUF` legacy / K-quants / IQ / TQ / MXFP4), a new `encode.rs` will
sit alongside `dequant.rs` rather than letting one file balloon past
~600 LOC. It does not exist yet. See the [ROADMAP](../ROADMAP.md)
Phase 8.5 entry (Lethe Encode Completion).

### Shared fixture code: `benches/common/`

`benches/common/mod.rs` holds the deterministic Knuth-hash filler
(`fill_deterministic`, `synth_bytes`) that all four targets declare
with `mod common;`. It is a directory module so Cargo does not
auto-discover it as a fifth bench target. The filler is shared rather
than copied because `ab.rs` and `dequant.rs` are quoted side by side
and CodSpeed compares each id against its own history: a filler that
drifted in one copy would change the quantised values under test.

It also includes, by `#[path]`, the test-only `ZIP` writer
(`src/parse/zip/test_writer.rs`) that `parsing.rs` builds its `.npz`
fixture with: the same source the library's own tests and
`tests/common` use, so the bench measures archives laid out exactly
like the tests' ones.

---

## Width arms, and why `BF16` alone was not enough

Every `dequant_*` group carries `_f32` and `_f16` arms as well as its `BF16`
one. The three [`OutputElement`](../src/remember/output.rs) widths are three
separate monomorphisations, therefore three separate codegen outcomes, and a
suite that measures one of them measures one of them.

That is not theoretical. Phase 7.7 found a change that improved `AWQ`'s `BF16`
codegen while *scalarising* its `F16` arithmetic on x86-64; a `BF16`-only suite
reports that as a clean win. The arms then found something larger: **`F16` costs
2.02x to 3.11x `BF16` at identical output size** — slower even than `F32`, which
writes twice the bytes. See [`docs/perf-experiments.md`](../docs/perf-experiments.md)
Experiment 18.

The arms **record; they do not gate.** `BF16` stays each group's regression
guard, being the default width and the one every historical number is quoted at.

## The `bench-fileio` feature

Two groups in `convert.rs` — `convert_gguf_to_safetensors` and
`remember_gguf_whole_model` — write their output to a **file**, which on a CI
runner makes storage the numerator rather than this crate. They are gated behind
`bench-fileio`, which the CodSpeed workflow deliberately does not enable, and
they still run under `cargo bench --all-features` where the storage is yours.

The evidence: both report ~1.00x across thread budgets (`167.45` vs `168.47 ms`;
`315.39 ms` at *both* budgets at `F32`), and their two measurement bases
disagreed by ~2x. Together they reported a 34 % regression on a pull request that
changed no `src/` file. `convert_bytes_gguf_to_safetensors` is the real CI guard
for that path, at a genuine **4.62x**.

## A/B comparisons

`criterion` is *pointwise*: it measures one binary, and a verdict needs two runs
whose difference carries whatever drifted in between. `ab.rs` measures the
**pair**, interleaved sample by sample, so drift cancels:

```sh
cargo install cargo-export                     # once

# on the baseline commit
cargo export target/benchmarks -- bench --bench=ab --features gptq,awq,bnb,gguf,nvfp4

# on the candidate code
cargo bench --bench=ab --features gptq,awq,bnb,gguf,nvfp4 --     compare target/benchmarks/ab --noise-threshold 2.5
```

Pass `--noise-threshold 2.5`: the default is 1 %, below this harness's measured
~2 % floor, so it will star differences that are not real.

**Do not quote its absolute millisecond figures.** It samples adaptively to
resolve a *difference*, and its magnitudes swing 50-100 % between invocations
while the paired deltas stay within ±2 %. It answers "is A faster than B", not
"how long does A take" — for the latter use `dequant.rs` under `criterion`.

## Running

### Full statistical run (default)

```sh
cargo bench --features gptq,awq,bnb,gguf,npz,pth,nvfp4
```

Runs **all four** bench targets (`ab.rs`, `convert.rs`, `dequant.rs`,
`parsing.rs`); the three `criterion` ones use its default settings:
100-sample groups, ~5 s measurement time per group, plus warm-up.
`ab.rs` is the `tango-bench` harness, meant for the paired comparison
under [A/B comparisons](#ab-comparisons) rather than this run. The
two `bench-fileio` groups in `convert.rs` are skipped unless that
feature is also enabled. The **~10–15 minutes** once quoted here was
measured when only `dequant.rs` and `parsing.rs` existed; no
wall-clock figure has been recorded for all four targets. Reports land in
`target/criterion/`; open `target/criterion/report/index.html` for
the HTML index.

### Quick sanity / smoke

```sh
cargo bench --features gptq,awq,bnb,gguf,npz,pth,nvfp4 -- --quick
```

`--quick` forces `criterion` into reduced-sample mode (≤10 samples,
≤2 s per group). Total wall-clock: **~30–60 seconds**. Output is
noisy and not statistically valid; use this only to confirm the
benches **execute** end-to-end after a code change, then run the
full statistical version for an actual baseline.

### Run a single group

`criterion` accepts substring filters as positional arguments:

```sh
cargo bench --features gptq,awq,bnb,gguf,nvfp4 --bench dequant -- dequant_bnb_nf4
cargo bench --features gptq,awq,bnb,gguf,nvfp4 --bench dequant -- gguf_q8_0_ollama
cargo bench --features npz,pth,gguf --bench parsing -- inspect_gguf
```

---

## Baseline (reference machine)

Captured 2026-05-21 on the development machine. Run the same
commands locally to get **your** baseline; absolute numbers are
machine-specific and should not be compared across machines.

**Hardware**
- CPU: AMD Ryzen 9 5950X (16 cores @ 3.40 GHz)
- OS: Windows 11 Pro x64

**Toolchain**
- `rustc 1.95.0 (2026-04-14)` (release build, `target-cpu=native` via
  default cargo profile + `rustflags` not set explicitly — see note
  on `target-cpu=native` below)

> **Note on `target-cpu=native`**: this project's CI builds *do not*
> set `target-cpu=native` (CI builds run on Ubuntu without
> CPU-specific code generation). The numbers below were taken with
> the default release profile, so they reflect what an untuned build
> produces. The regular CI job does not run the benches; the separate
> CodSpeed workflow (`.github/workflows/codspeed.yml`) does, on every
> push to `main` that touches `src/**`, `benches/**`, `Cargo.toml`,
> `Cargo.lock` or the workflow itself, but on `aarch64` runners, so its
> numbers are a drift series and are not comparable with these. To get
> the maximum-throughput numbers the README claims for dequant kernels, set
> `$env:RUSTFLAGS="-C target-cpu=native"` (PowerShell; in bash,
> `RUSTFLAGS='-C target-cpu=native'`) before invoking `cargo bench`.

### Dequant — synthetic `4096 × 11008` layer

| Kernel | Median time | Throughput |
|---|---:|---:|
| `dequant_fp8_per_tensor` | 41.1 ms | 1.10 Gelem/s |
| `dequant_fp8_fine_grained` | 68.6 ms | 657 Melem/s |
| `dequant_gptq_int4` (g128) | 22.7 ms | 1.99 Gelem/s |
| `dequant_awq_int4` (g128) | 43.9 ms | 1.02 Gelem/s |
| `dequant_bnb_nf4` (b64) | 37.6 ms | 1.20 Gelem/s |
| `dequant_bnb_int8` | 25.6 ms | 1.76 Gelem/s |
| `dequant_gguf_q4_k` | 22.5 ms | 2.01 Gelem/s |
| `dequant_gguf_q4_k` `_f32` (v0.7.3) | 36.3 ms | 1.24 Gelem/s |

The `_f32` arm **records, it does not gate.** `F32` output doubles the
bytes written on a bandwidth-bound path, so it is *expected* to be
slower: 1.79× against 2.00× of output, meaning the cost is the doubled
write and essentially nothing else. `convert_gguf_to_safetensors` gains
`threads_{1,4}_f32` on the same footing (1.54–1.61× end to end). Both
were added as **sibling ids rather than renames**, because renaming the
`BF16` ids would orphan their CodSpeed history, and that series is
exactly the baseline the output-dtype work must not regress. v0.7.3
added no `F16` arm (same width as `BF16`, so no bandwidth story to
tell); **v0.7.7 added `_f16` arms to every `dequant_*` family**, which
is how the `F16` cost described under
[Width arms](#width-arms-and-why-bf16-alone-was-not-enough) was found.
No `_f16` median is recorded in the table above. Full numbers and
method for the `_f32` arm: `docs/perf-experiments.md` Experiment 13.

These are `--quick` numbers (`criterion --quick`, ~10 samples each).
The full statistical run produces tighter confidence intervals but
the medians shift by less than measurement noise. Refresh from the
full run before quoting in a release PR.

### Dequant — real-world `Ollama` fixture

| Kernel | Fixture | Median time | Throughput |
|---|---|---:|---:|
| `dequant_gguf_q8_0_ollama` | `llama3.2:1b` `blk.0.attn_q.weight` slice (65 536 elements, 68 KiB Q8_0) | 16.7 µs | 3.92 Gelem/s |

This is the same slice the `cross_validation_ollama` test validates
bit-exactly against `gguf-py`'s reference dequant — so the
throughput number is paired with a correctness guarantee on real
`Ollama` distribution data.

### Parsing — header-only throughput

| Bench | Fixture | Median time | Throughput |
|---|---|---:|---:|
| `baseline_fs_read` (divisor) | Synthetic safetensors, 128× F32 [4096] | 1.82 ms | 4.30 GiB/s |
| `parse_safetensors_header` | Same fixture, header-only | 193 µs | 40.6 GiB/s* |
| `inspect_npz` | Synthetic `.npz`, 128 F32 [4096] arrays | 1.56 ms | 5.02 GiB/s |
| `inspect_pth` | `algzoo_rnn_small.pth` (~2 KB) | 167 µs | (small fixture; latency is the real metric) |
| `inspect_gguf` | Synthetic `.gguf`, 128× F32 [4096] | 97.8 µs | 79.9 GiB/s* |
| `parse_pth_front_matter` | `algzoo_rnn_small.pth` | no baseline recorded yet | |
| `parse_gguf_front_matter` | Synthetic `.gguf`, 128× F32 [4096] | no baseline recorded yet | |

\* Throughput numbers marked with an asterisk are misleading at face
value: header-only parses do **not** read the full tensor-data
section, but `criterion`'s `Throughput::Bytes(file_size)` divisor
uses the full file size. The apparent "throughput" therefore looks
much higher than `fs::read`'s baseline. The honest metric for
header-only parses is the absolute median time, not the throughput;
the README cites both.

---

## How to interpret regressions

`criterion` writes baselines into `target/criterion/<group>/base/`
on first run. Every subsequent run compares against the last
baseline:

- **No change** — within the noise floor (`criterion` reports
  "Performance has not regressed").
- **Improvement** — a green "Performance has improved" line.
- **Regression** — a red "Performance has regressed" line with the
  p-value of the Welch t-test.

If a regression shows up:

1. **Verify it on a clean run** — rerun without other CPU-bound
   processes in the background.
2. **Find the change** — the last commit that modified the kernel,
   or one of its dependencies (`half`, `float8`, `safetensors`).
3. **Decide** — accept the regression (and re-baseline with
   `cargo bench -- --save-baseline new-base`) or revert / fix.

A regression in `dequant_*` paired with a passing
`cross_validation_*` test means the kernel is still correct but
slower — which is the case for several of the recent loop-fission
refactors documented in `docs/perf-experiments.md`. Keep both
artefacts in mind when reading a regression message.

---

## Updating this README

This file holds the **latest reference numbers from one machine** —
not a history. When you produce a meaningful new baseline (after a
SIMD pass, a refactor, a `criterion` upgrade, etc.), replace the
tables above. The git history is the historical record.

For phase-defining performance claims (the kind that show up in the
crate's main `README.md`), update both this file and the README at
the same time so the two stay in sync.
