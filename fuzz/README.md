# Fuzzing anamnesis

Coverage-guided fuzz harness (19 targets) over the parser entry points of the
four supported formats, format detection and the `convert_bytes` pipeline, built on
[`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) + libFuzzer. Each
target feeds **arbitrary attacker bytes** to a parser and asserts the only
acceptable outcomes are `Ok(_)` or a clean `AnamnesisError` — libFuzzer treats
any panic, abort, OOB, or OOM as a crash.

This complements (does not replace) the Phase 6.6 / 6.7 security hardening and
the in-tree regression tests: the caps and guards are the *fix*, the regression
tests *pin* them, and fuzzing *searches* for inputs we didn't think of.

## Targets

Six flavours: **reader/inspect** targets (header + pickle VM, the `HTTP`-range
inspection surface), **path/parse** targets (the full data-extraction path,
materialising the input to a temp file), **limit-enforcement** targets
(Phase 6.8 Step 5) that parse under a `ParseLimits` **derived from the input**,
so the fuzzer co-explores `(malformed file × tightened limits)` (the
input-to-limits mapping is shared in `fuzz/common/mod.rs`; since v0.7.8 the
safetensors target in this group also runs the dequant kernels), and
**owned-bytes** targets (Phase 6.13 Step 1) that drive the copy-based,
mmap-free full-parse entry points — the path the Python bindings route untrusted
uploads through (`fuzz_npz_bytes` joined them in Phase 7.6), and a
**format-detection** target (Phase 7.6) that drives magic-byte detection, which
must walk a ZIP central directory to tell `.npz` from `.pth`, and a
**whole-pipeline** target (v0.7.8) that runs `convert_bytes` end to end.

| Target | Entry point | What it exercises |
|---|---|---|
| `fuzz_safetensors` | `parse_safetensors_header_from_reader` | safetensors header parse + cap |
| `fuzz_npz` | `inspect_npz_from_reader` | ZIP central-directory walk + NPY header parser (`NPY_MAX_HEADER_BYTES`) |
| `fuzz_gguf` | `inspect_gguf_from_reader` | metadata KV / typed-array readers + `read_bytes`/`ensure_remaining` |
| `fuzz_gguf_front_matter` | `parse_gguf_front_matter_from_reader` | the **full-detail** GGUF front-matter path (v0.7.1) — same core as `fuzz_gguf`, but the parsed tensor names and metadata values are handed to the caller instead of reduced to counts, so every string/array survives the call |
| `fuzz_pth` | `inspect_pth_from_reader` | **ZIP walk + the pickle VM** (opcodes, `GLOBAL` allowlist, memo/mark stacks, recursion) — the highest-value target |
| `fuzz_pth_front_matter` | `parse_pth_front_matter_from_reader` | the **full-detail** `.pth` front-matter path (v0.7.5) — same core as `fuzz_pth`, but every parsed tensor name and shape is handed to the caller instead of reduced to counts |
| `fuzz_zip` | `parse_pth` + `parse_npz` + `inspect_pth_from_reader` | the **vendored ZIP central-directory reader** (Phase 6.12): EOCD scan, `ZIP64` resolution, local-header data-offset, per-entry caps — over both mmap and reader substrates. Index-level correctness lives in the in-crate `zip_corpus_*` tests, against a corpus written by `zipfile`, `numpy.savez` and `torch.save` (Phase 7.12; until then, a differential against the `zip` crate) |
| `fuzz_npz_parse` | `parse_npz` (via temp file) | the **data-extraction path**: `read_array_data` + the `entry.size()` cross-check |
| `fuzz_pth_parse` | `parse_pth` + `tensors()` (via temp file) | the **mmap path + tensor extraction**: `build_entry_index`, the `MAX_PKL_SIZE` mmap guard, stride/offset resolution |
| `fuzz_npz_limits` | `parse_npz_with_limits` (via temp file) | **all four `ParseLimits` axes**: single-alloc, cumulative `Budget` (`checked_add`), item-count, decompression-ratio (`checked_mul`) |
| `fuzz_gguf_limits` | `parse_gguf_with_limits` (via temp file) | GGUF limit branches: single-alloc + `Budget` on variable-length reads + scalar-array charge + tensor/KV count gate |
| `fuzz_pth_limits` | `parse_pth_with_limits` + `tensors()` (via temp file) | `.pth` limit branches: the `data.pkl` cap + the pickle-VM `Budget` charged on each owned payload |
| `fuzz_safetensors_bytes` | `parse_bytes` | the **copy-based** (no-mmap) safetensors full parse over owned bytes (Phase 6.13 Step 1) — the recommended untrusted-input path |
| `fuzz_gguf_bytes` | `parse_gguf_bytes` | the **copy-based** GGUF full parse (header + metadata KV + tensor-info) over owned bytes |
| `fuzz_pth_bytes` | `parse_pth_bytes` | the **copy-based** `.pth` full parse (ZIP walk + pickle VM + tensor extraction) over owned bytes |
| `fuzz_npz_bytes` | `parse_npz_bytes` | the **copy-based** `NPZ` full parse (Phase 7.6) over owned bytes: vendored ZIP central-directory walk, `DEFLATE` inflate, `NPY` header parser and Fortran-order transposition |
| `fuzz_detect_format` | `detect_format_from_bytes` | **magic-byte format detection** (Phase 7.6) over arbitrary bytes, including the ZIP central-directory walk that separates `.npz` from `.pth` before any parser has been chosen |
| `fuzz_safetensors_limits` | `parse_safetensors_header_with_limits`, `parse_bytes_with_limits`, then `inspect` and `remember_to_bytes` | safetensors header and owned-bytes parse under input-derived `ParseLimits` (v0.7.8), then **dequantisation** of whatever the header declares (`FP8` / `GPTQ` / `AWQ` / `BnB`) on attacker-shaped tensors |
| `fuzz_convert_bytes` | `convert_bytes` | the **whole conversion pipeline** (v0.7.8): detection, parse, dequant, the in-memory hub, and one of the three writers (byte 8 picks `safetensors` / `gguf` / `bnb-nf4`), under input-derived `ParseLimits` |

## Prerequisites — Linux / macOS / WSL (not Windows-MSVC)

libFuzzer needs an LLVM-backed nightly and a C linker; it does **not** build on
Windows-MSVC. On Windows, run this under **WSL** (Ubuntu) — where this harness
was authored and verified:

```bash
rustup toolchain install nightly
cargo install cargo-fuzz
# a C linker (gcc/cc) must be present; clang is not required
```

## Build & run

```bash
# compile-check every target
cargo +nightly fuzz build

# run a target (Ctrl-C to stop, or bound it)
cargo +nightly fuzz run fuzz_pth -- -max_total_time=60 -rss_limit_mb=2048
```

### Seeding the corpus (strongly recommended for the ZIP-based targets)

Random bytes almost never form a valid ZIP, so `fuzz_npz` / `fuzz_pth` reach
the interesting code (the pickle VM!) far faster when seeded from the real
fixtures already in the repo:

```bash
mkdir -p fuzz/corpus/fuzz_pth
cp tests/fixtures/pth_reference/algzoo_*.pth fuzz/corpus/fuzz_pth/
cargo +nightly fuzz run fuzz_pth fuzz/corpus/fuzz_pth -- -max_total_time=300

mkdir -p fuzz/corpus/fuzz_npz
cp tests/fixtures/npz_reference/*.npz fuzz/corpus/fuzz_npz/

mkdir -p fuzz/corpus/fuzz_safetensors
cp tests/fixtures/safetensors_reference/*.safetensors fuzz/corpus/fuzz_safetensors/

mkdir -p fuzz/corpus/fuzz_zip
cp tests/fixtures/zip_reference/*.{zip,npz,pth} fuzz/corpus/fuzz_zip/
```

(The `zip_reference/` archives, Phase 7.12, are a few KiB each and carry the
layouts real producers write: `ZIP64` extra fields, data descriptors,
`torch.save`'s alignment, an archive comment. The campaigns recorded below
seeded `fuzz_zip` without them until the Phase 7.12 one, which shows what
they add.)

(The AlgZoo `.pth` fixtures are small — ideal seeds. The torchvision
`resnet*/vit_*` fixtures are large and slow the loop; don't seed with them.)

A crash writes the minimal reproducer to `fuzz/artifacts/<target>/`; replay it
with `cargo +nightly fuzz run <target> fuzz/artifacts/<target>/<file>` and turn
it into an in-tree regression fixture.

## What is and isn't committed

`Cargo.toml`, `fuzz_targets/`, `common/`, this README, and `.gitignore` are tracked. The
generated `corpus/`, `artifacts/`, `target/`, and `coverage/` directories are
git-ignored. The whole `fuzz/` tree stays out of the published crate, which
ships only what the root `Cargo.toml`'s `include` allowlist names, so ordinary
users never build it and it never ships to crates.io.

## Status

Authored and run under WSL2 Ubuntu (nightly `rustc` + `cargo-fuzz` 0.13,
libFuzzer). Smoke campaigns (Phase 6.7): the four reader targets ~20 s unseeded
(~0.2–0.8 M runs each) plus a 62 s seeded `fuzz_pth` campaign (213 k runs,
coverage 1412 / features 5372, corpus 675 inputs, RSS steady ~489 MB); the two
path targets 30 s seeded each (`fuzz_npz_parse` 102 k runs, `fuzz_pth_parse`
103 k runs) — **zero crashes** across all six. The three `*_limits` targets
(Phase 6.8 Step 5) each ran 60 s seeded under WSL2 Ubuntu (nightly + `cargo-fuzz`
0.13.1, libFuzzer): `fuzz_npz_limits` 264 k runs (cov 1454, RSS 497 MB),
`fuzz_pth_limits` 224 k runs (cov 1819, RSS 460 MB), `fuzz_gguf_limits` 469 k
runs (cov 643, RSS 415 MB) — **~957 k executions, zero crashes**, confirming the
`ParseLimits` enforcement branches (`check_alloc` / `Budget::charge_alloc`
`checked_add` / `check_item_count` / `check_decompression_ratio` `checked_mul`)
reject panic-free under input-derived limits.

**Phase 6.12 (v0.6.7, vendored ZIP reader)** — re-run under WSL2 Ubuntu 24.04
(nightly + `cargo-fuzz` 0.13.1): all 10 targets compile (the new `fuzz_zip`
included). Seeded campaigns: `fuzz_zip` 668 k runs / 181 s, `fuzz_npz` 2.85 M,
`fuzz_npz_limits` 995 k, `fuzz_npz_parse` 503 k, `fuzz_pth` 381 k,
`fuzz_pth_parse` 316 k, `fuzz_pth_limits` 193 k — **≈5.9 M executions**, RSS
steady (~440 MB). The campaign **found one crash**: `fuzz_npz_limits` reached a
panic in the `NPY` dtype-descriptor parser (`parse_descr` sliced `&descr[1..]`,
which panics when the first character is a multi-byte UTF-8 codepoint —
pre-existing since the v0.3.0 NPZ parser, `bb58cd4`). Fixed (`descr.get(1..)` →
clean `Unsupported`) with a regression unit test
(`parse_descr_multibyte_first_char_is_clean_error`); the crash input now parses
cleanly and the full re-sweep above is **zero-crash** post-fix. Not yet wired
into CI; a scheduled Linux fuzz job is a candidate follow-up (it needs nightly +
`cargo-fuzz` install in the runner, so it is intentionally kept out of the
stable-only push/PR matrix).

**Phase 6.13 (v0.6.8, owned-bytes full-parse targets)** — re-run under WSL2
Ubuntu (nightly + `cargo-fuzz` 0.13.1): all 13 targets compile (the three new
`fuzz_*_bytes` included). Unseeded 181 s campaigns on the new copy-based
entry points: `fuzz_safetensors_bytes` 9.09 M runs (cov 1374, RSS 524 MB),
`fuzz_gguf_bytes` 8.47 M, `fuzz_pth_bytes` 58.35 M (cov 160, RSS 430 MB —
the pickle-VM working-set floor holding well under the 2 GB limit) —
**≈75.9 M executions, zero crashes**, pinning the panic-freedom invariant
(Phase 6.13 Step 3) on the recommended untrusted-input path. The always-run
counterpart is `tests/no_panic.rs` (a `catch_unwind` battery in stable CI).

**Since Phase 6.13: 19 targets.** `fuzz/Cargo.toml` declares 19 `[[bin]]`
targets, one per file in `fuzz_targets/`. Six were added after the Phase 6.13
campaign: `fuzz_gguf_front_matter` (v0.7.1), `fuzz_pth_front_matter` (v0.7.5),
`fuzz_npz_bytes` and `fuzz_detect_format` (both Phase 7.6), and
`fuzz_safetensors_limits` and `fuzz_convert_bytes` (both v0.7.8).

**v0.7.8 campaign (2026-09-26)**, WSL2 Ubuntu, nightly + `cargo-fuzz` 0.13.1,
180 s per target, `-rss_limit_mb=2048`, the six targets above. The two new
targets were seeded with the small `.safetensors` / `.npz` / `.pth` fixtures
behind an all-`0xFF` (unbounded) limits prefix; the other four ran unseeded.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_detect_format` | 80.4 M | 140 | 468 MB | clean |
| `fuzz_pth_front_matter` | 62.7 M | 165 | 536 MB | clean |
| `fuzz_npz_bytes` | 34.7 M | 211 | 447 MB | clean |
| `fuzz_gguf_front_matter` | 11.2 M | 671 | 163 MB | clean |
| `fuzz_safetensors_limits` | (crashed) | 2803 | 459 MB | **panic: `32 / bits` with `"gptq_bits": "0"`** |
| `fuzz_convert_bytes` | (crashed) | 4184 | 350 MB | **panic in upstream `safetensors` on a duplicate tensor name from a `.pth`** |

Both crashes were real bugs reachable from the public API on hostile input,
and are fixed (duplicate tensor names rejected where they enter and before
every write; unsupported `gptq_bits` ignored and re-checked at the division),
with the crash bodies pinned in `tests/fuzz_regressions.rs`. **Re-run on the
fixed code, from the accumulated corpora:** `fuzz_safetensors_limits` 7.9 M
runs (coverage 3479), `fuzz_convert_bytes` 2.7 M runs (coverage 5943, up from
4184 now that the fuzzer gets past the old crash): **zero crashes**. The lesson
is recorded in `CLAUDE.md` § Fuzzing: a compile check is not coverage, and
both targets crashed within three minutes of their first real run.

**Phase 7.9 campaign (v0.7.9, 2026-09-28)**, WSL2 Ubuntu, nightly + `cargo-fuzz`
0.13.1, 180 s per target, run on the security-hardening branch after every
fix had landed. This time with `-rss_limit_mb=2048` **and** `-timeout=10`:
the audit's findings were files that parse cleanly and then allocate gigabytes
or run for minutes, which a fuzzer reports only when a resource limit turns
them into a failure.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_pth_bytes` | 53.9 M | 177 | 417 MB | clean |
| `fuzz_npz_bytes` | 37.6 M | 281 | 466 MB | clean |
| `fuzz_gguf_bytes` | 6.0 M | 777 | 411 MB | clean |
| `fuzz_convert_bytes` | 2.0 M | 2080 | 454 MB | clean |

**≈99.6 M executions, no crash, no timeout, no RSS overrun.** None of the
audit's proofs of concept had been found by fuzzing before: each returns `Ok`
from the parse, so only a resource limit could have flagged it. They are
pinned as tests instead (`tests/security_regressions.rs`,
`tests/peak_heap_npz_declared_size.rs`) and a few feed `tests/no_panic.rs`.

**Phase 7.10 campaign (issue #15, 2026-10-01)**, WSL2 Ubuntu, nightly +
`cargo-fuzz` 0.13.1, 180 s per target, `-rss_limit_mb=2048 -timeout=10`, on
`0d00874`: the parser now accepts `ggml_type` 40, 41 and 42 (`NVFP4`, `Q1_0`,
`Q2_0`), and dequantises them through a new 64/128-element block runner. Each
GGUF-reaching target was seeded with one valid 256-element file per new type
(behind an all-`0xFF` limits prefix for `fuzz_gguf_limits`, and one seed per
writer for `fuzz_convert_bytes`), so the run starts inside the new code rather
than waiting to stumble on the discriminants. The seeds stay local, like the
rest of `corpus/`; `tests/gguf_new_types.rs` builds the same one-tensor layout
(with zero data) as permanent tests.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_gguf` | 5.3 M | 729 | 188 MB | clean |
| `fuzz_gguf_bytes` | 5.3 M | 801 | 382 MB | clean |
| `fuzz_gguf_front_matter` | 7.3 M | 666 | 178 MB | clean |
| `fuzz_gguf_limits` | 1.1 M | 817 | 403 MB | clean |
| `fuzz_convert_bytes` | 1.4 M | 2525 | 423 MB | clean |

**≈20.5 M executions, no crash, no timeout, no RSS overrun.** The seeds were
also run end to end through the CLI (`amn inspect`, `amn remember`), which
reports each type's size and writes a `BF16` tensor of 256 elements.

**Re-run after the `NVFP4` scale fold (`6c523d3`)**, same settings. Folding a
weight's `<stem>.scale` into it is new code that hostile input reaches through
`convert_bytes`, so the two targets that cover it were seeded with an `NVFP4`
weight paired with a one-value scale and with a per-expert scale (one seed per
writer for `fuzz_convert_bytes`). `fuzz_convert_bytes` 1.08 M runs, coverage
3286 (up from 2525 above, the fold path), RSS 447 MB; `fuzz_gguf_limits`
0.96 M runs, coverage 868, RSS 389 MB. **No crash, no timeout, no new
artifact.**

**Re-run after the safetensors fixes and ModelOpt `NVFP4` (`912d51a`,
`3393058`)**, same settings, built from a worktree pinned to `3393058` rather
than the working tree (an earlier attempt compiled a half-edited tree and two
targets never ran; those results were discarded). The safetensors targets and
`fuzz_convert_bytes` were seeded with the scale-classification cases (orphan
scales, real companions, a `ModelOpt` layout) and with the real `NVFP4` fixture
`tests/fixtures/nvfp4_reference/llama31_8b_nvfp4_q_proj.safetensors`.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_safetensors` | 0.54 M | 2054 | 123 MB | clean |
| `fuzz_safetensors_bytes` | 1.47 M | 2184 | 464 MB | clean |
| `fuzz_safetensors_limits` | 0.34 M | 2509 | 427 MB | clean |
| `fuzz_convert_bytes` | 0.17 M | 4895 | 422 MB | clean |

**≈2.5 M executions, no crash, no timeout, no new artifact.** Executions per
second are lower than in the runs above because the 37 KB real fixture is in
every corpus; `fuzz_convert_bytes` reaching coverage 4895 (3286 before) is the
`NVFP4` dequantisation path.

**Phase 7.11 campaign (`GGUF` `F8_E4M3`, 2026-11-06)**, WSL2 Ubuntu, nightly +
`cargo-fuzz` 0.13.1, 180 s per target, `-rss_limit_mb=2048 -timeout=10`, on
`e97b263` (a clean tree): the parser now accepts `ggml_type` 43, and a new
kernel dequantises it in 256-element runs with a ragged tail. Each
GGUF-reaching target was seeded with a valid 600-element type-43 file (every
code, two full runs and a short one) and the same file with a `.scale` beside
the weight, which the `NVFP4` fold must leave alone (behind an all-`0xFF`
limits prefix for `fuzz_gguf_limits`, and one seed per writer for
`fuzz_convert_bytes`). The seed was also run through the CLI: `amn inspect`
reports `F8_E4M3`, and `amn remember` writes a 600-element `BF16` tensor.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_gguf` | 4.8 M | 811 | 184 MB | clean |
| `fuzz_gguf_bytes` | 5.1 M | 825 | 378 MB | clean |
| `fuzz_gguf_front_matter` | 6.0 M | 698 | 173 MB | clean |
| `fuzz_gguf_limits` | 0.74 M | 880 | 383 MB | clean |
| `fuzz_convert_bytes` | 0.41 M | 5169 | 437 MB | clean |

**≈16.9 M executions, no crash, no timeout, no RSS overrun, no new artifact.**

**Re-run after the `F8_E4M3` scale fold (`65319ea`)**, same settings, on a
clean tree. `F8_E4M3` weights now have their `<stem>.scale` folded in like
`NVFP4`'s, through a new per-slab fold that hostile input reaches through
`convert_bytes`, so the two targets that cover it were re-run, the earlier
scaled seed now taking the fold path and a per-expert seed added (three
427-element experts, slabs that straddle the kernel's 256-element runs; one
seed per writer for `fuzz_convert_bytes`). `fuzz_convert_bytes` 0.33 M runs,
coverage 5305 (up from 5169 above, the fold path), RSS 438 MB;
`fuzz_gguf_limits` 0.67 M runs, coverage 894, RSS 373 MB. **No crash, no
timeout, no new artifact.**

**Phase 7.12 campaign (`fuzz_zip` seeded from `zip_reference/`, 2026-12-06)**,
WSL2 Ubuntu, nightly + `cargo-fuzz` 0.13.1, 180 s, `-rss_limit_mb=2048`, on
`faa4d1a`. The entry point is unchanged, so CLAUDE.md asked for no campaign;
this one answers whether the fuzzer had ever started from the layouts real
producers write. Seeded with only the ten `zip_reference/` archives (the
`zipfile`, `numpy.savez` and `torch.save` ones; `sweep.bin` is a record file,
not an archive), a fresh corpus reached **coverage 2608, features 7596** in
541 k runs (RSS 435 MB). Replaying corpora without mutation (`-runs=0`) on the
same binary, the existing 634-input local `fuzz_zip` corpus gives coverage
2216 / features 6004, and that corpus plus the campaign's gives **2686 / 8201**:
the real-producer seeds reach about 470 edges the earlier campaigns had not. A
repeat run agreed (543 k runs, coverage 2590, features 7622). **No crash, no
timeout, no new artifact.**

`-merge=1` does not work from this checkout: libFuzzer passes
`-artifact_prefix` to its merge subprocesses unquoted, and the repository path
contains a space, so every attempt fails with `The required directory
"JACOPIN/..." does not exist` and the merge reports 0 new files whatever the
input. A symlink does not help, because `cargo fuzz` resolves the real path.

**Phase 7.13 campaign (`GGUF` `PTQ1_0`, 2026-12-19)**, WSL2 Ubuntu, nightly +
`cargo-fuzz` 0.13.1, 180 s per target, `-rss_limit_mb=2048 -timeout=10`, on
`6b5810a` (a clean tree): the parser now accepts `ggml_type` 143, and a new
kernel dequantises it on the 128-element block runner. The binaries were built
with `cargo fuzz build` and then run directly, with the corpus and artifact
directories `cargo fuzz run` uses, so later edits to the working tree could not
reach them. Each GGUF-reaching target was seeded with a valid three-block
type-143 file (canonical bytes under `d = 1`, the 24 highest canonical `qs`
bytes under a `NaN` scale, bytes no encoder writes under a subnormal one) and the same file
with a `.scale` beside the weight, which must not be folded (behind an all-`0xFF`
limits prefix for `fuzz_gguf_limits`, and one seed per writer for
`fuzz_convert_bytes`). The seeds were also run through the CLI: `amn inspect`
reports `PTQ1_0`, and `amn remember` writes a 3 × 128 `BF16` tensor, bit for bit
`gguf-py`'s `dequantize` at `dc93509` rounded to `BF16`, with the `.scale` passed
through unfolded.

| Target | Runs | Coverage | RSS | Result |
|---|---:|---:|---:|---|
| `fuzz_gguf` | 5.7 M | 922 | 184 MB | clean |
| `fuzz_gguf_bytes` | 6.0 M | 859 | 387 MB | clean |
| `fuzz_gguf_front_matter` | 6.5 M | 733 | 187 MB | clean |
| `fuzz_gguf_limits` | 0.87 M | 929 | 383 MB | clean |
| `fuzz_convert_bytes` | 0.51 M | 5449 | 448 MB | clean |

**≈19.6 M executions, no crash, no timeout, no RSS overrun, no new artifact.**
Coverage is above the Phase 7.11 figures on every target (811, 825, 698, 894
and 5305 there), the new kernel and its seeds among the reasons.
