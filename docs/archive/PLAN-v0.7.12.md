# v0.7.12: drop the `zip` dev-dependency, plan and log

The phase's *why* is in [`ROADMAP.md`](../../ROADMAP.md) § *Phase 7.12*. This file holds its
plan and its status. The work happens on the `phase-7.12-drop-zip` branch, one commit per
step, in a draft pull request whose description links here. It merges into `main` with
`git merge --no-ff`, and the release is cut from `main` by `CLAUDE.md` § *Release Checklist*.
At release this file moves to `docs/archive/`, as the plans of earlier shipped work did
(`3340f7a`).

## Plan (agreed 2026-12-05)

`zip` 2.4.2 is a dev-dependency, used only as a test-fixture writer and as the differential
oracle of the vendored reader (`src/parse/zip.rs`, Phase 6.12). Six RustSec advisories
against it have been accepted in `deny.toml` since 2026-10-19 (0367, 0368, 0369, 0429, 0545,
0548), none of them reachable, and each new one turns the weekly `cargo-deny` job red. The
phase removes the crate, and makes the reader's reference answers come from the tools that
write real model files instead of from `zip` agreeing with archives `zip` wrote.

**Decisions (2026-12-05).** The test-only writer lives in `tests/common/zip_writer.rs` and is
included by `#[path]` where needed (moved to `src/parse/zip/test_writer.rs` in step 6, see
there). The corpus check becomes a 13th `verify-claims` suite.
The random sweep keeps its exact LCG spec, packed into one file.

**What the exploration found (2026-12-05).**

- 42 `ZipWriter::new` sites, not the "100+" the ROADMAP estimated: `src/parse/npz.rs` 18,
  `src/parse/pth.rs` 15, `src/parse/zip.rs` 2, `src/convert.rs` 1,
  `tests/common/builders.rs` 3, `tests/common/pth.rs` 1, `tests/peak_heap_zip_metadata.rs`
  1, `benches/parsing.rs` 1. They use `start_file`, `write_all` and `finish` only, Stored
  or Deflated at the default level, and ZIP64 (`large_file(true)`) once.
- The `zip` reader is used by `assert_matches_zip_crate` and the peak-heap test only.
- The vendored reader is `pub(crate)`, so the corpus check is an in-crate test.
- A probe with Python 3.14.0, numpy 2.4.2 and torch 2.10.0 showed what the corpus will cover
  and the `zip`-written archives never did: `numpy.savez` writes a 20-byte ZIP64 extra field
  in the local header only, not in the central directory; `torch.save` pads each entry's data
  to a 64-byte boundary, sets the data-descriptor flag (bit 3) and writes a ZIP64 EOCD record
  even for a tiny file; `zipfile` with `force_zip64` writes the same local-only extra.
- Three tests depend on the writer's byte layout: `pth.rs` (no local extra field on the
  first entry), `tests/common/builders.rs` (the central header's uncompressed-size field at `PK\x01\x02` + 24)
  and `npz.rs` (a duplicate name made by patching bytes, because `zip` refuses one). The new
  writer keeps the first two layouts and accepts duplicate names, so the third test's
  construction gets simpler while its assertion stays.

**Gates before every commit:** `cargo fmt`; clippy `--all-targets` with `--all-features`,
default features and `--no-default-features`; `cargo test` and `cargo test --all-features`;
the 13-combination rustdoc sweep whenever a doc comment changes; `CONVENTIONS.md` throughout.
No step touches `src/remember/*` or `src/lethe/*`, so the paired no-regression bench is not
required.

### Steps

0. **This plan.** ROADMAP 7.12 refreshed with the findings above; the branch and its draft
   pull request.
1. **The writer.** `tests/common/zip_writer.rs`, on `std` and `flate2` only (a
   `DeflateEncoder` at the default level, `flate2::Crc`): `ZipBuilder::new()` and
   `ZipBuilder::zip64()` (a ZIP64 extra field on every entry), `add(name, method, data)`,
   `finish()`, and `layout()` with each entry's header offset, data start and sizes. Sizes
   or offsets past `u32` without ZIP64, more than 65,534 entries or a name past 65,535 bytes
   are an `InvalidInput` error, not a panic. No data descriptors, a fixed DOS timestamp, no
   extra field unless ZIP64. Included under `#[cfg(test)]` from `src/parse/zip.rs` (which
   inherits that module's `npz` / `pth` gate), from `tests/common/mod.rs`, and from
   `benches/common/mod.rs`; written to the library's lint floor, so it builds clean in all
   three. Its round-trip tests live in the `zip.rs` test module (stored, deflated, mixed,
   ZIP64, empty archive, zero-length entry, duplicate names, the 65,534-entry limit), read
   back over both `SliceSource` and `ReaderSource`, and check names, method, sizes,
   `local_header_offset`, `data_start` against `layout()`, and the payload (raw for stored,
   inflated for deflated, CRC included). **Bridge:** the same archives pass
   `assert_matches_zip_crate`, so `zip` vouches for the writer once before it goes.
   *Done when* the round trips and the bridge pass under every feature set.
2. **The corpus.** `tests/fixtures/zip_reference/generate_zip.py` writes, with Python's
   `zipfile` (fixed `date_time`): stored, deflated and mixed archives, `force_zip64` entries
   of both methods, an archive comment, an empty archive, a zero-length entry, `archive/`
   prefixes; with `numpy.savez` and `numpy.savez_compressed` several arrays including 0-d
   and empty ones; with `torch.save` a small `state_dict`; and `sweep.bin`, the 256-archive
   sweep ported from the Rust LCG, as `[u32 LE length][archive]` records. `manifest.json`
   records the generator versions and, per entry, name, method, sizes, CRC-32,
   `header_offset` and `data_start` (`header_offset + 30` + the local header's own name and
   extra lengths, read from the bytes). The four committed real fixtures (three AlgZoo `.pth`,
   the Gemma Scope `.npz`) are listed in place. The generator
   reads every entry back with `zipfile` and checks its CRC. In `zip.rs`, the `zip_corpus_*`
   tests read every archive over both substrates and compare it field by field with the
   manifest, payloads by length and CRC; the sweep test regenerates the LCG spec in Rust and
   asserts each archive encodes exactly the names, methods and payloads it specifies.
   **Bridge:** every corpus archive also passes `assert_matches_zip_crate`. `verify-claims`
   (`.sh` and `.ps1`) gains `lib/zip_corpus`, run as
   `cargo test --release --all-features --lib zip_corpus`, its caveat text updated, and the
   README one line. CHANGELOG `[Unreleased]` created, *Added*.
   *Done when* the corpus tests and the bridge pass, and `verify-claims` prints 13 suites.
3. **Port the in-crate fixtures.** Every `zip::` writer site in `npz.rs`, `pth.rs`, `zip.rs`
   (`build_zip`, `build_zip64`) and `convert.rs` moves to the writer; file destinations
   become `std::fs::write`; the duplicate-name constructions get simpler. Assertions are
   unchanged.
   *Done when* `cargo test --all-features` and every feature set pass with no `zip::` writer
   left in `src/`.
4. **Port the out-of-crate fixtures.** `tests/common/builders.rs`, `tests/common/pth.rs`,
   `tests/peak_heap_zip_metadata.rs` (its builder) and `benches/parsing.rs`; the bench
   archive's size compared before and after, recorded in the commit message.
   *Done when* no `zip::ZipWriter` is left anywhere.
5. **Drop `zip`.** `assert_matches_zip_crate`, both bridges and `differential_random_archives`
   (superseded by the corpus sweep) removed; the `*_matches_zip` tests become writer round
   trips. The peak-heap test loses its `ZipArchive` arm and gains an absolute bound (about
   64 B/entry against the measured 41), re-measured. `zip` out of `Cargo.toml` and
   `Cargo.lock`, with its "held at v2" comment; the `flate2` comments rewritten; the notes in
   `src/error.rs`, the `src/parse/zip.rs` header and `fuzz_zip`'s header; the docs that
   describe the oracle as current (`fuzz/README.md`, `docs/rust-ecosystem-comparison.md`,
   `docs/validation.md`, `tests/README.md`, `tests/peak_heap_README.md`; `ROADMAP.md` § 7.3 points at
   the `Cargo.toml` comment that goes); `deny.toml`'s ignore list emptied. CHANGELOG *Removed* and *Changed*.
   *Done when* `cargo tree -i zip` finds nothing and `cargo deny check` is clean with no
   ignore at all.
6. **Consistency pass with fresh eyes.** A reviewer not anchored on this plan reads the
   branch diff, the code and every document (README, FAQ, tutorials, `docs/`, rustdoc,
   CHANGELOG, ROADMAP, the scripts' caveat, `tests/README.md`); each finding is checked and
   fixed. Then the gauntlet on stable and MSRV 1.88, the rustdoc sweep, `verify-claims` and
   `cargo deny check`. **The run stops here for the maintainer's review.**
7. **The release**, from `main` after the merge: `CLAUDE.md` § *Release Checklist*; this file
   moves to `docs/archive/`; ROADMAP 7.12 ticked and its status line updated.

**Left out:** any change to the reader's code in `src/parse/zip.rs` (a corpus
disagreement is a bug for its own commit); Info-ZIP or 7-Zip archives (optional in the
ROADMAP, not needed: three independent writers already); the three gitignored
`tests/fixtures/pth_benchmark/` files, which cannot be in a committed manifest; a ZIP64 EOCD
written by `zipfile`, which only writes one past 65,535 entries or 4 GiB (`torch.save` covers
the record); the `codspeed.yml` x86 change, which waits for CodSpeed's answer. Found while
building the corpus and left out with a reason in the generator's docstring: the
fuzz-regression `.pth`, a libFuzzer mutation whose `archive/data.pkl` CRC no longer matches,
so `zipfile` rejects it and it cannot have a reference answer; and an archive comment holding
a fake `PK\x05\x06` signature, which `zipfile` itself cannot read (its EOCD search takes the
last occurrence of the signature), while the vendored reader accepts only a position whose
comment length runs exactly to the end of the file.

---

## Status

| step | what | commit | state |
|---|---|---|---|
| 0 | this plan | `e4d182d` | done; draft PR #18 |
| 1 | the writer | `d1c37a8` | done: `tests/common/zip_writer.rs`, 8 round trips over both substrates; the `zip` bridge agrees with every archive it writes; 842 tests with all features, 202 default; clippy clean under all, default, none, `npz`-only and `pth`-only; rustdoc sweep clean |
| 2 | the corpus | `e46b0e1` | done: 10 generated archives (1.18 MiB with `sweep.bin` and the manifest), 4 real fixtures, the 256-archive sweep (1,143 entries); the reader agreed with all of it unchanged, and so did the `zip` bridge; `generate_zip.py --check` needs only the standard library; `verify-claims.ps1` prints 13 PASS lines; 845 tests with all features, 202 default; clippy clean under all five feature sets; rustdoc sweep clean |
| 3 | port the in-crate fixtures | `0b49247` | done: 36 sites in `npz.rs` (18), `pth.rs` (15), `zip.rs` (`build_zip`, `build_zip64`) and `convert.rs` (1); the writer gained `archive(entries)`, its one-call form; the `npz.rs` duplicate-name test writes the duplicate directly instead of patching bytes; `pth.rs`'s byte-offset test (no local extra) holds unchanged; no `zip::` writer left in `src/` (the `zip` reader bridge stays until step 5); 845 tests with all features, 202 default, as before; clippy clean under all five feature sets; rustdoc sweep clean |
| 4 | port the out-of-crate fixtures | `ffaa9d7` | done: `tests/common/builders.rs` (3 builders), `tests/common/pth.rs` (`pth_archive`), the `tests/peak_heap_zip_metadata.rs` builder and `benches/parsing.rs`; no `zip::ZipWriter` left anywhere; the `parsing` bench's `.npz` is 8,418,070 bytes before and after; the peak-heap measurement unchanged (41 B/entry vendored, 337 B/entry `zip`, 8.07x); 845 tests with all features, 202 default; clippy clean under all five feature sets; rustdoc sweep clean |
| 5 | drop `zip` | `6cd371d` | done: the bridge, its 14 calls, `build_zip64` and `differential_random_archives` removed; the four `*_matches_zip` tests are writer round trips; `zip` and five crates only it pulled in left `Cargo.lock`; `cargo tree -i zip` finds nothing; `cargo deny check` reports advisories, bans, licenses and sources ok with `ignore = []`; the peak-heap test is `zip_container_metadata_stays_bounded`, 64 B/entry against a re-measured 41, and was seen to fail at 40; code comments and docs updated, with a `ZIP` container section in `docs/validation.md`; 844 tests with all features (one fewer: the differential sweep), 202 default; clippy clean under all five feature sets; rustdoc sweep clean |
| 6 | consistency pass | `710ff6c` | done: an unanchored reviewer read the diff, the code and every document; its one real bug was step 1's placement of the writer in `tests/common/`, which left the benches and the npz/pth lib tests uncompilable from the published crate (which excludes `tests/`): the writer moved to `src/parse/zip/test_writer.rs` (maintainer's decision), and `ab`, `convert`, `parsing` and the lib tests were compiled from the packaged crate to prove it; the corpus layout guard now checks the central headers, the extra ID and the ZIP64 locator; three redundant round trips removed; stale text fixed in the writer, `zip.rs`, `publish.yml`'s release footer, `Cargo.toml`, CHANGELOG, ROADMAP, this plan, `tests/README.md`, `benches/README.md`, `tests/common`, `fuzz/README.md`, `docs/perf-experiments.md` (Experiment 8), `CONVENTIONS.md`, the README and both scripts' headers; gauntlet: 841 tests with all features (three fewer), 202 default; clippy clean under all five feature sets on stable and all, default, none on MSRV 1.88, where the 841 tests also pass; rustdoc sweep clean; `verify-claims.ps1` 13 PASS; `cargo deny check` clean; `cargo tree -i zip` finds nothing. Pre-existing and out of scope: `benches/dequant.rs` `include_bytes!` an Ollama fixture under `tests/`, so that one bench does not compile from the published crate (same on `main`) |
| 6a | review follow-ups | `997a392` | done, at the maintainer's request after review: `benches/dequant.rs` reads its `Ollama` fixture at run time instead of `include_bytes!` from `tests/`, and skips that group with a message when the file is absent; all four benches and the lib tests compile from the unpacked `.crate`, and the group was run in both trees (benchmarked in the clone, skipped in the unpacked crate); `package.homepage` dropped, which silences cargo's `redundant_homepage` lint; `benches/README.md`'s run-one-group commands now pass the features the `dequant` and `parsing` targets require; the `convert.rs` header no longer quotes the removed doc line |
| 6b | pre-merge documentation check | `e4c2138` | done: swept the tree for the `zip` crate, the writer's first path, suite and test counts, crate size, advisories, `.gitattributes` and the user-facing docs (README, FAQ, tutorials, SECURITY, `docs/`); all current except the CodSpeed statements made stale on 2026-11-28 by the Hobby plan and the x86-64 Gen 2 runner: `codspeed.yml`'s header and quota comment, a dated status note in `docs/codspeed-experience-report.md`, and `CONVENTIONS.md`'s instrument table and rule 8; the job itself is unchanged (still `aarch64`, x86 pending CodSpeed's answer); the packaged crate is 920.3 KiB compressed against 903.0 KiB on `main`, the plan document accounting for most of it until it moves to `docs/archive/` at release |
| 6c | packaged-crate guard | `faa4d1a` | done, maintainer's choice of a CI job: `packaged` in `ci.yml` fails if `tests/` enters the package list, then runs `cargo check --locked --all-targets --all-features` inside the unpacked `.crate`; seen to fail on `main`'s `benches/dequant.rs` (`couldn't read benches/../tests/fixtures/...`) and pass on this branch; extraction uses `tar -m`, because cargo stamps every packaged file with a fixed 2006 mtime and a cached target dir otherwise reported a stale pass (it did, in the first local trial); CLAUDE.md's packaging checks point at the job |
| 6d | seeded `fuzz_zip` campaign | `3829224` | done, maintainer's choice: 180 s seeded from the ten `zip_reference/` archives only, 541 k runs, coverage 2608 / features 7596, no crash, timeout or artifact; the existing 634-input corpus replays at 2216 / 6004 and the union at 2686 / 8201, so the real-producer seeds reach about 470 new edges; a repeat run agreed (543 k, 2590 / 7622); recorded in `fuzz/README.md` § Status, with the `-merge=1` failure on a repository path containing a space; CI on `faa4d1a` green, including the new `packaged` job, whose log shows it checking the unpacked crate |
| 6e | the crate's contents as an allowlist | `3b21b05` | done, at the maintainer's request after asking why the crate had grown 792 → 920 KiB over v0.7.7 → this branch (about 30 KiB a release): the `exclude` denylist shipped every new file, and nothing checked the README's "under 1 MiB"; `Cargo.toml` now has an `include` list (`src/`, `benches/`, Cargo files, README, CHANGELOG, licences, SECURITY), 54 files and 588 KiB; the user docs stay out (maintainer's choice) and the README's Documentation section and the release-notes footer say where to read them; the `packaged` job fails above 1 MiB; every mention of the old `exclude` updated (`ci.yml`, `publish.yml`, CLAUDE.md, `src/lib.rs`, `fuzz/`, `__reports__/README.md`, `docs/validation.md`); ROADMAP 7.12's finished items ticked with their commits |
| 7 | release v0.7.12 | `18cb778`, `22630b4`, `7228328` | done 2026-12-06: merged `--no-ff` (`18cb778`); `float8` moved to the dev-dependencies after cargo's `unused_dependencies` lint flagged it while bumping (`22630b4`); bump `7228328`; gauntlet clean on stable 1.100.1 and MSRV 1.88 (841 tests each), `cargo publish --dry-run` 588.9 KiB, `tests/` absent from the package list; `verify-claims.ps1` 13 PASS from a clean checkout; CI, ThreadSanitizer and `cargo-deny` green; tag `v0.7.12`, publish approved, live on crates.io (599,936 bytes), GitHub Release created with the 0.7.12 notes and the footer; this plan moved to `docs/archive/` |
