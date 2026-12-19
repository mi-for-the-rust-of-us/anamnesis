#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Runs the cross-validation suites that back anamnesis's correctness claims,
# and says plainly what they do and do not prove.
#
# Why this script exists: `cargo test --all-features` already runs everything.
# What a reader cannot know from the outside is *which* of the 30-odd test
# binaries constitute the "bit-exact, 0 ULP" dequantisation claim, plus the
# in-crate tests behind the ZIP container claim (a library test filter, since
# that reader is crate-private). This selects exactly those and reports the
# coverage.
#
# Usage:  ./scripts/verify-claims.sh
set -euo pipefail

# Per-run log in a private temp file (mktemp creates it 0600 with a random
# name), removed on exit. A fixed /tmp path could be pre-planted as a symlink
# by another user on a shared host.
log="$(mktemp "${TMPDIR:-/tmp}/amn-verify.XXXXXX")"
trap 'rm -f "$log"' EXIT

cd "$(dirname "$0")/.."

if [ ! -d tests/fixtures ]; then
  cat >&2 <<'MISSING'
error: tests/fixtures/ is missing.

You are probably in a crate unpacked from crates.io, which excludes tests/
to keep the published artefact under 1 MiB instead of 4.8 MiB.

Get the corpus from the matching GitHub Release (the "Source code (tar.gz)"
asset carries tests/ verbatim), or clone the repository:

  https://github.com/mi-for-the-rust-of-us/anamnesis/releases
MISSING
  exit 1
fi

command -v cargo >/dev/null 2>&1 || {
  echo "error: cargo not found. Install Rust from https://rustup.rs" >&2
  exit 1
}

echo "anamnesis correctness verification"
echo "=================================="
echo

SUITES=(
  "cross_validation:FP8 E4M3 (fine-grained / per-channel / per-tensor), BF16 + F32:PyTorch's own fp8 cast"
  "cross_validation_gptq:GPTQ INT4 + INT8, group-wise, g_idx, BF16 + F32:GPTQModel dequantize_weight"
  "cross_validation_awq:AWQ INT4, per-group, BF16 + F32:AutoAWQ unpack_awq + reverse_awq_order"
  "cross_validation_bnb:BitsAndBytes NF4 / FP4 / INT8, BF16 + F32:bitsandbytes dequantize_4bit"
  "cross_validation_bnb_encode:BitsAndBytes NF4 + INT8 encode (byte-exact on disk):bitsandbytes on-disk bytes"
  "cross_validation_nvfp4:NVIDIA ModelOpt NVFP4 safetensors, BF16 + F32:modelopt NVFP4QTensor.dequantize"
  "cross_validation_gguf:all 27 production GGUF quantised kernels (incl. F8_E4M3 and PTQ1_0) + the NVFP4 and F8_E4M3 scale folds, BF16 + F32:gguf-py and ggml's own C (ggml-quants.c)"
  "cross_validation_ollama:GGUF Q8_0 from a real Ollama blob:gguf-py"
  "cross_validation_npz:NPZ / NPY parsing:NumPy"
  "cross_validation_pth:PyTorch .pth (pickle + tensor recovery):torch.load"
  "cross_validation_convert:format-conversion pipeline:per-format references"
  "cross_validation_safetensors:safetensors header parsing (FP8 / GPTQ / AWQ / BnB layouts):the safetensors Python library"
  "lib/zip_corpus:ZIP container index (STORED, DEFLATE, ZIP64, data descriptors, torch alignment):Python zipfile, on archives from zipfile, numpy.savez and torch.save"
)

FAILED=0
for entry in "${SUITES[@]}"; do
  target="${entry%%:*}"
  rest="${entry#*:}"
  what="${rest%%:*}"
  oracle="${rest#*:}"
  printf '%-34s %s\n' "$target" "$what"
  printf '%-34s   reference: %s\n' "" "$oracle"
  # `lib/<filter>` names tests inside the library crate, which is where a
  # check of a crate-private item has to live (the ZIP reader is
  # `pub(crate)`); anything else is an integration-test binary.
  case "$target" in
    lib/*) selector=(--lib "${target#lib/}") ;;
    *)     selector=(--test "$target") ;;
  esac
  if cargo test --release --all-features "${selector[@]}" -- --quiet >"$log" 2>&1; then
    # Count from the summary line, not from '^test .* ok$': --quiet prints a dot
    # per test and never those lines, so the old pattern matched nothing and
    # every suite reported "PASS 0 tests". A zero count is now a FAILURE rather
    # than a silent pass, because "the binary compiled and ran no tests" and
    # "22 kernels verified" must not look identical in a script whose entire job
    # is substantiating a correctness claim.
    count=$(sed -n 's/.*test result: ok\. \([0-9]*\) passed.*/\1/p' "$log" \
            | awk '{ s += $1 } END { print s + 0 }')
    if [ "$count" -eq 0 ]; then
      printf '%-34s   \033[31mFAIL\033[0m  ran 0 tests (suite filtered out or empty)\n\n' ""
      FAILED=1
    else
      printf '%-34s   \033[32mPASS\033[0m  %s tests\n\n' "" "$count"
    fi
  else
    printf '%-34s   \033[31mFAIL\033[0m\n\n' ""
    tail -30 "$log"
    FAILED=1
  fi
done

cat <<'CAVEAT'
------------------------------------------------------------------------
What this proves, and what it does not

PROVES: anamnesis's dequantisation output matches goldens committed to this
repository, byte for byte. Since v0.7.4 that includes a full-width F32
comparison with no tolerance at all for *every* dequantising family: all 27
GGUF kernels, plus FP8, GPTQ, AWQ, BitsAndBytes and NVIDIA NVFP4. That matters because a
BF16 comparison discards 16 mantissa bits, and it is what caught a 1-ULP
defect in the BnB INT8 kernel that five releases of BF16 testing had passed.

It also proves that the ZIP container reader behind .npz and .pth indexes
every archive of a committed corpus exactly as Python's zipfile does: names,
methods, sizes, offsets, and payloads checked by length and CRC-32. The
archives were written by zipfile, numpy.savez and torch.save, so they carry
the layouts real model files have (local-only ZIP64 extra fields, data
descriptors, torch's 64-byte alignment, a ZIP64 end record).

DOES NOT PROVE: that those goldens are themselves correct. They were
generated by each format's own canonical library (see the "reference" line
per suite), but this run does not re-derive them.

To re-derive the GGUF goldens from the references, which is the stronger
check, regenerate the fixtures and confirm git sees no change (gguf-py
pinned to llama.cpp dc93509: the PyPI release, 0.19.0, predates Q2_0,
F8_E4M3 and PTQ1_0):

  pip install "git+https://github.com/ggml-org/llama.cpp@dc93509adb1c5a5dc9ab4907048b41d4df6f5691#subdirectory=gguf-py" numpy
  python tests/fixtures/gguf_reference/generate_gguf.py
  git status tests/fixtures/gguf_reference

With nothing else installed that re-derives the synthetic TQ1_0, TQ2_0,
MXFP4 and PTQ1_0 fixtures. The real-model ones need their source models in
tests/fixtures/gguf_reference/models/ (the script prints a download command
for each), and the NVFP4, Q1_0, Q2_0, F8_E4M3 and exhaustive PTQ1_0 ones
need ggml's C harness
(tests/fixtures/gguf_reference/ggml_ref/build.sh, Linux or WSL), which then
checks every golden written, bit for bit. The other families' generators
need their respective libraries (torch, bitsandbytes, autoawq, gptqmodel)
and the source models; see tests/fixtures/*/ for each generator.

The ZIP corpus re-derives with nothing but Python: this reads every
committed archive back with zipfile and fails if the manifest differs.

  python tests/fixtures/zip_reference/generate_zip.py --check

Fixture provenance is a first-class concern here: hand-rolled reference
reimplementations are banned from the generators, because three bugs once
shipped green behind circular fixtures (v0.6.4).
------------------------------------------------------------------------
CAVEAT

exit "$FAILED"
