#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate GGUF dequantization reference fixtures from real models.

Reads real GGUF model files (downloaded via ``hf-fm``), extracts a small
slice of quantized tensor data, dequantizes with the ``gguf`` Python
package (the official reference implementation from ``ggml-org``), and
writes compact binary fixture files that the Rust cross-validation test
can compare against.

The ``gguf`` package's ``dequantize`` function mirrors
``ggml-quants.c``'s ``dequantize_row_*`` reference implementations — the
same code path that ``llama.cpp`` uses — so matching it is equivalent to
matching ``llama.cpp`` output.

Fixture binary format (all little-endian):
  4 bytes: ggml_type discriminant (u32, e.g. 2 = Q4_0)
  4 bytes: n_elements (u32)
  4 bytes: raw_data_len (u32) — bytes of quantized block data
  4 bytes: golden_len (u32) — bytes of BF16 output (= n_elements × 2)
  [raw_data_len bytes]: raw quantized block data
  [golden_len bytes]: expected BF16 output

BF16 conversion uses round-to-nearest-even, identical to anamnesis's
``f32_bits_to_bf16_bits``:

    lsb = (bits >> 16) & 1
    bf16 = (bits + 0x7FFF + lsb) >> 16

Models (download via ``hf-fm download-file --flat --output-dir models/``):
  bartowski/SmolLM2-135M-Instruct-GGUF — Q4_0, Q4_1, Q8_0, Q2_K–Q6_K, IQ4_NL, IQ4_XS
  TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF — Q5_0
  bartowski/Qwen2.5-0.5B-Instruct-GGUF — IQ2_S (via the IQ2_M mix file)
  bartowski/Mistral-7B-Instruct-v0.3-GGUF — IQ2_XXS, IQ2_XS, IQ3_XXS,
    IQ3_S (via the IQ3_XXS.gguf file — one download, two fixtures),
    IQ1_S, IQ1_M (two separate files; no shared-file trick this time)

  NOTE: Mistral-7B-Instruct-v0.3-IQ2_S.gguf is *misleadingly named* — it actually
  ships IQ2_XS + IQ3_S tensors, NO IQ2_S. Use the Qwen2.5-0.5B IQ2_M file for IQ2_S
  instead. Verified by remote-header probe 2026-04-22.

  distaste447/zeta-2.1-NVFP-GGUF at revision 3cb915940e83fede1fb4e961df81d901acd71773
    (zeta-2.1-NVFP4.gguf, 5.18 GiB): NVFP4, and its per-tensor `.scale` for the
    folded fixture (Phase 7.10, issue #15). Pass `--revision` to hf-fm.
  prism-ml/Ternary-Bonsai-2-27B-gguf at revision 839bd57023c1558945afea70a74fa83c054f35f9
    (Ternary-Bonsai-2-27B-PTQ1_0.gguf, 5.54 GiB): PTQ1_0 (Phase 7.13). Pass
    `--revision` to hf-fm.

ggml's C reference (Phase 7.10). `gguf-py` has no quantiser for NVFP4, Q1_0 or
Q2_0, and had no dequantiser for Q1_0 or Q2_0 at 37b53fd (it has since 1b6935b,
and must then agree with the C), so those fixtures come from ggml's own
C (`quantize_row_*_ref` / `dequantize_row_*`), through the small `ggml_ref/`
harness built by `ggml_ref/build.sh` at a pinned llama.cpp commit (`1b6935b`
since F8_E4M3, which takes every one of its 256 codes through
`dequantize_row_f8_e4m3`, and `dc93509` since PTQ1_0; it was `37b53fd`
before). When that
binary is present, EVERY fixture is also checked against it: the `gguf-py`
golden must equal ggml's C dequantisation of the same bytes, bit for bit, or the
generator stops. Set `GGML_REF` to the binary if it is not at the default path.

Usage:
  pip install "git+https://github.com/ggml-org/llama.cpp@dc93509adb1c5a5dc9ab4907048b41d4df6f5691#subdirectory=gguf-py" numpy
  tests/fixtures/gguf_reference/ggml_ref/build.sh      # Linux / WSL
  python generate_gguf.py                  # every fixture
  python generate_gguf.py --only a,b       # only the named fixtures
"""

import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType, GGML_QUANT_SIZES, dequantize, quantize

# ---------------------------------------------------------------------------
# Fixture container format
# ---------------------------------------------------------------------------
#
# v2 (Phase 7.3) adds an F32 golden alongside the BF16 one, so the kernels can
# be cross-validated at full width for the first time. Every earlier fixture
# rounded the reference to BF16 before comparing, discarding 16 mantissa bits of
# any disagreement.
#
# v1 had no magic and no version field, so it could not be extended without
# ambiguity. v2 leads with both:
#
#   magic     "AMNG"          4 B
#   version   2               u32
#   type      ggml_type disc  u32
#   n_elems                   u32
#   raw_len                   u32
#   bf16_len                  u32
#   f32_len                   u32
#   raw quantised block bytes
#   BF16 golden
#   F32 golden
#
# The Rust reader rejects any other version with a clear message rather than
# misreading the offsets.
FIXTURE_MAGIC = b"AMNG"
FIXTURE_VERSION = 2

# v1 layout, needed only by the in-place upgrade path below.
V1_HEADER_LEN = 16

# Number of elements to extract per fixture.  65 536 = 256 × 256, same
# slice size the FP8/GPTQ/AWQ/BnB fixtures use.  For legacy quants
# (block_size=32) that's 2 048 blocks; for K-quants (block_size=256)
# that's 256 super-blocks.
SLICE_ELEMENTS = 65_536

MODELS_DIR = Path(__file__).parent / "models"

# Each entry: (fixture_name, gguf_filename, target GGMLQuantizationType)
FIXTURES = [
    # ---- Legacy quants (block_size=32) ----
    # bartowski SmolLM2
    ("smollm2_q4_0",  "SmolLM2-135M-Instruct-Q4_0.gguf",   GGMLQuantizationType.Q4_0),
    ("smollm2_q4_1",  "SmolLM2-135M-Instruct-Q4_0.gguf",   GGMLQuantizationType.Q4_1),
    ("smollm2_q8_0",  "SmolLM2-135M-Instruct-Q8_0.gguf",   GGMLQuantizationType.Q8_0),
    # TheBloke TinyLlama — Q5_0 and Q5_1 not shipped by bartowski
    ("tinyllama_q5_0", "tinyllama-1.1b-chat-v1.0.Q5_0.gguf", GGMLQuantizationType.Q5_0),
    ("smollm2_q5_1",  "SmolLM2-135M-Instruct-Q3_K_M.gguf", GGMLQuantizationType.Q5_1),
    # IQ4_NL (non-linear 4-bit, 32-element block, shares kvalues_iq4nl codebook
    # with IQ4_XS). SmolLM2's Q2_K file mixes Q3_K with IQ4_NL for high-impact
    # layers, so no extra model download is needed.
    ("smollm2_iq4_nl", "SmolLM2-135M-Instruct-Q2_K.gguf",   GGMLQuantizationType.IQ4_NL),
    # ---- K-quants (block_size=256) ----
    # TinyLlama Q2_K file — SmolLM2's "Q2_K" file uses Q3_K+IQ4_NL, not Q2_K
    ("tinyllama_q2_k", "tinyllama-1.1b-chat-v1.0.Q2_K.gguf", GGMLQuantizationType.Q2_K),
    # SmolLM2's "Q2_K" file ships Q3_K tensors for higher-impact layers
    ("smollm2_q3_k",  "SmolLM2-135M-Instruct-Q2_K.gguf",   GGMLQuantizationType.Q3_K),
    ("smollm2_q4_k",  "SmolLM2-135M-Instruct-Q4_K_M.gguf", GGMLQuantizationType.Q4_K),
    ("smollm2_q5_k",  "SmolLM2-135M-Instruct-Q5_K_M.gguf", GGMLQuantizationType.Q5_K),
    ("smollm2_q6_k",  "SmolLM2-135M-Instruct-Q6_K.gguf",   GGMLQuantizationType.Q6_K),
    # IQ4_XS (non-linear 4-bit super-block, 256 elements, 136 bytes). Most
    # widely used member of the IQ* family on HuggingFace as of 2025-2026.
    ("smollm2_iq4_xs", "SmolLM2-135M-Instruct-IQ4_XS.gguf", GGMLQuantizationType.IQ4_XS),
    # IQ2 variants (2-bit super-quants, lattice codebooks).  Small models'
    # "IQ2_M" mix quantisers mostly dropped IQ2_XXS/IQ2_XS in favour of
    # IQ2_S for critical tensors, so IQ2_XXS and IQ2_XS fixtures come from
    # Mistral-7B-v0.3 (smallest repo shipping pure IQ2_XXS/IQ2_XS files).
    ("mistral_7b_iq2_xxs", "Mistral-7B-Instruct-v0.3-IQ2_XXS.gguf", GGMLQuantizationType.IQ2_XXS),
    ("mistral_7b_iq2_xs",  "Mistral-7B-Instruct-v0.3-IQ2_XS.gguf",  GGMLQuantizationType.IQ2_XS),
    # IQ2_S from Qwen2.5-0.5B's IQ2_M mix (21 IQ2_S tensors inside).
    ("qwen25_iq2_s", "Qwen2.5-0.5B-Instruct-IQ2_M.gguf", GGMLQuantizationType.IQ2_S),
    # ---- IQ3 variants (3-bit super-quants) ----
    # Mistral-7B-v0.3-IQ3_XXS.gguf primary type is IQ3_XXS (96 tensors); it
    # ALSO ships 33 IQ3_S tensors as the high-precision secondary — so a
    # single file covers both IQ3 fixtures with no extra download.
    ("mistral_7b_iq3_xxs", "Mistral-7B-Instruct-v0.3-IQ3_XXS.gguf", GGMLQuantizationType.IQ3_XXS),
    ("mistral_7b_iq3_s",   "Mistral-7B-Instruct-v0.3-IQ3_XXS.gguf", GGMLQuantizationType.IQ3_S),
    # ---- IQ1 variants (1-bit super-quants, smallest IQ family members) ----
    # Unlike IQ3, the IQ1 variants don't share files: Mistral-7B-IQ1_S.gguf
    # has 156 IQ1_S + 32 IQ2_XXS (no IQ1_M); Mistral-7B-IQ1_M.gguf has 156
    # IQ1_M + 32 IQ2_XXS (no IQ1_S). Two downloads, two fixtures.
    ("mistral_7b_iq1_s", "Mistral-7B-Instruct-v0.3-IQ1_S.gguf", GGMLQuantizationType.IQ1_S),
    ("mistral_7b_iq1_m", "Mistral-7B-Instruct-v0.3-IQ1_M.gguf", GGMLQuantizationType.IQ1_M),
    # ---- TQ variants (ternary, BitNet-style 1.58-bit) ----
    # Only ~15 BitNet-derivative GGUFs exist on HuggingFace, none from
    # mainstream model providers. Python `gguf.quants.quantize()` implements
    # both TQ types, so we synthesise fixtures from a deterministic random
    # f32 tensor instead of downloading multi-GB BitNet GGUFs. A `None`
    # filename triggers the synthetic-source path below.
    ("synthetic_tq1_0", None, GGMLQuantizationType.TQ1_0),
    ("synthetic_tq2_0", None, GGMLQuantizationType.TQ2_0),
    # ---- MXFP4 (microscaling FP4, OCP MX standard, added to ggml 2024) ----
    # Python gguf.quants.quantize() supports it; same synthetic path as TQ*.
    # Real-model MXFP4 mostly ships only inside the 11 GB gpt-oss-20b GGUF
    # — too large to justify when the synthetic path is bit-exact.
    ("synthetic_mxfp4", None, GGMLQuantizationType.MXFP4),
    # ---- NVFP4 (Phase 7.10, issue #15) ----
    # The real file from the issue. gguf-py dequantises NVFP4, so the golden
    # is its own; the C reference must agree (checked below).
    ("zeta21_nvfp4", "zeta-2.1-NVFP4.gguf", GGMLQuantizationType.NVFP4),
    # ---- PTQ1_0 (Phase 7.13, ggml_type 143, llama.cpp dc93509) ----
    # gguf-py quantises PTQ1_0, so the seeded tensor takes the synthetic
    # path, and ggml's C quantiser must write the same bytes. The real slice
    # comes from Prism's Ternary-Bonsai-2-27B, whose bytes must all be ones
    # an encoder of this layout writes.
    ("synthetic_ptq1_0", None, GGMLQuantizationType.PTQ1_0),
    ("bonsai2_ptq1_0", "Ternary-Bonsai-2-27B-PTQ1_0.gguf", GGMLQuantizationType.PTQ1_0),
    # Q8_1, Q8_K: not shipped by any real model — unit tests cover these
]

# Types gguf-py cannot quantise (Phase 7.10): synthesised from the same seeded
# input as the synthetic fixtures above, but quantised and dequantised by
# ggml's C. For NVFP4, gguf-py's dequantisation must also agree.
C_REF_FIXTURES = [
    ("synthetic_nvfp4", GGMLQuantizationType.NVFP4),
    ("synthetic_q1_0", GGMLQuantizationType.Q1_0),
    ("synthetic_q2_0", GGMLQuantizationType.Q2_0),
]

# NVFP4 with its per-tensor scale folded in, as `remember` / `convert` write
# it: the same slice as `zeta21_nvfp4`, golden = gguf-py's dequantisation times
# the tensor's own `.scale`, which is written beside the fixture as 4 bytes.
FOLDED_FIXTURES = [
    ("zeta21_nvfp4_folded", "zeta-2.1-NVFP4.gguf"),
]

# One byte per element with no scale (ggml_type 43), so the whole format is
# 256 codes: the fixture is every code, tiled. 1061 = 4 × 256 + 37 elements, so
# a kernel that works in 256-element runs meets both full runs and a ragged
# tail. Golden = ggml's C; gguf-py's dequantisation must agree.
EXHAUSTIVE_FIXTURES = [
    ("exhaustive_f8_e4m3", GGMLQuantizationType.F8_E4M3, 4 * 256 + 37),
]

# PTQ1_0 bytes beyond what any quantiser writes (Phase 7.13): every `qs` and
# `qh` byte value, under scales that include +-0, subnormals, +-max, +-inf and
# NaNs. A kernel that skipped the multiply for a zero digit, or reached the
# digits by any other route than ggml's, would differ here and nowhere in a
# quantiser's output. Golden = ggml's C; gguf-py must agree bit for bit.
EXHAUSTIVE_BLOCK_FIXTURES = [
    ("exhaustive_ptq1_0", GGMLQuantizationType.PTQ1_0, 128),
]

# F8_E4M3 with a per-expert scale folded in, as `remember` / `convert` write it
# (Phase 7.11): every code, over three experts of 7 x 61 = 427 elements, so no
# expert slab is a multiple of the kernel's 256-element run. Golden = ggml's C
# decode times each expert's `f32` scale; the scales are written beside the
# fixture as `<name>.scale` (three little-endian `f32`).
F8_FOLDED_FIXTURES = [
    ("exhaustive_f8_e4m3_folded", 427, (3.0e-4, 0.0123, 1.75)),
]

# Real F8_E4M3 weights (Phase 7.11): the 256 x 256 slice of
# RedHatAI/Llama-3.2-1B-Instruct-FP8 `model.layers.0.mlp.down_proj.weight` that
# `fp8_reference/llama_static_per_tensor.bin` already carries, with its
# per-tensor `weight_scale`. That is the weight llama.cpp's converter keeps as
# GGUF F8_E4M3, writing the scale as `<stem>.scale`. Two fixtures come out:
# `<name>` (golden = ggml's C decode) and `<name>_folded` (golden = that decode
# times the scale as `f32`, which must also equal PyTorch's own F32 golden in
# the source fixture), plus `<name>_folded.scale`. 65 536 elements, like every
# speed-table fixture.
REAL_F8_FIXTURES = [
    ("llama32_f8_e4m3", "fp8_reference/llama_static_per_tensor.bin"),
]

GGML_REF = Path(os.environ.get("GGML_REF", "~/.cache/anamnesis-ggml-ref/ggml_ref")).expanduser()


def f32_array_to_bf16_bytes(f32_arr: np.ndarray) -> bytes:
    """Convert an f32 numpy array to BF16 bytes (round-to-nearest-even).

    Matches anamnesis's ``f32_bits_to_bf16_bits`` exactly:
        lsb = (bits >> 16) & 1
        bf16 = (bits + 0x7FFF + lsb) >> 16
    """
    bits = f32_arr.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16_bits = ((bits + rounding_bias) >> 16).astype(np.uint16)
    return bf16_bits.tobytes()


def ggml_ref(mode: str, target_type: GGMLQuantizationType, n: int, payload: bytes) -> bytes:
    """Run ggml's C reference (`ggml_ref/ref.c`): `quantize` or `dequantize`."""
    result = subprocess.run(
        [str(GGML_REF), mode, str(target_type.value), str(n)],
        input=payload,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ggml_ref {mode} {target_type.name}: {result.stderr.decode().strip()}")
    return result.stdout


# PTQ1_0 (Phase 7.13): the `d` written to the first blocks of the exhaustive
# fixture, as raw f16 bits: +0, -0, the smallest subnormals, the largest
# subnormal, the smallest normal, +-1, +-max, +-inf, a quiet NaN of each sign
# and a signalling NaN. The remaining blocks get seeded random normal scales.
PTQ1_0_SPECIAL_SCALES = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00,
    0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01,
]


def ptq1_0_canonical_bytes() -> tuple[set[int], set[int]]:
    """The byte values `quantize_row_ptq1_0_ref` can write: `(qs, qh)`.

    A `qs` byte packs five digits, `q` in 0..243, stored as the ceiling of
    `q * 256 / 243`; a `qh` byte packs four, shifted up one digit (`q * 3`, `q`
    in 0..81) before the same rounding. 243 and 81 distinct values.
    """
    qs = {(q * 256 + 242) // 243 for q in range(243)}
    qh = {(q * 3 * 256 + 242) // 243 for q in range(81)}
    return qs, qh


def check_ptq1_0_canonical(name: str, raw_bytes: bytes) -> str:
    """Require every `qs` and `qh` byte of a real slice to be one a PTQ1_0
    encoder of this layout writes. The bytes are then not merely decodable:
    they are consistent with the layout upstream merged (the file predates the
    merge, and llama.cpp PR #29672 says existing files are unchanged)."""
    blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 28)
    qs_ok, qh_ok = ptq1_0_canonical_bytes()
    bad_qs = int(np.count_nonzero(~np.isin(blocks[:, :24], sorted(qs_ok))))
    bad_qh = int(np.count_nonzero(~np.isin(blocks[:, 24:26], sorted(qh_ok))))
    if bad_qs or bad_qh:
        raise AssertionError(f"{name}: {bad_qs} qs and {bad_qh} qh bytes no PTQ1_0 encoder writes")
    return f"all {blocks.shape[0] * 26} qs/qh bytes canonical"


def generate_exhaustive_block_fixture(name: str, target_type: GGMLQuantizationType,
                                      n_blocks: int) -> None:
    """Every `qs` and `qh` byte value of PTQ1_0, under special scales.

    No quantiser is involved: block `b`'s `qs` holds the bytes `24b .. 24b+23`
    mod 256 and its `qh` the bytes `2b, 2b+1` mod 256, so 128 blocks carry
    every `qh` value once and every `qs` value 12 times, among them the 13
    `qs` and 175 `qh` values no encoder writes. Its `d` is
    `PTQ1_0_SPECIAL_SCALES[b]`, then a seeded random normal value. The golden
    is ggml's C (`to_float`), and gguf-py's dequantisation must agree with it
    bit for bit, `NaN` payloads included.
    """
    assert target_type == GGMLQuantizationType.PTQ1_0, target_type
    block_size, type_size = GGML_QUANT_SIZES[target_type]
    assert (block_size, type_size) == (128, 28)
    assert n_blocks * 2 >= 256 and n_blocks >= len(PTQ1_0_SPECIAL_SCALES)

    blocks = np.zeros((n_blocks, type_size), dtype=np.uint8)
    blocks[:, :24] = (np.arange(n_blocks * 24) % 256).reshape(n_blocks, 24)
    blocks[:, 24:26] = (np.arange(n_blocks * 2) % 256).reshape(n_blocks, 2)
    rng = np.random.default_rng(seed=42)
    d_bits = (rng.standard_normal(n_blocks) * 0.01).astype(np.float16).view(np.uint16).copy()
    d_bits[: len(PTQ1_0_SPECIAL_SCALES)] = PTQ1_0_SPECIAL_SCALES
    blocks[:, 26:28] = d_bits.astype("<u2").view(np.uint8).reshape(n_blocks, 2)
    raw = blocks.reshape(-1)
    raw_bytes = raw.tobytes()
    n = n_blocks * block_size

    f32 = np.frombuffer(ggml_ref("dequantize", target_type, n, raw_bytes), dtype=np.float32).copy()
    py = dequantize(raw, target_type).astype(np.float32).reshape(-1)
    if not np.array_equal(py.view(np.uint32), f32.view(np.uint32)):
        bad = int(np.count_nonzero(py.view(np.uint32) != f32.view(np.uint32)))
        raise AssertionError(f"{name}: gguf-py and ggml's C disagree in {bad} of {n} values")

    nan = int(np.count_nonzero(np.isnan(f32)))
    inf = int(np.count_nonzero(np.isinf(f32)))
    neg_zero = int(np.count_nonzero(f32.view(np.uint32) == 0x80000000))
    output_path = Path(__file__).parent / f"{name}.bin"
    write_fixture_v2(output_path, target_type.value, n, raw_bytes, f32)
    print(
        f"  {name}: every qs/qh byte, {n_blocks} blocks, {len(PTQ1_0_SPECIAL_SCALES)} special "
        f"scales, {target_type.name} (disc={target_type.value}), {n} elements "
        f"({nan} NaN, {inf} inf, {neg_zero} -0.0), fixture={output_path.stat().st_size} B, "
        f"gguf-py == C"
    )


def check_against_c(name: str, raw_bytes: bytes, target_type: GGMLQuantizationType,
                    n: int, golden: np.ndarray, scale: float | None = None) -> str:
    """Require the golden to equal ggml's C dequantisation of the same bytes.

    `scale`, when given, is the per-tensor factor the golden was multiplied by,
    applied to the C result the same way (one `f32` multiply). Returns a short
    note for the log; raises if the two disagree in any bit.
    """
    if not GGML_REF.exists():
        return "C check skipped (no ggml_ref binary)"
    c = np.frombuffer(ggml_ref("dequantize", target_type, n, raw_bytes), dtype=np.float32)
    if scale is not None:
        c = c * np.float32(scale)
    if not np.array_equal(c.view(np.uint32), golden.view(np.uint32)):
        bad = int(np.count_nonzero(c.view(np.uint32) != golden.view(np.uint32)))
        raise AssertionError(f"{name}: golden differs from ggml's C in {bad} of {n} values")
    return "== ggml C"


def write_fixture_v2(
    output_path: Path,
    disc: int,
    n_elements: int,
    raw_bytes: bytes,
    f32: np.ndarray,
) -> None:
    """Write one fixture in the v2 container (BF16 *and* F32 goldens).

    ``f32`` must be the ``gguf`` reference's own output, unmodified. Both
    goldens are derived from it here, on the Python side: the BF16 one is never
    computed by rounding in Rust, because comparing anamnesis's output against a
    golden produced by anamnesis's own rounding would be circular. That is the
    v0.6.4 lesson (three bugs shipped green behind circular fixtures).
    """
    assert f32.dtype == np.float32, f"reference must be f32, got {f32.dtype}"
    assert f32.shape == (n_elements,), f"expected {n_elements}, got {f32.shape}"

    bf16_bytes = f32_array_to_bf16_bytes(f32)
    f32_bytes = f32.tobytes()
    assert len(bf16_bytes) == n_elements * 2
    assert len(f32_bytes) == n_elements * 4

    with open(output_path, "wb") as out:
        out.write(FIXTURE_MAGIC)
        out.write(struct.pack("<I", FIXTURE_VERSION))
        out.write(struct.pack("<I", disc))
        out.write(struct.pack("<I", n_elements))
        out.write(struct.pack("<I", len(raw_bytes)))
        out.write(struct.pack("<I", len(bf16_bytes)))
        out.write(struct.pack("<I", len(f32_bytes)))
        out.write(raw_bytes)
        out.write(bf16_bytes)
        out.write(f32_bytes)


def upgrade_existing_fixtures() -> int:
    """Rewrite every v1 fixture in place as v2, **without any model file**.

    The v1 fixtures already carry the raw quantised block bytes, which is all
    the reference needs. That matters because ``models/`` is gitignored and
    holds multi-GB downloads: this path lets the F32 goldens be produced from a
    clean checkout with nothing but the pinned gguf-py (see the module
    docstring) and numpy.

    Every upgrade re-derives the BF16 golden and **asserts it reproduces the
    stored one byte for byte**. If the installed ``gguf`` version dequantised
    any differently from the one that produced the committed fixtures, this
    fails loudly instead of silently rebasing the goldens onto a new reference.
    """
    fixture_dir = Path(__file__).parent
    upgraded = 0
    for path in sorted(fixture_dir.glob("*.bin")):
        blob = path.read_bytes()
        if blob[:4] == FIXTURE_MAGIC:
            version = struct.unpack_from("<I", blob, 4)[0]
            print(f"  SKIP {path.name}: already v{version}")
            continue

        disc, n_elements, raw_len, bf16_len = struct.unpack_from("<IIII", blob, 0)
        raw_bytes = blob[V1_HEADER_LEN : V1_HEADER_LEN + raw_len]
        stored_bf16 = blob[V1_HEADER_LEN + raw_len : V1_HEADER_LEN + raw_len + bf16_len]
        assert len(raw_bytes) == raw_len, f"{path.name}: truncated raw section"
        assert len(stored_bf16) == bf16_len, f"{path.name}: truncated golden"

        target_type = GGMLQuantizationType(disc)
        f32 = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type)
        assert f32.dtype == np.float32

        rederived_bf16 = f32_array_to_bf16_bytes(f32)
        if rederived_bf16 != stored_bf16:
            raise SystemExit(
                f"{path.name}: re-derived BF16 golden does not match the committed one.\n"
                f"  The installed `gguf` package dequantises {target_type.name} differently\n"
                f"  from the version that produced the fixtures. Refusing to rebase the\n"
                f"  goldens silently: investigate before regenerating."
            )

        write_fixture_v2(path, disc, n_elements, raw_bytes, f32)
        upgraded += 1
        print(
            f"  {path.name}: {target_type.name} upgraded to v2 "
            f"(+{n_elements * 4} B of F32 golden, BF16 verified unchanged)"
        )
    return upgraded


def generate_fixture(name: str, gguf_path: Path, target_type: GGMLQuantizationType) -> None:
    """Extract one tensor slice and write the binary fixture."""
    reader = GGUFReader(str(gguf_path))

    # Find the first tensor of the target quant type with enough elements.
    tensor = None
    for t in reader.tensors:
        if t.tensor_type == target_type and t.n_elements >= SLICE_ELEMENTS:
            tensor = t
            break

    if tensor is None:
        print(f"  SKIP {name}: no {target_type.name} tensor with >= {SLICE_ELEMENTS} elements")
        return

    block_size, type_size = GGML_QUANT_SIZES[target_type]
    n_blocks = SLICE_ELEMENTS // block_size
    raw_byte_len = n_blocks * type_size

    # Flatten and extract the first `raw_byte_len` bytes.
    raw_flat = tensor.data.reshape(-1)[:raw_byte_len]
    raw_bytes = raw_flat.tobytes()
    assert len(raw_bytes) == raw_byte_len

    # Dequantize with the gguf reference implementation.
    best_us = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        f32 = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type)
        t1 = time.perf_counter()
        best_us = min(best_us, (t1 - t0) * 1e6)

    assert f32.shape == (SLICE_ELEMENTS,), f"expected {SLICE_ELEMENTS}, got {f32.shape}"
    assert f32.dtype == np.float32

    c_note = check_against_c(name, raw_bytes, target_type, SLICE_ELEMENTS, f32)
    if target_type == GGMLQuantizationType.PTQ1_0:
        c_note += ", " + check_ptq1_0_canonical(name, raw_bytes)

    # Write fixture (v2: BF16 and F32 goldens, both derived from `f32` here).
    output_path = Path(__file__).parent / f"{name}.bin"
    disc = target_type.value
    write_fixture_v2(output_path, disc, SLICE_ELEMENTS, raw_bytes, f32)
    golden_len = SLICE_ELEMENTS * 2

    print(
        f"  {name}: tensor={tensor.name}, {target_type.name} (disc={disc}), "
        f"{SLICE_ELEMENTS} elements, "
        f"raw={raw_byte_len} B, bf16={golden_len} B, f32={SLICE_ELEMENTS * 4} B, "
        f"fixture={output_path.stat().st_size} B, "
        f"gguf dequant={best_us:.1f} µs (best of 5), {c_note}"
    )


def generate_synthetic_fixture(name: str, target_type: GGMLQuantizationType) -> None:
    """Synthesise one fixture from a deterministic random f32 tensor.

    Used for quant types where (a) no mainstream model ships the type as a
    distributable GGUF and (b) Python ``gguf.quants.quantize()`` implements
    the encoding side. The seed and scale are fixed so fixtures are
    reproducible across runs.
    """
    rng = np.random.default_rng(seed=42)
    f32_input = (rng.standard_normal(SLICE_ELEMENTS) * 0.1).astype(np.float32)

    block_size, type_size = GGML_QUANT_SIZES[target_type]
    n_blocks = SLICE_ELEMENTS // block_size
    raw_byte_len = n_blocks * type_size

    raw_bytes = quantize(f32_input, target_type).tobytes()
    assert len(raw_bytes) == raw_byte_len, (
        f"quantize produced {len(raw_bytes)} bytes, expected {raw_byte_len}"
    )
    # PTQ1_0 (Phase 7.13): upstream's PR claims the Python and C encoders write
    # the same bytes; hold it to that, so the golden's input is ggml's own.
    # The types older than it are left as they were generated.
    enc_note = ""
    if target_type == GGMLQuantizationType.PTQ1_0 and GGML_REF.exists():
        c_bytes = ggml_ref("quantize", target_type, SLICE_ELEMENTS, f32_input.tobytes())
        if c_bytes != raw_bytes:
            bad = sum(a != b for a, b in zip(c_bytes, raw_bytes))
            raise AssertionError(f"{name}: gguf-py and ggml's C quantisers differ in {bad} bytes")
        enc_note = ", C quantiser == gguf-py"

    # Dequantize (best-of-5) to get the golden f32 reference.
    best_us = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        f32 = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type)
        t1 = time.perf_counter()
        best_us = min(best_us, (t1 - t0) * 1e6)

    assert f32.shape == (SLICE_ELEMENTS,), f"expected {SLICE_ELEMENTS}, got {f32.shape}"
    assert f32.dtype == np.float32

    c_note = check_against_c(name, raw_bytes, target_type, SLICE_ELEMENTS, f32)

    golden_len = SLICE_ELEMENTS * 2
    output_path = Path(__file__).parent / f"{name}.bin"
    disc = target_type.value
    write_fixture_v2(output_path, disc, SLICE_ELEMENTS, raw_bytes, f32)

    print(
        f"  {name}: synthetic (seed=42), {target_type.name} (disc={disc}), "
        f"{SLICE_ELEMENTS} elements, "
        f"raw={raw_byte_len} B, golden={golden_len} B, "
        f"fixture={output_path.stat().st_size} B, "
        f"gguf dequant={best_us:.1f} µs (best of 5), {c_note}{enc_note}"
    )


def generate_c_ref_fixture(name: str, target_type: GGMLQuantizationType) -> None:
    """Synthesise one fixture for a type gguf-py cannot quantise (Phase 7.10).

    The seeded input is the one `generate_synthetic_fixture` uses. Both the
    quantisation and the golden come from ggml's C (`ggml_ref`), the canonical
    implementation, so no reimplementation is involved. Where gguf-py does
    implement the dequantisation (NVFP4), its output must also agree.
    """
    rng = np.random.default_rng(seed=42)
    f32_input = (rng.standard_normal(SLICE_ELEMENTS) * 0.1).astype(np.float32)

    block_size, type_size = GGML_QUANT_SIZES[target_type]
    raw_byte_len = SLICE_ELEMENTS // block_size * type_size
    raw_bytes = ggml_ref("quantize", target_type, SLICE_ELEMENTS, f32_input.tobytes())
    assert len(raw_bytes) == raw_byte_len, f"{name}: {len(raw_bytes)} B, expected {raw_byte_len}"
    f32 = np.frombuffer(
        ggml_ref("dequantize", target_type, SLICE_ELEMENTS, raw_bytes), dtype=np.float32
    ).copy()

    try:
        py = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type)
        assert np.array_equal(py.view(np.uint32), f32.view(np.uint32)), (
            f"{name}: gguf-py and ggml's C disagree"
        )
        py_note = "gguf-py == C"
    except NotImplementedError:
        py_note = "gguf-py has no dequantiser; C only"

    output_path = Path(__file__).parent / f"{name}.bin"
    write_fixture_v2(output_path, target_type.value, SLICE_ELEMENTS, raw_bytes, f32)
    print(
        f"  {name}: synthetic (seed=42) via ggml C, {target_type.name} "
        f"(disc={target_type.value}), {SLICE_ELEMENTS} elements, raw={raw_byte_len} B, "
        f"fixture={output_path.stat().st_size} B, {py_note}"
    )


def generate_exhaustive_fixture(name: str, target_type: GGMLQuantizationType, n: int) -> None:
    """Every code of a one-byte, scale-free type, tiled to `n` elements.

    The raw bytes need no quantiser: they are the codes 0..255 in order,
    repeated. The golden is ggml's C (`to_float`), and gguf-py's dequantisation
    must agree with it bit for bit, NaN codes included (both return +NaN).
    """
    raw = np.resize(np.arange(256, dtype=np.uint8), n)
    raw_bytes = raw.tobytes()
    f32 = np.frombuffer(ggml_ref("dequantize", target_type, n, raw_bytes), dtype=np.float32).copy()
    py = dequantize(raw, target_type).astype(np.float32).reshape(-1)
    assert np.array_equal(py.view(np.uint32), f32.view(np.uint32)), (
        f"{name}: gguf-py and ggml's C disagree"
    )
    output_path = Path(__file__).parent / f"{name}.bin"
    write_fixture_v2(output_path, target_type.value, n, raw_bytes, f32)
    print(
        f"  {name}: all 256 codes via ggml C, {target_type.name} "
        f"(disc={target_type.value}), {n} elements, "
        f"fixture={output_path.stat().st_size} B, gguf-py == C"
    )


def generate_folded_fixture(name: str, gguf_path: Path) -> None:
    """The `zeta21_nvfp4` slice with its tensor's per-tensor scale folded in.

    `remember` / `convert` multiply an NVFP4 weight by its `<stem>.scale` (see
    `tensor_scale_pairs` in src/parse/gguf.rs). The golden here is gguf-py's
    dequantisation times that scale as an `f32`, which is what folding must
    produce; the C reference, times the same scale, must agree. The scale is
    written beside the fixture as `<name>.scale` (4 bytes, little-endian f32)
    so the Rust test can rebuild the weight + scale pair.
    """
    target_type = GGMLQuantizationType.NVFP4
    reader = GGUFReader(str(gguf_path))
    tensor = next(
        (t for t in reader.tensors
         if t.tensor_type == target_type and t.n_elements >= SLICE_ELEMENTS),
        None,
    )
    assert tensor is not None, f"{name}: no NVFP4 tensor with >= {SLICE_ELEMENTS} elements"
    assert tensor.name.endswith(".weight"), f"{name}: {tensor.name} is not a .weight"
    scale_name = tensor.name[: -len(".weight")] + ".scale"
    scale_tensor = next((t for t in reader.tensors if t.name == scale_name), None)
    assert scale_tensor is not None, f"{name}: {tensor.name} has no {scale_name}"
    assert scale_tensor.tensor_type == GGMLQuantizationType.F32 and scale_tensor.n_elements == 1
    scale = np.float32(np.asarray(scale_tensor.data).reshape(-1)[0])

    block_size, type_size = GGML_QUANT_SIZES[target_type]
    raw_byte_len = SLICE_ELEMENTS // block_size * type_size
    raw_bytes = tensor.data.reshape(-1)[:raw_byte_len].tobytes()
    f32 = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type) * scale
    assert f32.dtype == np.float32
    c_note = check_against_c(name, raw_bytes, target_type, SLICE_ELEMENTS, f32, float(scale))

    output_path = Path(__file__).parent / f"{name}.bin"
    write_fixture_v2(output_path, target_type.value, SLICE_ELEMENTS, raw_bytes, f32)
    (Path(__file__).parent / f"{name}.scale").write_bytes(struct.pack("<f", scale))
    print(
        f"  {name}: tensor={tensor.name} x {scale_name}={float(scale):.9g}, "
        f"{SLICE_ELEMENTS} elements, fixture={output_path.stat().st_size} B, {c_note}"
    )


def read_fp8_fixture(path: Path) -> dict:
    """Reads an `fp8_reference` v2 container ("AMNF")."""
    data = path.read_bytes()
    assert data[:4] == b"AMNF" and struct.unpack_from("<I", data, 4)[0] == 2, f"{path}: not AMNF v2"
    scheme, scale_dtype, rows, cols, w_len, s_len, b_len, f_len = struct.unpack_from("<8I", data, 8)
    off = 40
    weight = data[off:off + w_len]
    off += w_len
    scale = data[off:off + s_len]
    off += s_len + b_len
    expected_f32 = np.frombuffer(data[off:off + f_len], dtype=np.float32)
    return {"scheme": scheme, "scale_dtype": scale_dtype, "rows": rows, "cols": cols,
            "weight": weight, "scale": scale, "expected_f32": expected_f32}


def generate_real_f8_fixtures(name: str, source: str) -> None:
    """A real F8_E4M3 slice, unscaled and with its per-tensor scale folded in."""
    target_type = GGMLQuantizationType.F8_E4M3
    fx = read_fp8_fixture(Path(__file__).parent.parent / source)
    assert fx["scheme"] == 1, f"{source}: not a per-tensor FP8 fixture"
    n = fx["rows"] * fx["cols"]
    assert n == SLICE_ELEMENTS and len(fx["weight"]) == n, f"{source}: expected {SLICE_ELEMENTS} bytes"
    # scale_dtype: 0 = F32, 1 = BF16, 2 = F16, as `fp8_reference/generate.py`
    # writes it; the converter widens it to F32 (`scale.float()`), exactly.
    if fx["scale_dtype"] == 0:
        scale = np.frombuffer(fx["scale"], dtype=np.float32)[0]
    elif fx["scale_dtype"] == 1:
        scale = np.frombuffer(fx["scale"], dtype=np.uint16).astype(np.uint32)[0] << 16
        scale = np.array([scale], dtype=np.uint32).view(np.float32)[0]
    else:
        scale = np.float32(np.frombuffer(fx["scale"], dtype=np.float16)[0])
    scale = np.float32(scale)

    raw_bytes = fx["weight"]
    decoded = np.frombuffer(ggml_ref("dequantize", target_type, n, raw_bytes), dtype=np.float32).copy()
    py = dequantize(np.frombuffer(raw_bytes, dtype=np.uint8), target_type).astype(np.float32).reshape(-1)
    assert np.array_equal(py.view(np.uint32), decoded.view(np.uint32)), f"{name}: gguf-py and ggml's C disagree"
    folded = (decoded * scale).astype(np.float32)
    assert np.array_equal(folded.view(np.uint32), fx["expected_f32"].view(np.uint32)), (
        f"{name}: ggml's C decode x scale differs from PyTorch's F32 golden in {source}"
    )

    here = Path(__file__).parent
    write_fixture_v2(here / f"{name}.bin", target_type.value, n, raw_bytes, decoded)
    write_fixture_v2(here / f"{name}_folded.bin", target_type.value, n, raw_bytes, folded)
    (here / f"{name}_folded.scale").write_bytes(struct.pack("<f", scale))
    print(
        f"  {name} (+ _folded): {source}, {n} elements, {len(set(raw_bytes))} distinct codes, "
        f"scale={float(scale):.9g}; gguf-py == C, C x scale == PyTorch F32"
    )


def generate_f8_folded_fixture(name: str, slab: int, scales: tuple[float, ...]) -> None:
    """Every `F8_E4M3` code over `len(scales)` expert slabs, each scale folded in.

    The golden is ggml's C (`to_float`) times `np.float32(scale)` per slab, one
    `f32` multiply, which is what folding must produce; gguf-py's
    dequantisation must agree with the C decode first.
    """
    target_type = GGMLQuantizationType.F8_E4M3
    n = slab * len(scales)
    raw = np.resize(np.arange(256, dtype=np.uint8), n)
    raw_bytes = raw.tobytes()
    decoded = np.frombuffer(ggml_ref("dequantize", target_type, n, raw_bytes), dtype=np.float32)
    py = dequantize(raw, target_type).astype(np.float32).reshape(-1)
    assert np.array_equal(py.view(np.uint32), decoded.view(np.uint32)), (
        f"{name}: gguf-py and ggml's C disagree"
    )
    per_element = np.repeat(np.asarray(scales, dtype=np.float32), slab)
    f32 = (decoded * per_element).astype(np.float32)
    output_path = Path(__file__).parent / f"{name}.bin"
    write_fixture_v2(output_path, target_type.value, n, raw_bytes, f32)
    (Path(__file__).parent / f"{name}.scale").write_bytes(
        struct.pack(f"<{len(scales)}f", *scales)
    )
    print(
        f"  {name}: all 256 codes x {len(scales)} expert scales {scales}, slab {slab}, "
        f"{n} elements, fixture={output_path.stat().st_size} B, gguf-py == C"
    )


if __name__ == "__main__":
    # `--upgrade` rewrites the committed v1 fixtures as v2 from their own raw
    # bytes, so the F32 goldens can be produced from a clean checkout with no
    # multi-GB model download. Full regeneration still needs `models/`.
    if "--upgrade" in sys.argv:
        print("Upgrading GGUF fixtures to the v2 container (BF16 + F32 goldens)...")
        count = upgrade_existing_fixtures()
        print(f"\nDone: {count} fixture(s) upgraded.")
        raise SystemExit(0)

    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))

    print("Generating GGUF cross-validation fixtures...")
    print(f"Models directory: {MODELS_DIR}")
    print(f"ggml C reference: {GGML_REF} ({'present' if GGML_REF.exists() else 'ABSENT'})")
    for name, filename, target_type in FIXTURES:
        if only is not None and name not in only:
            continue
        if filename is None:
            # Synthetic-source path: no model file needed.
            generate_synthetic_fixture(name, target_type)
            continue
        gguf_path = MODELS_DIR / filename
        if not gguf_path.exists():
            print(f"\n  SKIP {name}: model not found at {gguf_path}")
            print(f"       Download: hf-fm download-file <repo> \"{filename}\" "
                  f"--flat --output-dir \"{MODELS_DIR}\"")
            continue
        generate_fixture(name, gguf_path, target_type)

    for name, target_type in C_REF_FIXTURES:
        if only is not None and name not in only:
            continue
        if not GGML_REF.exists():
            print(f"\n  SKIP {name}: needs the ggml C reference "
                  f"(tests/fixtures/gguf_reference/ggml_ref/build.sh)")
            continue
        generate_c_ref_fixture(name, target_type)

    for name, target_type, n in EXHAUSTIVE_FIXTURES:
        if only is not None and name not in only:
            continue
        if not GGML_REF.exists():
            print(f"\n  SKIP {name}: needs the ggml C reference "
                  f"(tests/fixtures/gguf_reference/ggml_ref/build.sh)")
            continue
        generate_exhaustive_fixture(name, target_type, n)

    for name, target_type, n_blocks in EXHAUSTIVE_BLOCK_FIXTURES:
        if only is not None and name not in only:
            continue
        if not GGML_REF.exists():
            print(f"\n  SKIP {name}: needs the ggml C reference "
                  f"(tests/fixtures/gguf_reference/ggml_ref/build.sh)")
            continue
        generate_exhaustive_block_fixture(name, target_type, n_blocks)

    for name, source in REAL_F8_FIXTURES:
        if only is not None and name not in only:
            continue
        if not GGML_REF.exists():
            print(f"\n  SKIP {name}: needs the ggml C reference "
                  f"(tests/fixtures/gguf_reference/ggml_ref/build.sh)")
            continue
        generate_real_f8_fixtures(name, source)

    for name, slab, scales in F8_FOLDED_FIXTURES:
        if only is not None and name not in only:
            continue
        if not GGML_REF.exists():
            print(f"\n  SKIP {name}: needs the ggml C reference "
                  f"(tests/fixtures/gguf_reference/ggml_ref/build.sh)")
            continue
        generate_f8_folded_fixture(name, slab, scales)

    for name, filename in FOLDED_FIXTURES:
        if only is not None and name not in only:
            continue
        gguf_path = MODELS_DIR / filename
        if not gguf_path.exists():
            print(f"\n  SKIP {name}: model not found at {gguf_path}")
            continue
        generate_folded_fixture(name, gguf_path)
    print("\nDone.")
