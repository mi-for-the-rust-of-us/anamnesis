// SPDX-License-Identifier: MIT OR Apache-2.0

//! Phase 6.5 — dequantisation throughput benchmarks (decode side).
//!
//! One `criterion` benchmark group per kernel family
//! (`FP8`, `GPTQ` 4-bit, `AWQ` 4-bit, `BnB` `NF4`, `BnB` `INT8`,
//! `GGUF` `Q4_K`, since Phase 7.10 `GGUF` `NVFP4` / `Q1_0` / `Q2_0`
//! and `ModelOpt` `NVFP4`, since Phase 7.11 `GGUF` `F8_E4M3`, and since
//! Phase 7.13 `GGUF` `PTQ1_0`), measured on synthetic tensors sized like a real
//! transformer layer (`4096 × 11008`). Plus one real-world group on
//! the `Ollama`-distributed `llama3.2:1b` `Q8_0` slice the
//! [`cross_validation_ollama`](../tests/cross_validation_ollama.rs) test
//! validates against — same fixture, different harness. That fixture lives
//! under `tests/`, which the published crate excludes, so the group reads it
//! at run time and is skipped when it is absent.
//!
//! Synthesised inputs are deterministic (seeded by element index) so
//! `criterion`'s regression detection sees stable bit-patterns across
//! runs. The exact values matter little for throughput — every kernel
//! walks the same byte count regardless — but determinism keeps
//! cache-warm vs cold runs comparable.
//!
//! Run with:
//!
//! ```text
//! cargo bench --features gptq,awq,bnb,gguf,nvfp4 --bench dequant
//! ```
//!
//! Reports land in `target/criterion/`; HTML index at
//! `target/criterion/report/index.html`.
//!
//! # Memory
//!
//! The synthetic-layer dequant benches allocate ~25 `MiB` of input
//! (packed weights + scales + zero-points) and ~90 `MiB` of `BF16`
//! output per iteration, with `criterion` dropping both between
//! iterations — peak resident is dominated by one snapshot of
//! `(input + output)` ≈ 115 `MiB`. The `Ollama`-fixture bench peaks
//! at ~200 `KiB` (the slice is 65 536 elements). Comfortable on any
//! machine with > 256 `MiB` free RAM.

#![allow(
    clippy::panic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

mod common;

use criterion::{Criterion, Throughput, black_box, criterion_group, criterion_main};

use anamnesis::{
    Dtype, F16Out, F32Out, GgufType, dequantize_awq, dequantize_awq_to_bf16, dequantize_bnb_int8,
    dequantize_bnb_int8_to_bf16, dequantize_bnb4, dequantize_bnb4_to_bf16, dequantize_fp8,
    dequantize_fp8_to_bf16, dequantize_gguf, dequantize_gguf_to_bf16, dequantize_gptq,
    dequantize_gptq_to_bf16, dequantize_nvfp4, dequantize_nvfp4_to_bf16, dequantize_per_tensor_fp8,
    dequantize_per_tensor_fp8_to_bf16,
};

use common::synth_bytes;

// ---------------------------------------------------------------------------
// Synthetic layer dimensions
// ---------------------------------------------------------------------------

/// Rows for the synthetic transformer-layer-sized fixture. Matches a
/// `Llama`-class FFN gate/up/down matrix's smaller dimension.
const LAYER_ROWS: usize = 4096;
/// Cols for the synthetic transformer-layer-sized fixture. Matches the
/// `intermediate_size` of common 7B-class models (`Mistral`, `Llama-2-7B`).
const LAYER_COLS: usize = 11008;
/// Total elements per synthetic layer fixture (`4096 × 11008`).
const LAYER_ELEMENTS: usize = LAYER_ROWS * LAYER_COLS;

// ---------------------------------------------------------------------------
// Output-width arms (`_f32` / `_f16`)
// ---------------------------------------------------------------------------
//
// Why every dequant group below carries `_f32` and `_f16` arms beside its
// `BF16` one, added in Phase 7.7.
//
// Until Phase 7.7 these groups were `BF16`-only, on the reasoning `GGUF`'s
// `Q4_K` group used to record in full: `F32` doubles the output bytes on a
// bandwidth-bound path, and `F16` is *the same width* as `BF16`, so neither
// tells a **bandwidth** story worth a benchmark. That reasoning was sound, and
// it is not what these arms are for.
//
// Phase 7.7 found a second story the `BF16` arm cannot tell, and it is about
// **codegen**. Migrating `AWQ`'s tile loop to `as_chunks` improved `Bf16Out` by
// 16.1 % and `F32Out` by 8.6 % on instruction count while *scalarising*
// `F16Out`'s arithmetic — `vsubps` 11 to 6, scalar `vsubss` 2 to 41 — in the
// same commit. A `BF16`-only suite reports that as a clean win.
//
// The three widths are three separate monomorphisations of the same generic
// kernel, so they are three separate codegen outcomes. A suite that measures
// one of them measures one of them.
//
// These arms **record**; they do not gate. The `BF16` id in each group remains
// the primary regression guard, because it is the width the crate emits by
// default and the one every historical number is quoted at. The two new ids
// exist so a per-width divergence cannot hide behind it again.

// ---------------------------------------------------------------------------
// FP8 — per-tensor (single scale, full layer)
// ---------------------------------------------------------------------------

fn bench_fp8_per_tensor(c: &mut Criterion) {
    let weight = synth_bytes(LAYER_ELEMENTS);
    let scale: f32 = 0.125_f32;

    let mut group = c.benchmark_group("dequant_fp8_per_tensor");
    group.throughput(Throughput::Elements(LAYER_ELEMENTS as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_per_tensor_fp8_to_bf16(black_box(&weight), black_box(scale))
                .expect("fp8 per-tensor dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_per_tensor_fp8::<F32Out>(black_box(&weight), black_box(scale))
                .expect("fp8 per-tensor dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_per_tensor_fp8::<F16Out>(black_box(&weight), black_box(scale))
                .expect("fp8 per-tensor dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// FP8 — fine-grained (128x128 block scales)
// ---------------------------------------------------------------------------

fn bench_fp8_fine_grained(c: &mut Criterion) {
    let weight = synth_bytes(LAYER_ELEMENTS);
    // Fine-grained FP8 uses 128x128 block scales (BF16 LE).
    let block_rows = LAYER_ROWS / 128;
    let block_cols = LAYER_COLS / 128;
    // `0x3F80` = BF16 representation of 1.0.
    let scale_pair = [0x80u8, 0x3F];
    let scale_data: Vec<u8> = scale_pair.repeat(block_rows * block_cols);

    let mut group = c.benchmark_group("dequant_fp8_fine_grained");
    group.throughput(Throughput::Elements(LAYER_ELEMENTS as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_fp8_to_bf16(
                black_box(&weight),
                black_box(&scale_data),
                LAYER_ROWS,
                LAYER_COLS,
                Dtype::BF16,
            )
            .expect("fp8 fine-grained dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_fp8::<F32Out>(
                black_box(&weight),
                black_box(&scale_data),
                LAYER_ROWS,
                LAYER_COLS,
                Dtype::BF16,
            )
            .expect("fp8 fine-grained dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_fp8::<F16Out>(
                black_box(&weight),
                black_box(&scale_data),
                LAYER_ROWS,
                LAYER_COLS,
                Dtype::BF16,
            )
            .expect("fp8 fine-grained dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GPTQ INT4 — group-wise scales + per-group zero-points, no g_idx
// ---------------------------------------------------------------------------

fn bench_gptq_int4(c: &mut Criterion) {
    let in_features: usize = LAYER_ROWS;
    let out_features: usize = LAYER_COLS;
    let bits: u8 = 4;
    let group_size: usize = 128;
    let pack_factor: usize = 32 / bits as usize;

    // qweight shape: [in_features / pack_factor, out_features], each element a u32
    let packed_rows = in_features / pack_factor;
    let qweight = synth_bytes(packed_rows * out_features * 4);
    // scales shape: [num_groups, out_features], BF16 LE (= 2 bytes / elem)
    let num_groups = in_features / group_size;
    let mut scales = vec![0u8; num_groups * out_features * 2];
    // `0x3F00` = BF16 representation of 0.5. Non-zero so dequant output is non-trivial.
    for pair in scales.as_chunks_mut::<2>().0 {
        pair[0] = 0x00;
        pair[1] = 0x3F;
    }
    // qzeros shape: [num_groups, out_features / pack_factor], each element a u32
    let qzeros = synth_bytes(num_groups * (out_features / pack_factor) * 4);

    let mut group = c.benchmark_group("dequant_gptq_int4");
    group.throughput(Throughput::Elements(LAYER_ELEMENTS as u64));
    group.bench_function("synthetic_4096x11008_g128", |b| {
        b.iter(|| {
            let out = dequantize_gptq_to_bf16(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                None,
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("gptq dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_g128_f32", |b| {
        b.iter(|| {
            let out = dequantize_gptq::<F32Out>(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                None,
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("gptq dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_g128_f16", |b| {
        b.iter(|| {
            let out = dequantize_gptq::<F16Out>(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                None,
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("gptq dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// AWQ INT4 — column-packed (`qweight: [in_features, out_features / pack_factor]`)
// ---------------------------------------------------------------------------

fn bench_awq_int4(c: &mut Criterion) {
    let in_features: usize = LAYER_ROWS;
    let out_features: usize = LAYER_COLS;
    let bits: u8 = 4;
    let group_size: usize = 128;
    let pack_factor: usize = 32 / bits as usize;

    // AWQ qweight shape: [in_features, out_features / pack_factor], u32 packed.
    let qweight = synth_bytes(in_features * (out_features / pack_factor) * 4);
    let num_groups = in_features / group_size;
    let mut scales = vec![0u8; num_groups * out_features * 2];
    for pair in scales.as_chunks_mut::<2>().0 {
        pair[0] = 0x00;
        pair[1] = 0x3F; // BF16 0.5
    }
    let qzeros = synth_bytes(num_groups * (out_features / pack_factor) * 4);

    let mut group = c.benchmark_group("dequant_awq_int4");
    group.throughput(Throughput::Elements(LAYER_ELEMENTS as u64));
    group.bench_function("synthetic_4096x11008_g128", |b| {
        b.iter(|| {
            let out = dequantize_awq_to_bf16(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("awq dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_g128_f32", |b| {
        b.iter(|| {
            let out = dequantize_awq::<F32Out>(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("awq dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_g128_f16", |b| {
        b.iter(|| {
            let out = dequantize_awq::<F16Out>(
                black_box(&qweight),
                black_box(&scales),
                black_box(&qzeros),
                in_features,
                out_features,
                group_size,
                bits,
                Dtype::BF16,
            )
            .expect("awq dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// BnB NF4 — 16-entry codebook, per-block absmax (block_size = 64)
// ---------------------------------------------------------------------------

fn bench_bnb_nf4(c: &mut Criterion) {
    let total_elements: usize = LAYER_ELEMENTS;
    let block_size: usize = 64;

    // Packed 4-bit weight: total_elements / 2 bytes.
    let weight = synth_bytes(total_elements / 2);
    // Absmax: f32 per block, all 1.0 so dequant output is the codebook itself.
    let num_blocks = total_elements / block_size;
    let absmax: Vec<u8> = (0..num_blocks)
        .flat_map(|_| 1.0_f32.to_le_bytes())
        .collect();
    // Canonical NF4 codebook (same constant as anamnesis::NF4_CODEBOOK).
    let quant_map_floats: [f32; 16] = [
        -1.0,
        -0.696_192_8,
        -0.525_073_05,
        -0.394_917_5,
        -0.284_441_38,
        -0.184_773_43,
        -0.091_050_036,
        0.0,
        0.079_580_3,
        0.160_930_2,
        0.246_112_3,
        0.337_915_24,
        0.440_709_83,
        0.562_617,
        0.722_956_84,
        1.0,
    ];
    let quant_map: Vec<u8> = quant_map_floats
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let mut group = c.benchmark_group("dequant_bnb_nf4");
    group.throughput(Throughput::Elements(total_elements as u64));
    group.bench_function("synthetic_4096x11008_b64", |b| {
        b.iter(|| {
            let out = dequantize_bnb4_to_bf16(
                black_box(&weight),
                black_box(&absmax),
                black_box(&quant_map),
                total_elements,
                block_size,
            )
            .expect("bnb nf4 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_b64_f32", |b| {
        b.iter(|| {
            let out = dequantize_bnb4::<F32Out>(
                black_box(&weight),
                black_box(&absmax),
                black_box(&quant_map),
                total_elements,
                block_size,
            )
            .expect("bnb nf4 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_b64_f16", |b| {
        b.iter(|| {
            let out = dequantize_bnb4::<F16Out>(
                black_box(&weight),
                black_box(&absmax),
                black_box(&quant_map),
                total_elements,
                block_size,
            )
            .expect("bnb nf4 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// BnB INT8 — per-row absmax / 127 (LLM.int8())
// ---------------------------------------------------------------------------

fn bench_bnb_int8(c: &mut Criterion) {
    // BnB INT8 stores its weight as `[out_features, in_features]` — the
    // opposite of the FFN-gate ordering used by GPTQ/AWQ/Q4_K above.
    // Bench label below uses the same `<out>x<in>` form so the criterion
    // report's shape annotation matches the on-disk byte layout.
    let out_features: usize = LAYER_COLS;
    let in_features: usize = LAYER_ROWS;
    // INT8 weight: out_features * in_features int8 bytes.
    let weight = synth_bytes(out_features * in_features);
    // SCB: per-row f32 absmax (one f32 per `out_features` row).
    let scb: Vec<u8> = (0..out_features)
        .flat_map(|_| 1.0_f32.to_le_bytes())
        .collect();

    let mut group = c.benchmark_group("dequant_bnb_int8");
    group.throughput(Throughput::Elements((out_features * in_features) as u64));
    group.bench_function("synthetic_11008x4096", |b| {
        b.iter(|| {
            let out = dequantize_bnb_int8_to_bf16(
                black_box(&weight),
                black_box(&scb),
                out_features,
                in_features,
            )
            .expect("bnb int8 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_11008x4096_f32", |b| {
        b.iter(|| {
            let out = dequantize_bnb_int8::<F32Out>(
                black_box(&weight),
                black_box(&scb),
                out_features,
                in_features,
            )
            .expect("bnb int8 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_11008x4096_f16", |b| {
        b.iter(|| {
            let out = dequantize_bnb_int8::<F16Out>(
                black_box(&weight),
                black_box(&scb),
                out_features,
                in_features,
            )
            .expect("bnb int8 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF Q4_K — 256-element super-block, 144 bytes/block
// ---------------------------------------------------------------------------

fn bench_gguf_q4_k(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // Q4_K block layout: 144 bytes per 256-element block.
    let n_blocks = n_elements / 256;
    let raw = synth_bytes(n_blocks * 144);

    let mut group = c.benchmark_group("dequant_gguf_q4_k");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::Q4_K, n_elements)
                .expect("gguf q4_k dequant");
            black_box(out);
        });
    });
    // Phase 7.3: the cost curve for the new `F32` option, on the kernel that
    // drives `run_super_kernel`. This arm RECORDS rather than gates: `F32`
    // doubles the output bytes on a bandwidth-bound path, so it is *expected*
    // to be slower, and the phase claims exactness rather than speed. The
    // `BF16` id above is the regression guard, and it is unchanged.
    //
    // This group once said "no `F16` arm: same width as `BF16`, so there is no
    // bandwidth story to tell". That remains true about *bandwidth*, and Phase
    // 7.7 added the arm anyway for the reason recorded under "Output-width
    // arms" at the top of this file: `F16` is a separate monomorphisation and
    // therefore a separate codegen outcome. It matters here specifically
    // because this kernel reaches its output through
    // `OutputElement::write_scratch`, which Phase 7.7 item 2 rewrites.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::Q4_K, n_elements)
                .expect("gguf q4_k dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::Q4_K, n_elements)
                .expect("gguf q4_k dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF — NVFP4 (Phase 7.10)
// ---------------------------------------------------------------------------

fn bench_gguf_nvfp4(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // NVFP4 block layout: 36 bytes per 64-element block.
    let raw = synth_bytes((n_elements / 64) * 36);

    let mut group = c.benchmark_group("dequant_gguf_nvfp4");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::NVFP4, n_elements)
                .expect("gguf nvfp4 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::NVFP4, n_elements)
                .expect("gguf nvfp4 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::NVFP4, n_elements)
                .expect("gguf nvfp4 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF — Q1_0 (Phase 7.10)
// ---------------------------------------------------------------------------

fn bench_gguf_q1_0(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // Q1_0 block layout: 18 bytes per 128-element block.
    let raw = synth_bytes((n_elements / 128) * 18);

    let mut group = c.benchmark_group("dequant_gguf_q1_0");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::Q1_0, n_elements)
                .expect("gguf q1_0 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::Q1_0, n_elements)
                .expect("gguf q1_0 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::Q1_0, n_elements)
                .expect("gguf q1_0 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF — Q2_0 (Phase 7.10)
// ---------------------------------------------------------------------------

fn bench_gguf_q2_0(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // Q2_0 block layout: 18 bytes per 64-element block.
    let raw = synth_bytes((n_elements / 64) * 18);

    let mut group = c.benchmark_group("dequant_gguf_q2_0");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::Q2_0, n_elements)
                .expect("gguf q2_0 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::Q2_0, n_elements)
                .expect("gguf q2_0 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::Q2_0, n_elements)
                .expect("gguf q2_0 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF — F8_E4M3 (Phase 7.11)
// ---------------------------------------------------------------------------

fn bench_gguf_f8_e4m3(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // F8_E4M3: one byte per element, so any bytes are a valid tensor.
    let raw = synth_bytes(n_elements);

    let mut group = c.benchmark_group("dequant_gguf_f8_e4m3");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::F8_E4M3, n_elements)
                .expect("gguf f8_e4m3 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::F8_E4M3, n_elements)
                .expect("gguf f8_e4m3 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::F8_E4M3, n_elements)
                .expect("gguf f8_e4m3 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF — PTQ1_0 (Phase 7.13)
// ---------------------------------------------------------------------------

fn bench_gguf_ptq1_0(c: &mut Criterion) {
    let n_elements: usize = LAYER_ELEMENTS;
    // PTQ1_0 block layout: 28 bytes per 128-element block (qs[24], qh[2], d).
    let raw = synth_bytes((n_elements / 128) * 28);

    let mut group = c.benchmark_group("dequant_gguf_ptq1_0");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::PTQ1_0, n_elements)
                .expect("gguf ptq1_0 dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F32Out>(black_box(&raw), GgufType::PTQ1_0, n_elements)
                .expect("gguf ptq1_0 dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_gguf::<F16Out>(black_box(&raw), GgufType::PTQ1_0, n_elements)
                .expect("gguf ptq1_0 dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// NVFP4 — NVIDIA ModelOpt safetensors (Phase 7.10)
// ---------------------------------------------------------------------------

fn bench_nvfp4_modelopt(c: &mut Criterion) {
    // Two `E2M1` values per byte, one `F8_E4M3` scale per 16 values, and a
    // per-tensor `F32` scale of the magnitude real checkpoints carry.
    let weight = synth_bytes(LAYER_ELEMENTS / 2);
    let scales = synth_bytes(LAYER_ELEMENTS / 16);
    let global: f32 = 0.002;

    let mut group = c.benchmark_group("dequant_nvfp4_modelopt");
    group.throughput(Throughput::Elements(LAYER_ELEMENTS as u64));
    group.bench_function("synthetic_4096x11008", |b| {
        b.iter(|| {
            let out = dequantize_nvfp4_to_bf16(
                black_box(&weight),
                black_box(&scales),
                global,
                LAYER_ROWS,
                LAYER_COLS,
            )
            .expect("nvfp4 modelopt dequant");
            black_box(out);
        });
    });
    // Width arms; see "Output-width arms" near the top of this file.
    group.bench_function("synthetic_4096x11008_f32", |b| {
        b.iter(|| {
            let out = dequantize_nvfp4::<F32Out>(
                black_box(&weight),
                black_box(&scales),
                global,
                LAYER_ROWS,
                LAYER_COLS,
            )
            .expect("nvfp4 modelopt dequant f32");
            black_box(out);
        });
    });
    group.bench_function("synthetic_4096x11008_f16", |b| {
        b.iter(|| {
            let out = dequantize_nvfp4::<F16Out>(
                black_box(&weight),
                black_box(&scales),
                global,
                LAYER_ROWS,
                LAYER_COLS,
            )
            .expect("nvfp4 modelopt dequant f16");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// GGUF Q8_0 — real-world Ollama-distributed fixture (llama3.2:1b)
// ---------------------------------------------------------------------------

/// Path of the `Q8_0` slice, resolved against the package root so the bench
/// finds it whatever directory `cargo bench` runs from.
const OLLAMA_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/ollama_reference/llama3_2_1b_q8_0.bin"
);

/// Reads a little-endian `u32` header field at `offset` of the fixture.
fn fixture_u32(bytes: &[u8], offset: usize) -> u32 {
    let field = bytes
        .get(offset..offset + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .expect("Ollama fixture header truncated");
    u32::from_le_bytes(field)
}

/// Loads the `Q8_0` slice and returns `(n_elements, raw_data)`, or `None` when
/// the fixture is not on disk.
///
/// The fixture is read at run time, not embedded with `include_bytes!`: it
/// lives under `tests/`, which the published crate excludes while `benches/`
/// ships, so embedding it made this whole bench target fail to compile from the
/// unpacked crate. Absent there, the group is skipped; in a clone it is always
/// present. The 16-byte header is parsed with the same shape as
/// `cross_validation_ollama::parse_ollama_fixture`, duplicated locally because
/// a bench target cannot share a module with `tests/`.
fn load_ollama_q8_0_fixture() -> Option<(usize, Vec<u8>)> {
    let bytes = match std::fs::read(OLLAMA_FIXTURE) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("read {OLLAMA_FIXTURE}: {e}"),
    };
    let disc = fixture_u32(&bytes, 0);
    assert_eq!(disc, 8, "expected Q8_0 discriminant in Ollama fixture");
    // CAST: u32 → usize via `try_from`, which cannot fail on the 32- and
    // 64-bit targets this crate builds for.
    let n_elements = usize::try_from(fixture_u32(&bytes, 4)).expect("n_elements fits usize");
    // CAST: u32 → usize, same reasoning as above.
    let raw_data_len = usize::try_from(fixture_u32(&bytes, 8)).expect("raw length fits usize");
    let raw = bytes
        .get(16..16 + raw_data_len)
        .expect("Ollama fixture shorter than its declared raw length")
        .to_vec();
    Some((n_elements, raw))
}

fn bench_gguf_q8_0_ollama(c: &mut Criterion) {
    let Some((n_elements, raw)) = load_ollama_q8_0_fixture() else {
        eprintln!(
            "dequant_gguf_q8_0_ollama: skipped, {OLLAMA_FIXTURE} not found \
             (the published crate excludes tests/; run from a clone)"
        );
        return;
    };

    let mut group = c.benchmark_group("dequant_gguf_q8_0_ollama");
    group.throughput(Throughput::Elements(n_elements as u64));
    group.bench_function("llama3.2_1b_blk0_attn_q_65536", |b| {
        b.iter(|| {
            let out = dequantize_gguf_to_bf16(black_box(&raw), GgufType::Q8_0, n_elements)
                .expect("gguf q8_0 ollama dequant");
            black_box(out);
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// Criterion plumbing
// ---------------------------------------------------------------------------

criterion_group!(
    benches,
    bench_fp8_per_tensor,
    bench_fp8_fine_grained,
    bench_gptq_int4,
    bench_awq_int4,
    bench_bnb_nf4,
    bench_bnb_int8,
    bench_gguf_q4_k,
    bench_gguf_nvfp4,
    bench_gguf_q1_0,
    bench_gguf_q2_0,
    bench_gguf_f8_e4m3,
    bench_gguf_ptq1_0,
    bench_nvfp4_modelopt,
    bench_gguf_q8_0_ollama,
);
criterion_main!(benches);
