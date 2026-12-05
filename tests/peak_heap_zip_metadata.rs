// SPDX-License-Identifier: MIT OR Apache-2.0

//! Phase 6.12 metadata measurement for the vendored ZIP central-directory
//! reader, kept as a regression guard.
//!
//! anamnesis needs only a `name → (offset, size)` index of a `.pth` archive.
//! This binary parses a 50 000-tiny-entry `.pth` archive under `dhat`, reports
//! the resident and peak metadata heap, and asserts that the resident index
//! stays within `MAX_RESIDENT_BYTES_PER_ENTRY` bytes per entry.
//!
//! Measured on the dev machine (release, 50 001 entries): **41 B/entry**
//! resident (2.1 MB). That matches the Phase 6.8 analysis's ~40 B/entry
//! target, reached by indexing entries in a sorted, `shrink_to_fit`-trimmed
//! `Vec<(Box<str>, usize, usize)>` rather than a `HashMap<String, …>`: no
//! hash-table power-of-two bucket slack, no `String` capacity word.
//!
//! Until Phase 7.12 the binary also measured the `zip` crate's
//! `ZipArchive::new`, the call `parse_pth` made before Phase 6.12, which
//! materialises a fat `ZipFileData` record per entry: 337 B/entry (16.9 MB),
//! so the vendored index was an 8.07x resident reduction (3.12x on peak).
//! Phase 7.12 dropped `zip` from the dev-dependencies, and the comparison
//! became an absolute bound. 64 B/entry leaves room for allocator and layout
//! drift over the measured 41, and still fails long before the index could
//! drift back towards a per-entry record.
//!
//! The measurement goes through the public `parse_pth` (the `.pth` mmap path,
//! with a trivial empty-`state_dict` pickle so the pickle VM contributes
//! almost nothing and the container index dominates). `dhat` tracks the global
//! allocator, so the memory-mapped file body is **not** counted: only the
//! container metadata heap is.
//!
//! Behind `#[ignore]` so default `cargo test` skips it. Run with:
//!
//! ```text
//! cargo test --release --features pth --test peak_heap_zip_metadata \
//!   -- --ignored --nocapture
//! ```

#![cfg(feature = "pth")]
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

use common::heap::dhat_lock;
use common::zip_writer::{Method, ZipBuilder};

#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

/// Builds a `.pth` archive with `n` tiny STORED `archive/data/{i}` entries plus
/// a valid empty-`state_dict` `archive/data.pkl` (`PROTO 2`, `EMPTY_DICT`,
/// `STOP`). The tensor-data entries are unreferenced by the pickle, so
/// `parse_pth` indexes all `n + 1` entries but extracts zero tensors.
fn build_many_entry_pth(n: usize) -> tempfile::NamedTempFile {
    let mut zip = ZipBuilder::new();
    zip.add(
        "archive/data.pkl",
        Method::Stored,
        &[0x80, 0x02, b'}', b'.'],
    )
    .unwrap();
    for i in 0..n {
        zip.add(&format!("archive/data/{i}"), Method::Stored, &[0u8])
            .unwrap();
    }
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(tmp.path(), zip.finish().unwrap()).unwrap();
    tmp
}

/// The most resident index heap the vendored reader may hold per archive entry.
/// Measured: 41 B/entry (v0.6.7, unchanged at v0.7.12). See the module header.
const MAX_RESIDENT_BYTES_PER_ENTRY: usize = 64;

/// Resident (`curr_bytes`) and peak (`max_bytes`) heap captured around one
/// container parse.
struct HeapSample {
    resident: usize,
    peak: usize,
}

#[test]
#[ignore = "dhat metadata measurement; run with --ignored --nocapture"]
fn zip_container_metadata_stays_bounded() {
    const N: usize = 50_000;

    // Held for the whole body, not just the profiler: `dhat` counts every
    // allocation in the process, so a concurrent test synthesising its own
    // fixture would inflate this one's peak even with the profiler serialised.
    let _dhat_guard = dhat_lock();
    let entries = N + 1;
    let tmp = build_many_entry_pth(N);

    // Vendored reader via the public `parse_pth` mmap path. Hold the result
    // across `HeapStats::get()` so `curr_bytes` reflects the resident index.
    let vendored = {
        let profiler = dhat::Profiler::builder().testing().build();
        let parsed = anamnesis::parse_pth(tmp.path()).expect("parse_pth");
        assert!(parsed.is_empty(), "empty state_dict should yield 0 tensors");
        let stats = dhat::HeapStats::get();
        drop(parsed);
        drop(profiler);
        HeapSample {
            resident: stats.curr_bytes,
            peak: stats.max_bytes,
        }
    };

    eprintln!("ZIP container metadata over {entries} entries (50k tiny STORED + data.pkl):");
    eprintln!(
        "  vendored (parse_pth)  resident={} B ({} B/entry)  peak={} B",
        vendored.resident,
        vendored.resident / entries,
        vendored.peak,
    );

    // Regression guard: the resident index stays within the per-entry bound.
    assert!(
        vendored.resident <= MAX_RESIDENT_BYTES_PER_ENTRY * entries,
        "resident metadata {} B is {} B/entry, over the {MAX_RESIDENT_BYTES_PER_ENTRY} B/entry bound",
        vendored.resident,
        vendored.resident / entries,
    );
}
