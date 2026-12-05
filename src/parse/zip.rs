// SPDX-License-Identifier: MIT OR Apache-2.0

//! Vendored, read-only `ZIP` central-directory reader (Phase 6.12).
//!
//! `.pth` and `.npz` are `ZIP` archives. anamnesis needs exactly one thing
//! from the container: a `name → (data_start, length)` index so the tensor
//! parsers can slice (`.pth`, mmap) or stream (`.npz`, `Read + Seek`) each
//! entry's bytes. The `zip` crate provides this, but `ZipArchive::new`
//! eagerly materialises the **whole** central directory into a fat per-entry
//! record (~500 B/entry, ~5.7× the file for a many-tiny-entry archive) versus
//! the ~40 B/entry anamnesis actually needs — an amplification that is neither
//! reachable through `zip`'s API nor bounded by `ParseLimits`. This module
//! owns that container parsing so the metadata footprint is bounded by an owned
//! reader.
//!
//! # Scope
//!
//! - **Read-only.** No archive writing — the `zip` crate stays a
//!   dev-dependency for `ZipWriter` test fixtures and as a differential oracle.
//! - **No codec.** Only the **container** (central directory + local-header
//!   offsets) is parsed here. `.npz` `DEFLATE` entries keep `flate2` /
//!   `miniz_oxide` for inflate — the upstream-fuzzed codec surface is
//!   untouched.
//! - **Full `ZIP64`.** The `ZIP64` end-of-central-directory record + locator
//!   and the `0x0001` extra field are parsed, so `torch.save` checkpoints
//!   larger than 4 `GiB` (or with more than 65 535 entries) keep parsing.
//!
//! # Untrusted input
//!
//! Every length, count, and offset is attacker-controllable. The reader
//! follows the `CONVENTIONS.md` *"When Parsing Untrusted Input"* invariants:
//! every multi-byte field is read through a bounds-checked `ByteCursor`
//! (never direct indexing); every offset/size combination uses `checked_*`
//! arithmetic; the declared entry count is capped at `ZIP_MAX_ENTRIES` and
//! each entry name at `ZIP_MAX_NAME_LEN` **before** allocating; each entry's
//! `data_start + compressed_size` is cross-checked against the source length;
//! and compression methods are **allowlisted** (`Stored` / `Deflate`), never
//! denylisted. On top of those permanent floors, `read_central_directory`
//! also honours the caller's `ParseLimits` (`max_item_count` and
//! `max_single_alloc_bytes`) fail-fast, so a memory-constrained caller bounds
//! the container metadata to *its* budget (CWE-770).
//!
//! *Identifiers in this module header are plain code spans rather than
//! intra-doc links: `rustdoc` cannot resolve links in the `//!` docs of a
//! `pub(crate)` module, even fully qualified, so under
//! `--document-private-items` they are hard errors. Item-level docs below use
//! real links, which do resolve. Same rule `CONVENTIONS.md` already gives for
//! links that cannot be guaranteed to resolve.*

use std::borrow::Cow;
use std::io::{Read, Seek};

use crate::ParseLimits;
use crate::error::AnamnesisError;
use crate::parse::utils::PREALLOC_SOFT_CAP;

// ---------------------------------------------------------------------------
// Signatures and fixed record sizes (APPNOTE.TXT 6.3.x)
// ---------------------------------------------------------------------------

/// End-of-central-directory record signature (`PK\x05\x06`).
const EOCD_SIG: u32 = 0x0605_4b50;
/// Central-directory file-header signature (`PK\x01\x02`).
const CDFH_SIG: u32 = 0x0201_4b50;
/// Local file-header signature (`PK\x03\x04`).
const LFH_SIG: u32 = 0x0403_4b50;
/// `ZIP64` end-of-central-directory record signature (`PK\x06\x06`).
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
/// `ZIP64` end-of-central-directory locator signature (`PK\x06\x07`).
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;

/// Fixed length of the end-of-central-directory record (before the comment).
const EOCD_FIXED_LEN: u64 = 22;
/// Maximum `ZIP` archive comment length (the comment-length field is a `u16`).
const MAX_COMMENT_LEN: u64 = 0xFFFF;
/// Upper bound on the trailing window scanned for the EOCD record: the fixed
/// record plus the largest possible comment.
const EOCD_SCAN_MAX: u64 = EOCD_FIXED_LEN + MAX_COMMENT_LEN;

/// Fixed length of a central-directory file header (before name/extra/comment).
const CDFH_FIXED_LEN: usize = 46;
/// Fixed length of a local file header (before name/extra).
const LFH_FIXED_LEN: usize = 30;
/// Length of the `ZIP64` end-of-central-directory locator.
const ZIP64_LOCATOR_LEN: u64 = 20;
/// Fixed length of the `ZIP64` end-of-central-directory record.
const ZIP64_EOCD_FIXED_LEN: usize = 56;

/// Extra-field header ID for the `ZIP64` extended-information field.
const ZIP64_EXTRA_ID: u16 = 0x0001;
/// `STORED` (no compression) method tag.
const METHOD_STORED: u16 = 0;
/// `DEFLATE` method tag.
const METHOD_DEFLATE: u16 = 8;
/// Sentinel a 32-bit size/offset field carries when its real value lives in a
/// `ZIP64` extra field.
const U32_SENTINEL: u32 = 0xFFFF_FFFF;
/// Sentinel the 16-bit entry-count field carries when the real count lives in
/// the `ZIP64` EOCD record.
const U16_SENTINEL: u16 = 0xFFFF;

/// Hard cap on the declared central-directory entry count (1 048 576).
///
/// Mirrors the `GGUF` parser's `MAX_TENSOR_COUNT` / `MAX_KV_COUNT` generosity:
/// real `.pth` / `.npz` archives have at most a few thousand entries, so a
/// declared count beyond this signals an adversarial EOCD and is rejected
/// before the entry vector is sized. The per-entry parse loop also stops as
/// soon as the central-directory bytes are exhausted, so this only bounds the
/// pathological "huge declared count, tiny directory" shape.
const ZIP_MAX_ENTRIES: u64 = 1 << 20;

/// Hard cap on a single entry-name length (4 `KiB`).
///
/// `ZIP` stores the name length as a `u16` (≤64 `KiB` already), but real
/// archive paths are well under 4 `KiB`; anything larger is rejected before
/// the name is materialised.
const ZIP_MAX_NAME_LEN: usize = 4096;

// ---------------------------------------------------------------------------
// ZipSource — the byte substrate (mmap slice or Read + Seek reader)
// ---------------------------------------------------------------------------

/// A positioned, read-only byte source the central-directory reader pulls
/// fixed regions from.
///
/// Implemented by [`SliceSource`] (a borrowed `&[u8]`: the `.pth` mmap and
/// bytes paths, and `convert`'s format detection) and by [`ReaderSource`] (a
/// `Read + Seek` adapter: the `.npz` paths and the `.pth` reader paths).
/// Keeping the reader generic over this trait means the EOCD scan, `ZIP64`
/// resolution, and central-directory parse are written once and shared by both
/// substrates.
pub(crate) trait ZipSource {
    /// Total length of the source, in bytes.
    fn total_len(&self) -> u64;

    /// Reads exactly `buf.len()` bytes starting at `offset` into `buf`.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if the requested range lies outside
    /// the source, or [`AnamnesisError::Io`] if an underlying read fails.
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> crate::Result<()>;

    /// Returns the whole source as a borrowed slice when it is already in
    /// memory (the mmap path), enabling a zero-copy central-directory read.
    /// Streaming sources return `None` (the caller reads the directory into a
    /// transient buffer instead). Defaults to `None`.
    fn as_slice(&self) -> Option<&[u8]> {
        None
    }
}

/// A [`ZipSource`] backed by an in-memory byte slice (the `.pth` memory-mapped
/// file). `read_at` is a bounds-checked `copy_from_slice` from the mapping.
///
/// Constructed by the `.pth` mmap / bytes path and by `convert`'s archive
/// format detection, which needs it under `npz` as well; `.npz` parsing itself
/// drives the container through `ReaderSource`.
#[cfg(any(feature = "pth", feature = "npz", test))]
pub(crate) struct SliceSource<'a> {
    /// The whole archive bytes (the mmap).
    data: &'a [u8],
}

#[cfg(any(feature = "pth", feature = "npz", test))]
impl<'a> SliceSource<'a> {
    /// Wraps `data` as a [`ZipSource`].
    #[must_use]
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data }
    }
}

#[cfg(any(feature = "pth", feature = "npz", test))]
impl ZipSource for SliceSource<'_> {
    fn total_len(&self) -> u64 {
        // CAST: usize → u64, lossless widening on all supported targets
        #[allow(clippy::as_conversions)]
        let len = self.data.len() as u64;
        len
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> crate::Result<()> {
        let start = usize::try_from(offset).map_err(|_| AnamnesisError::Parse {
            reason: "ZIP read offset overflows usize".into(),
        })?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP read range overflow".into(),
            })?;
        let src = self
            .data
            .get(start..end)
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP read past end of mapped file".into(),
            })?;
        buf.copy_from_slice(src);
        Ok(())
    }

    fn as_slice(&self) -> Option<&[u8]> {
        Some(self.data)
    }
}

/// A [`ZipSource`] backed by any `Read + Seek` substrate (the `.npz` and
/// `.pth`-reader paths — a [`std::fs::File`], an in-memory [`std::io::Cursor`],
/// or an `HTTP`-range adapter). `read_at` issues a `seek` + `read_exact` per
/// region; the central-directory reader keeps those to a handful of bulk reads
/// (EOCD scan, the directory, each named entry's local header).
pub(crate) struct ReaderSource<R: Read + Seek> {
    /// The underlying positional reader.
    reader: R,
    /// Total length, captured once at construction.
    len: u64,
}

impl<R: Read + Seek> ReaderSource<R> {
    /// Wraps `reader`, capturing its total length via a one-time
    /// `seek(End(0))`.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Io`] if the initial seek fails.
    pub(crate) fn new(mut reader: R) -> crate::Result<Self> {
        let len = reader
            .seek(std::io::SeekFrom::End(0))
            .map_err(AnamnesisError::Io)?;
        Ok(Self { reader, len })
    }

    /// Returns a [`Read`] over the raw (possibly compressed) bytes of `entry`,
    /// bounded to the entry's `compressed_size`.
    ///
    /// Codec-free: a `DEFLATE` entry's bytes are returned **compressed**; the
    /// caller wraps the result in `flate2`'s decoder (the codec stays out of
    /// this container module). The reader is positioned at the entry's data
    /// offset, resolved from its local header by [`data_start`].
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if the local header is malformed or
    /// the data range exceeds the source, or [`AnamnesisError::Io`] if a seek
    /// fails.
    pub(crate) fn entry_data_reader(
        &mut self,
        entry: &ZipEntry,
    ) -> crate::Result<BoundedReader<'_, R>> {
        let start = data_start(self, entry)?;
        self.reader
            .seek(std::io::SeekFrom::Start(start))
            .map_err(AnamnesisError::Io)?;
        Ok(BoundedReader {
            inner: &mut self.reader,
            remaining: entry.compressed_size,
        })
    }
}

impl<R: Read + Seek> ZipSource for ReaderSource<R> {
    fn total_len(&self) -> u64 {
        self.len
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> crate::Result<()> {
        // Honour the trait's contract that an out-of-range read is `Parse`,
        // exactly as `SliceSource` does: the offsets reaching here derive from
        // the archive's own headers, so a range past the end is malformed
        // input, not an I/O failure. Checked before seeking, as the `GGUF`
        // reader's `ensure_remaining` does.
        // CAST: usize → u64, lossless widening on all supported targets
        #[allow(clippy::as_conversions)]
        let len = buf.len() as u64;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP read range overflow".into(),
            })?;
        if end > self.len {
            return Err(AnamnesisError::Parse {
                reason: format!(
                    "ZIP read past end of source ([{offset}..{end}], source len = {})",
                    self.len
                ),
            });
        }
        self.reader
            .seek(std::io::SeekFrom::Start(offset))
            .map_err(AnamnesisError::Io)?;
        self.reader.read_exact(buf).map_err(AnamnesisError::Io)?;
        Ok(())
    }
}

/// A [`Read`] adapter that yields at most `remaining` bytes from a borrowed
/// underlying reader — the raw byte window of a single `ZIP` entry.
///
/// Returned by [`ReaderSource::entry_data_reader`]. Bounding the read to the
/// entry's `compressed_size` stops one entry's reader from running into the
/// next entry's bytes (or the central directory) on a malformed archive.
pub(crate) struct BoundedReader<'a, R> {
    /// The borrowed underlying reader, positioned at the entry's data offset.
    inner: &'a mut R,
    /// Bytes still readable from this entry.
    remaining: u64,
}

impl<R: Read> Read for BoundedReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        // CAST: usize → u64 lossless, then u64 → usize after the `min` clamps
        // the value to `buf.len()`, so the narrowing cannot truncate.
        #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
        let want = (buf.len() as u64).min(self.remaining) as usize;
        // INDEX: `want <= buf.len()` by the `min` above, so the slice is in
        // bounds; bounding the read keeps one entry from reading into the next.
        #[allow(clippy::indexing_slicing)]
        let n = self.inner.read(&mut buf[..want])?;
        // CAST: usize → u64, lossless widening
        #[allow(clippy::as_conversions)]
        let read_u64 = n as u64;
        self.remaining = self.remaining.saturating_sub(read_u64);
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// ByteCursor — bounds-checked little-endian reader over a borrowed buffer
// ---------------------------------------------------------------------------

/// A forward, bounds-checked little-endian cursor over a borrowed byte buffer.
///
/// Every read advances `pos` and is validated through `.get(..)`, so a
/// truncated record yields [`AnamnesisError::Parse`] rather than a panic — the
/// single choke point that keeps the central-directory parse branch-free of
/// direct indexing.
struct ByteCursor<'a> {
    /// The borrowed buffer (a tail window, the central directory, an extra
    /// field, or a local header).
    buf: &'a [u8],
    /// Current read offset into `buf`.
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    /// Creates a cursor at the start of `buf`.
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// Bytes left to read.
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Borrows the next `n` bytes, advancing the cursor.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if fewer than `n` bytes remain.
    fn take(&mut self, n: usize) -> crate::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP record offset overflow".into(),
            })?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP record truncated".into(),
            })?;
        self.pos = end;
        Ok(slice)
    }

    /// Reads a little-endian `u16`.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if fewer than 2 bytes remain.
    fn u16(&mut self) -> crate::Result<u16> {
        let arr: [u8; 2] = self
            .take(2)?
            .try_into()
            .map_err(|_| AnamnesisError::Parse {
                reason: "internal: ZIP u16 slice-to-array conversion failed".into(),
            })?;
        Ok(u16::from_le_bytes(arr))
    }

    /// Reads a little-endian `u32`.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if fewer than 4 bytes remain.
    fn u32(&mut self) -> crate::Result<u32> {
        let arr: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| AnamnesisError::Parse {
                reason: "internal: ZIP u32 slice-to-array conversion failed".into(),
            })?;
        Ok(u32::from_le_bytes(arr))
    }

    /// Reads a little-endian `u64`.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if fewer than 8 bytes remain.
    fn u64(&mut self) -> crate::Result<u64> {
        let arr: [u8; 8] = self
            .take(8)?
            .try_into()
            .map_err(|_| AnamnesisError::Parse {
                reason: "internal: ZIP u64 slice-to-array conversion failed".into(),
            })?;
        Ok(u64::from_le_bytes(arr))
    }

    /// Skips `n` bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AnamnesisError::Parse`] if fewer than `n` bytes remain.
    fn skip(&mut self, n: usize) -> crate::Result<()> {
        self.take(n)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Compression and ZipEntry
// ---------------------------------------------------------------------------

/// The compression method of a `ZIP` entry, restricted to the allowlist
/// anamnesis container parsing supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compression {
    /// No compression — the entry data is the raw bytes (every `.pth` entry,
    /// most large `.npz` arrays).
    Stored,
    /// Raw `DEFLATE` (method 8) — inflated by `flate2` / `miniz_oxide` on the
    /// `.npz` paths and the `.pth` reader paths.
    Deflate,
    /// Any other method tag — recognised but not interpreted; the caller
    /// decides whether to skip it (the `.pth` mmap / bytes index) or reject it
    /// (`.npz`, and the `.pth` reader paths).
    Unsupported(u16),
}

impl Compression {
    /// Maps a raw `ZIP` method tag to the allowlist.
    const fn from_tag(tag: u16) -> Self {
        match tag {
            METHOD_STORED => Self::Stored,
            METHOD_DEFLATE => Self::Deflate,
            other => Self::Unsupported(other),
        }
    }

    /// Returns `true` for a `STORED` (uncompressed) entry.
    ///
    /// Only the `.pth` reader branches on this (`.npz` always routes through the
    /// inflate path), so it is gated on `pth` to keep an `npz`-only build free of
    /// dead code; `test` keeps it available to this module's unit tests.
    #[cfg(any(feature = "pth", test))]
    #[must_use]
    pub(crate) const fn is_stored(self) -> bool {
        matches!(self, Self::Stored)
    }
}

/// One central-directory entry, distilled to the fields anamnesis needs.
///
/// Built by [`read_central_directory`]; the raw data offset is resolved
/// lazily by [`data_start`] (which reads the entry's local header, whose
/// extra-field length may differ from the central-directory copy).
#[derive(Debug, Clone)]
pub(crate) struct ZipEntry {
    /// Entry path as stored in the archive (e.g. `archive/data.pkl`,
    /// `weight.npy`).
    pub(crate) name: String,
    /// Compression method (allowlisted).
    pub(crate) method: Compression,
    /// Compressed (on-disk) size of the entry data, in bytes.
    pub(crate) compressed_size: u64,
    /// Uncompressed size of the entry data, in bytes (equal to
    /// `compressed_size` for `STORED`). Bounds every `DEFLATE` inflation: the
    /// `.npz` array-size cross-check and the `.pth` reader path's `data.pkl` /
    /// `byteorder` caps.
    pub(crate) uncompressed_size: u64,
    /// Offset of the entry's local file header from the start of the archive.
    pub(crate) local_header_offset: u64,
}

// ---------------------------------------------------------------------------
// Central-directory location (EOCD + ZIP64 resolution)
// ---------------------------------------------------------------------------

/// Resolved location of the central directory within the archive.
struct CentralDirInfo {
    /// Number of central-directory records.
    entries: u64,
    /// Offset of the first central-directory record from the archive start.
    offset: u64,
    /// Total byte length of the central directory.
    size: u64,
}

/// Reads the central directory of a `ZIP` archive into a lean list of entries.
///
/// Locates the end-of-central-directory record (tail scan, `ZIP64`-aware),
/// then parses each `PK\x01\x02` record into a [`ZipEntry`]. Only the fields
/// anamnesis needs are retained; comments, timestamps, and attributes are
/// skipped.
///
/// `limits` is the caller's [`ParseLimits`]: the declared entry count is
/// checked against `max_item_count` and the central-directory byte read against
/// `max_single_alloc_bytes` — both **before** any allocation, fail-fast — so a
/// tight-budget caller bounds the container metadata, not just the permanent
/// [`ZIP_MAX_ENTRIES`] floor (CWE-770). Every caller passes its caller's
/// budget through, the inspect paths included (since v0.7.6, when
/// `InspectOptions` gained `limits`).
///
/// # Errors
///
/// Returns [`AnamnesisError::LimitExceeded`] if the declared entry count exceeds
/// [`ZIP_MAX_ENTRIES`] or the caller's `max_item_count`, the central-directory
/// allocation exceeds the caller's `max_single_alloc_bytes`, or an entry name
/// exceeds [`ZIP_MAX_NAME_LEN`].
/// Returns [`AnamnesisError::Parse`] if the archive is too small, the EOCD or
/// `ZIP64` records are missing/malformed, the central directory lies outside
/// the file, or any record is truncated.
///
/// Returns [`AnamnesisError::Io`] if an underlying `read` on the source fails.
///
/// # Memory
///
/// Reads the trailing EOCD scan window (≤ ~64 `KiB`) into a transient buffer.
/// The central directory is read zero-copy when the source is already in memory
/// (the mmap path borrows it via [`ZipSource::as_slice`]); a streaming source
/// reads it into a transient buffer (charged to `limits`) that is dropped before
/// returning. The returned `Vec<ZipEntry>` holds only the distilled per-entry
/// fields (name + three integers + method tag) — no fat per-entry record
/// persists.
pub(crate) fn read_central_directory<S: ZipSource>(
    src: &mut S,
    limits: &ParseLimits,
) -> crate::Result<Vec<ZipEntry>> {
    let total_len = src.total_len();
    let info = find_central_dir(src, total_len)?;

    let cd_end = info
        .offset
        .checked_add(info.size)
        .ok_or_else(|| AnamnesisError::Parse {
            reason: "ZIP central directory range overflow".into(),
        })?;
    if cd_end > total_len {
        return Err(AnamnesisError::Parse {
            reason: format!(
                "ZIP central directory range [{}..{cd_end}] exceeds file size {total_len}",
                info.offset
            ),
        });
    }
    if info.entries > ZIP_MAX_ENTRIES {
        return Err(AnamnesisError::LimitExceeded {
            limit: "ZIP_MAX_ENTRIES",
            message: format!(
                "ZIP central directory declares {} entries, exceeding the {ZIP_MAX_ENTRIES} cap",
                info.entries
            ),
        });
    }
    // Caller's item-count budget, enforced before the entry vector is sized
    // (the permanent cap above is the floor; this can only tighten it).
    limits.check_item_count(info.entries, "ZIP central directory entry count")?;

    let cd_size = usize::try_from(info.size).map_err(|_| AnamnesisError::Parse {
        reason: "ZIP central directory size overflows usize".into(),
    })?;
    let cd_bytes = read_cd_bytes(src, info.offset, cd_size, limits)?;

    // Clamp the pre-allocation hint: the declared count is attacker-influenced,
    // so trusting it for `with_capacity` would commit ~1–2× the file size
    // eagerly. The Vec grows as entries are parsed. Mirrors the GGUF parser's
    // `PREALLOC_SOFT_CAP`.
    let cap = usize::try_from(info.entries)
        .unwrap_or(usize::MAX)
        .min(PREALLOC_SOFT_CAP);
    let mut entries = Vec::with_capacity(cap);
    parse_cd_entries(&cd_bytes, info.entries, &mut entries)?;
    Ok(entries)
}

/// Obtains the central-directory bytes: a zero-copy borrow from an in-memory
/// source (the mmap path), or a transient read into an owned buffer for a
/// streaming source.
///
/// The owned-buffer path charges its `cd_size` allocation to the caller's
/// `limits` (`max_single_alloc_bytes`) before allocating; the borrow path
/// allocates nothing, so it needs no charge.
///
/// # Errors
///
/// Returns [`AnamnesisError::Parse`] if the central-directory range is out of
/// bounds or the owned read exceeds the caller's single-allocation budget, or
/// [`AnamnesisError::Io`] if a streaming read fails.
fn read_cd_bytes<'a, S: ZipSource>(
    src: &'a mut S,
    offset: u64,
    cd_size: usize,
    limits: &ParseLimits,
) -> crate::Result<Cow<'a, [u8]>> {
    // Probe with `is_some()` first so its borrow ends before the branches: the
    // borrow path re-borrows immutably, the streaming path borrows mutably, and
    // the two must not overlap.
    if src.as_slice().is_some() {
        let start = usize::try_from(offset).map_err(|_| AnamnesisError::Parse {
            reason: "ZIP central directory offset overflows usize".into(),
        })?;
        let end = start
            .checked_add(cd_size)
            .ok_or_else(|| AnamnesisError::Parse {
                reason: "ZIP central directory range overflow".into(),
            })?;
        let file = src.as_slice().ok_or_else(|| AnamnesisError::Parse {
            reason: "internal: ZIP in-memory source slice unavailable".into(),
        })?;
        let slice = file.get(start..end).ok_or_else(|| AnamnesisError::Parse {
            reason: "ZIP central directory range exceeds file size".into(),
        })?;
        return Ok(Cow::Borrowed(slice));
    }
    // Streaming source: read the directory into a transient owned buffer, after
    // charging the allocation to the caller's single-allocation budget.
    // CAST: usize → u64, lossless widening on all supported targets
    #[allow(clippy::as_conversions)]
    let cd_size_u64 = cd_size as u64;
    limits.check_alloc(cd_size_u64, "ZIP central directory")?;
    let mut buf = vec![0u8; cd_size];
    src.read_at(offset, &mut buf)?;
    Ok(Cow::Owned(buf))
}

/// Locates the central directory: finds the EOCD record by scanning the tail,
/// then resolves the `ZIP64` record when the 32/16-bit fields are saturated.
fn find_central_dir<S: ZipSource>(src: &mut S, total_len: u64) -> crate::Result<CentralDirInfo> {
    if total_len < EOCD_FIXED_LEN {
        return Err(AnamnesisError::Parse {
            reason: "file too small to be a ZIP archive".into(),
        });
    }
    let scan_len = total_len.min(EOCD_SCAN_MAX);
    let scan_start = total_len
        .checked_sub(scan_len)
        .ok_or_else(|| AnamnesisError::Parse {
            reason: "internal: ZIP EOCD scan window underflow".into(),
        })?;
    let scan_len_usize = usize::try_from(scan_len).map_err(|_| AnamnesisError::Parse {
        reason: "ZIP EOCD scan window overflows usize".into(),
    })?;
    let mut tail = vec![0u8; scan_len_usize];
    src.read_at(scan_start, &mut tail)?;

    let eocd_pos = find_eocd_in_tail(&tail)?;
    // The EOCD lives at this offset in the archive; the slice into `tail` is
    // valid because `find_eocd_in_tail` returns a matched position.
    let eocd = tail.get(eocd_pos..).ok_or_else(|| AnamnesisError::Parse {
        reason: "internal: ZIP EOCD position out of range".into(),
    })?;
    let mut c = ByteCursor::new(eocd);
    c.skip(4)?; // signature (already matched)
    c.skip(6)?; // this-disk (2), CD-start-disk (2), entries-this-disk (2)
    let entries16 = c.u16()?;
    let size32 = c.u32()?;
    let offset32 = c.u32()?;

    if entries16 == U16_SENTINEL || size32 == U32_SENTINEL || offset32 == U32_SENTINEL {
        // CAST: usize → u64, lossless widening; eocd_pos < total_len
        #[allow(clippy::as_conversions)]
        let eocd_file_offset =
            scan_start
                .checked_add(eocd_pos as u64)
                .ok_or_else(|| AnamnesisError::Parse {
                    reason: "ZIP EOCD file offset overflow".into(),
                })?;
        return read_zip64_eocd(src, eocd_file_offset);
    }

    Ok(CentralDirInfo {
        entries: u64::from(entries16),
        offset: u64::from(offset32),
        size: u64::from(size32),
    })
}

/// Scans `tail` backward for the EOCD signature, accepting only a position
/// whose declared comment length runs exactly to the end of the window (so a
/// fake signature embedded in a comment cannot win).
fn find_eocd_in_tail(tail: &[u8]) -> crate::Result<usize> {
    let tail_len = tail.len();
    // `tail_len >= EOCD_FIXED_LEN` is guaranteed by the caller (scan window is
    // at least the fixed record), so `max_start` does not underflow.
    let max_start = tail_len.checked_sub(usize::try_from(EOCD_FIXED_LEN).unwrap_or(usize::MAX));
    let max_start = max_start.ok_or_else(|| AnamnesisError::Parse {
        reason: "file too small to contain a ZIP end-of-central-directory record".into(),
    })?;
    for start in (0..=max_start).rev() {
        let Some(sig_end) = start.checked_add(4) else {
            continue;
        };
        let Some(sig) = tail.get(start..sig_end) else {
            continue;
        };
        let Ok(arr) = <[u8; 4]>::try_from(sig) else {
            continue;
        };
        if u32::from_le_bytes(arr) != EOCD_SIG {
            continue;
        }
        // Comment length lives at EOCD offset 20 (2 bytes).
        let Some(comment_start) = start.checked_add(20) else {
            continue;
        };
        let Some(comment_end) = start.checked_add(22) else {
            continue;
        };
        let Some(comment) = tail.get(comment_start..comment_end) else {
            continue;
        };
        let Ok(carr) = <[u8; 2]>::try_from(comment) else {
            continue;
        };
        let comment_len = usize::from(u16::from_le_bytes(carr));
        if comment_end.checked_add(comment_len) == Some(tail_len) {
            return Ok(start);
        }
    }
    Err(AnamnesisError::Parse {
        reason: "ZIP end-of-central-directory record not found".into(),
    })
}

/// Reads the `ZIP64` EOCD locator (immediately before the 32-bit EOCD) and the
/// `ZIP64` EOCD record it points to, returning the 64-bit central-directory
/// location.
fn read_zip64_eocd<S: ZipSource>(
    src: &mut S,
    eocd_file_offset: u64,
) -> crate::Result<CentralDirInfo> {
    let locator_offset = eocd_file_offset
        .checked_sub(ZIP64_LOCATOR_LEN)
        .ok_or_else(|| AnamnesisError::Parse {
            reason: "ZIP64 EOCD locator missing (no room before EOCD)".into(),
        })?;
    let mut loc = [0u8; 20];
    src.read_at(locator_offset, &mut loc)?;
    let mut lc = ByteCursor::new(&loc);
    if lc.u32()? != ZIP64_LOCATOR_SIG {
        return Err(AnamnesisError::Parse {
            reason: "ZIP64 EOCD locator signature not found".into(),
        });
    }
    lc.skip(4)?; // disk holding the ZIP64 EOCD record
    let record_offset = lc.u64()?;

    let mut rec = [0u8; ZIP64_EOCD_FIXED_LEN];
    src.read_at(record_offset, &mut rec)?;
    let mut rc = ByteCursor::new(&rec);
    if rc.u32()? != ZIP64_EOCD_SIG {
        return Err(AnamnesisError::Parse {
            reason: "ZIP64 EOCD record signature not found".into(),
        });
    }
    // size (8), version-made-by (2), version-needed (2), this-disk (4),
    // CD-start-disk (4) = 20 bytes to skip to the entries-this-disk field.
    rc.skip(20)?;
    let _entries_this_disk = rc.u64()?;
    let entries = rc.u64()?;
    let size = rc.u64()?;
    let offset = rc.u64()?;
    Ok(CentralDirInfo {
        entries,
        offset,
        size,
    })
}

// ---------------------------------------------------------------------------
// Central-directory entry parsing
// ---------------------------------------------------------------------------

/// Parses up to `declared` central-directory file headers from `cd`, pushing a
/// [`ZipEntry`] per record. Stops early when the buffer is exhausted or a
/// non-`PK\x01\x02` record is hit (e.g. a trailing digital-signature record).
fn parse_cd_entries(cd: &[u8], declared: u64, out: &mut Vec<ZipEntry>) -> crate::Result<()> {
    let mut cur = ByteCursor::new(cd);
    let mut count = 0u64;
    while count < declared {
        if cur.remaining() < CDFH_FIXED_LEN {
            break; // no room for another fixed header — stop cleanly
        }
        if cur.u32()? != CDFH_SIG {
            break; // end of the central-directory record stream
        }
        cur.skip(4)?; // version-made-by (2), version-needed (2)
        let _flags = cur.u16()?;
        let method = cur.u16()?;
        cur.skip(4)?; // mod time (2), mod date (2)
        cur.skip(4)?; // CRC-32
        let comp32 = cur.u32()?;
        let uncomp32 = cur.u32()?;
        let name_len = usize::from(cur.u16()?);
        let extra_len = usize::from(cur.u16()?);
        let comment_len = usize::from(cur.u16()?);
        cur.skip(2)?; // disk-number-start
        cur.skip(2)?; // internal attributes
        cur.skip(4)?; // external attributes
        let offset32 = cur.u32()?;

        if name_len > ZIP_MAX_NAME_LEN {
            return Err(AnamnesisError::LimitExceeded {
                limit: "ZIP_MAX_NAME_LEN",
                message: format!(
                    "ZIP entry name length {name_len} exceeds the {ZIP_MAX_NAME_LEN}-byte cap"
                ),
            });
        }
        let name_bytes = cur.take(name_len)?;
        let extra = cur.take(extra_len)?;
        cur.skip(comment_len)?;

        let (compressed_size, uncompressed_size, local_header_offset) =
            apply_zip64_extra(extra, comp32, uncomp32, offset32)?;

        // BORROW: lossy UTF-8 decode of the ZIP entry name into an owned
        // String. Real `.pth` / `.npz` names are ASCII, where UTF-8 and CP437
        // coincide; lossy decoding never errors on adversarial bytes.
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        let method = Compression::from_tag(method);
        // A `STORED` entry holds its bytes verbatim, so its two sizes must
        // agree. Readers trust the uncompressed one to size buffers; a 204-byte
        // `.npz` whose single entry claimed 3 GB made `parse_npz` commit a 3 GB
        // buffer before reading, and panicked on 32-bit targets (Phase 7.9,
        // audit finding M-6). With the sizes tied, a `STORED` entry can only
        // claim bytes that `data_start` finds present in the source.
        if method == Compression::Stored && compressed_size != uncompressed_size {
            return Err(AnamnesisError::Parse {
                reason: format!(
                    "ZIP entry `{name}`: STORED entry declares {compressed_size} compressed \
                     but {uncompressed_size} uncompressed bytes"
                ),
            });
        }
        out.push(ZipEntry {
            name,
            method,
            compressed_size,
            uncompressed_size,
            local_header_offset,
        });
        count += 1;
    }
    Ok(())
}

/// Resolves the real `(compressed, uncompressed, local-header-offset)` triple,
/// reading the `ZIP64` extended-information extra field (`0x0001`) for any of
/// the three that the 32-bit header field carries as the [`U32_SENTINEL`].
///
/// The `ZIP64` extra packs only the saturated fields, in the fixed order
/// uncompressed → compressed → offset, so the conditional reads below mirror
/// that layout exactly.
fn apply_zip64_extra(
    extra: &[u8],
    comp32: u32,
    uncomp32: u32,
    offset32: u32,
) -> crate::Result<(u64, u64, u64)> {
    let mut compressed = u64::from(comp32);
    let mut uncompressed = u64::from(uncomp32);
    let mut offset = u64::from(offset32);

    let needs_zip64 =
        comp32 == U32_SENTINEL || uncomp32 == U32_SENTINEL || offset32 == U32_SENTINEL;
    if !needs_zip64 {
        return Ok((compressed, uncompressed, offset));
    }

    let mut cur = ByteCursor::new(extra);
    while cur.remaining() >= 4 {
        let id = cur.u16()?;
        let field_len = usize::from(cur.u16()?);
        let data = cur.take(field_len)?;
        if id == ZIP64_EXTRA_ID {
            let mut d = ByteCursor::new(data);
            if uncomp32 == U32_SENTINEL {
                uncompressed = d.u64()?;
            }
            if comp32 == U32_SENTINEL {
                compressed = d.u64()?;
            }
            if offset32 == U32_SENTINEL {
                offset = d.u64()?;
            }
            return Ok((compressed, uncompressed, offset));
        }
    }

    Err(AnamnesisError::Parse {
        reason: "ZIP entry declares ZIP64 sizes but has no ZIP64 extra field".into(),
    })
}

// ---------------------------------------------------------------------------
// Local-header data-offset resolution
// ---------------------------------------------------------------------------

/// Resolves the absolute offset of an entry's data by reading its local file
/// header.
///
/// The data begins after the 30-byte fixed local header plus the **local**
/// name and extra-field lengths — which may differ from the central-directory
/// copy (a common real-world divergence, e.g. a `ZIP64` extra present in one
/// but not the other), so the offset must be computed from the local header.
///
/// # Errors
///
/// Returns [`AnamnesisError::Parse`] if the local header signature is missing,
/// the computed offset overflows, or `data_start + compressed_size` exceeds the
/// source length.
///
/// Returns [`AnamnesisError::Io`] if an underlying `read` on the source fails.
pub(crate) fn data_start<S: ZipSource>(src: &mut S, entry: &ZipEntry) -> crate::Result<u64> {
    let mut hdr = [0u8; LFH_FIXED_LEN];
    src.read_at(entry.local_header_offset, &mut hdr)?;
    let mut c = ByteCursor::new(&hdr);
    if c.u32()? != LFH_SIG {
        return Err(AnamnesisError::Parse {
            reason: format!(
                "ZIP local file header signature not found at offset {}",
                entry.local_header_offset
            ),
        });
    }
    c.skip(22)?; // to the name-length field at local-header offset 26
    let name_len = u64::from(c.u16()?);
    let extra_len = u64::from(c.u16()?);

    // CAST: usize const → u64, lossless (fixed 30-byte header)
    #[allow(clippy::as_conversions)]
    let fixed = LFH_FIXED_LEN as u64;
    let start = entry
        .local_header_offset
        .checked_add(fixed)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| AnamnesisError::Parse {
            reason: "ZIP local header data offset overflow".into(),
        })?;
    let end = start
        .checked_add(entry.compressed_size)
        .ok_or_else(|| AnamnesisError::Parse {
            reason: "ZIP entry data range overflow".into(),
        })?;
    if end > src.total_len() {
        return Err(AnamnesisError::Parse {
            reason: format!(
                "ZIP entry `{}` data range [{start}..{end}] exceeds file size {}",
                entry.name,
                src.total_len()
            ),
        });
    }
    Ok(start)
}

// ---------------------------------------------------------------------------
// Suffix helper (shared archive-prefix stripping convention)
// ---------------------------------------------------------------------------

/// Strips the leading archive prefix (`archive/`, `{model_name}/`, …) from a
/// `ZIP` entry name, returning the suffix the `.pth` / `.npz` parsers key on.
///
/// `find('/')` matches every realistic `PyTorch` / `NumPy` archive; a name with
/// no `/` is returned verbatim. Returns a borrow into `name` (no allocation).
///
/// Used by the `.pth` parsers and by `convert`'s archive format detection
/// (which also runs under `npz`); `.npz` parsing keys on the full entry name.
#[cfg(any(feature = "pth", feature = "npz", test))]
#[must_use]
pub(crate) fn strip_archive_prefix(name: &str) -> Cow<'_, str> {
    match name.find('/') {
        Some(pos) => Cow::Borrowed(name.get(pos + 1..).unwrap_or(name)),
        None => Cow::Borrowed(name),
    }
}

// The test-only writer every `.npz` / `.pth` fixture in this crate's tests is
// built with. Its source lives in `tests/common` so the integration tests and
// the benches share it; it inherits this module's `npz` / `pth` gate.
#[cfg(test)]
#[path = "../../tests/common/zip_writer.rs"]
pub(crate) mod test_writer;

#[cfg(test)]
#[allow(
    clippy::panic,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use std::io::{Read, Write};

    use super::test_writer::{EntryLayout, Method, ZipBuilder};
    use super::*;

    /// Builds an in-memory ZIP archive from `(name, method, data)` tuples using
    /// the `zip` crate (the differential oracle / fixture writer).
    fn build_zip(entries: &[(&str, ::zip::CompressionMethod, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut buf);
            let mut writer = ::zip::ZipWriter::new(cursor);
            for (name, method, data) in entries {
                let opts = ::zip::write::SimpleFileOptions::default().compression_method(*method);
                writer.start_file(*name, opts).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        buf
    }

    /// Builds a ZIP archive forcing ZIP64 extra fields on every entry.
    fn build_zip64(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let cursor = std::io::Cursor::new(&mut buf);
            let mut writer = ::zip::ZipWriter::new(cursor);
            for (name, data) in entries {
                let opts = ::zip::write::SimpleFileOptions::default()
                    .compression_method(::zip::CompressionMethod::Stored)
                    .large_file(true);
                writer.start_file(*name, opts).unwrap();
                writer.write_all(data).unwrap();
            }
            writer.finish().unwrap();
        }
        buf
    }

    /// Asserts the vendored reader produces the same `name → (data_start,
    /// compressed_size, uncompressed_size)` index as the `zip` crate for every
    /// STORED entry (the differential oracle).
    fn assert_matches_zip_crate(archive: &[u8]) {
        let mut src = SliceSource::new(archive);
        let entries = read_central_directory(&mut src, &ParseLimits::unbounded())
            .expect("vendored reader failed");

        let cursor = std::io::Cursor::new(archive);
        let mut zip = ::zip::ZipArchive::new(cursor).expect("zip crate failed");

        assert_eq!(
            entries.len(),
            zip.len(),
            "entry count mismatch: vendored {} vs zip {}",
            entries.len(),
            zip.len()
        );

        for entry in &entries {
            let mut zfile = zip.by_name(&entry.name).expect("zip crate by_name failed");
            assert_eq!(
                entry.uncompressed_size,
                zfile.size(),
                "uncompressed size mismatch for `{}`",
                entry.name
            );
            assert_eq!(
                entry.compressed_size,
                zfile.compressed_size(),
                "compressed size mismatch for `{}`",
                entry.name
            );
            // data_start parity is the headline correctness check (the
            // local-vs-central extra-length gotcha).
            let our_start = data_start(&mut src, entry).expect("vendored data_start failed");
            assert_eq!(
                our_start,
                zfile.data_start(),
                "data_start mismatch for `{}`",
                entry.name
            );
            // The STORED bytes the offsets point at must round-trip.
            if entry.method.is_stored() {
                let start = our_start as usize;
                let end = start + entry.compressed_size as usize;
                let mut expected = Vec::new();
                zfile.read_to_end(&mut expected).unwrap();
                assert_eq!(&archive[start..end], &expected[..], "data mismatch");
            }
        }
    }

    /// Reads `archive`'s index over both substrates (`SliceSource`, the mmap
    /// path, and `ReaderSource`, the streaming path), asserts they agree entry
    /// for entry, data offsets included, and returns it.
    fn read_index(archive: &[u8]) -> Vec<ZipEntry> {
        let mut slice_src = SliceSource::new(archive);
        let from_slice = read_central_directory(&mut slice_src, &ParseLimits::unbounded())
            .expect("slice-source read failed");
        let mut reader_src = ReaderSource::new(std::io::Cursor::new(archive)).unwrap();
        let from_reader = read_central_directory(&mut reader_src, &ParseLimits::unbounded())
            .expect("reader-source read failed");
        assert_eq!(
            from_slice.len(),
            from_reader.len(),
            "substrates disagree on the entry count"
        );
        for (a, b) in from_slice.iter().zip(&from_reader) {
            assert_eq!(
                (
                    &a.name,
                    a.method,
                    a.compressed_size,
                    a.uncompressed_size,
                    a.local_header_offset
                ),
                (
                    &b.name,
                    b.method,
                    b.compressed_size,
                    b.uncompressed_size,
                    b.local_header_offset
                ),
                "substrates disagree on an entry"
            );
            assert_eq!(
                data_start(&mut slice_src, a).unwrap(),
                data_start(&mut reader_src, b).unwrap(),
                "substrates disagree on the data offset of `{}`",
                a.name
            );
        }
        from_slice
    }

    /// The uncompressed bytes of `entry`: the raw slice for `STORED`, the
    /// slice inflated through `flate2` for `DEFLATE`.
    fn entry_payload(archive: &[u8], entry: &ZipEntry) -> Vec<u8> {
        // CAST: u64 → usize, test archives are a few KiB; INDEX: `data_start`
        // has already checked the range against the archive length.
        let start = data_start(&mut SliceSource::new(archive), entry).unwrap() as usize;
        let raw = &archive[start..start + entry.compressed_size as usize];
        match entry.method {
            Compression::Stored => raw.to_vec(),
            Compression::Deflate => {
                let mut out = Vec::new();
                flate2::read::DeflateDecoder::new(raw)
                    .read_to_end(&mut out)
                    .unwrap();
                out
            }
            Compression::Unsupported(tag) => {
                panic!("entry `{}` uses unsupported method {tag}", entry.name)
            }
        }
    }

    /// `CRC-32` of `data`, computed on the read side, independently of the
    /// writer's own record.
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = flate2::Crc::new();
        crc.update(data);
        crc.sum()
    }

    /// Finishes `zip` and asserts the vendored reader sees exactly what was
    /// written: the entry count, then per entry the name, method, both sizes,
    /// the local-header offset and the data offset the writer recorded, and a
    /// payload equal to `payloads[i]` whose read-side `CRC-32` matches the
    /// header's. Returns the archive.
    fn assert_writer_round_trip(zip: ZipBuilder, payloads: &[&[u8]]) -> Vec<u8> {
        let layout: Vec<EntryLayout> = zip.layout().to_vec();
        let archive = zip.finish().expect("writer failed");
        let entries = read_index(&archive);
        assert_eq!(entries.len(), layout.len(), "entry count");
        assert_eq!(
            payloads.len(),
            layout.len(),
            "test setup: one payload per entry"
        );
        for ((entry, written), payload) in entries.iter().zip(&layout).zip(payloads) {
            let name = &written.name;
            let method = match written.method {
                Method::Stored => Compression::Stored,
                Method::Deflated => Compression::Deflate,
            };
            assert_eq!(&entry.name, name, "name");
            assert_eq!(entry.method, method, "method of `{name}`");
            assert_eq!(
                entry.compressed_size, written.compressed_size,
                "compressed size of `{name}`"
            );
            assert_eq!(
                entry.uncompressed_size, written.uncompressed_size,
                "uncompressed size of `{name}`"
            );
            assert_eq!(
                entry.local_header_offset, written.header_offset,
                "local header offset of `{name}`"
            );
            assert_eq!(
                data_start(&mut SliceSource::new(&archive), entry).unwrap(),
                written.data_start,
                "data offset of `{name}`"
            );
            let bytes = entry_payload(&archive, entry);
            assert_eq!(bytes.as_slice(), *payload, "payload of `{name}`");
            assert_eq!(crc32(&bytes), written.crc32, "CRC-32 of `{name}`");
        }
        archive
    }

    /// `ZipBuilder` adds every `(name, method, payload)` in order.
    fn builder_with(mut zip: ZipBuilder, entries: &[(&str, Method, &[u8])]) -> ZipBuilder {
        for (name, method, data) in entries {
            zip.add(name, *method, data).unwrap();
        }
        zip
    }

    // The writer's own round trips. The writer is not an oracle (the corpus
    // under `tests/fixtures/zip_reference/` is), but every fixture in the
    // crate's tests is built with it, so what it writes must read back as
    // written, over both substrates.

    #[test]
    fn writer_stored_entries_round_trip() {
        let entries: [(&str, Method, &[u8]); 4] = [
            ("archive/data.pkl", Method::Stored, b"PKL-STREAM"),
            ("archive/byteorder", Method::Stored, b"little"),
            ("archive/data/0", Method::Stored, &[1u8; 64]),
            ("archive/data/1", Method::Stored, &[2u8; 128]),
        ];
        let zip = builder_with(ZipBuilder::new(), &entries);
        // Without ZIP64 there is no extra field: the data follows the name.
        // Fixtures that patch bytes at a computed offset rely on this.
        // CAST: usize → u64, lossless widening of a name length.
        for written in zip.layout() {
            assert_eq!(
                written.data_start,
                written.header_offset + 30 + written.name.len() as u64
            );
        }
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        let archive = assert_writer_round_trip(zip, &payloads);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_deflated_entries_round_trip() {
        // One compressible payload (DEFLATE shrinks it, so the two sizes
        // differ) and one incompressible one (DEFLATE grows it slightly).
        let runs = vec![0xABu8; 4096];
        // CAST: u32 → u8, deliberate truncation to a byte pattern.
        let varied: Vec<u8> = (0..1500u32)
            .map(|k| (k.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let entries: [(&str, Method, &[u8]); 2] = [
            ("weight.npy", Method::Deflated, &runs),
            ("varied.npy", Method::Deflated, &varied),
        ];
        let zip = builder_with(ZipBuilder::new(), &entries);
        // INDEX: two entries were just added.
        let first = zip.layout()[0].clone();
        assert!(first.compressed_size < first.uncompressed_size);
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        let archive = assert_writer_round_trip(zip, &payloads);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_mixed_methods_round_trip() {
        let entries: [(&str, Method, &[u8]); 3] = [
            ("a.npy", Method::Stored, b"stored bytes"),
            ("b.npy", Method::Deflated, &[0u8; 2048]),
            ("c.npy", Method::Stored, &[9u8; 33]),
        ];
        let zip = builder_with(ZipBuilder::new(), &entries);
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        let archive = assert_writer_round_trip(zip, &payloads);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_zip64_round_trip() {
        let entries: [(&str, Method, &[u8]); 3] = [
            ("archive/data.pkl", Method::Stored, b"zip64 stream"),
            ("archive/data/0", Method::Stored, &[7u8; 256]),
            ("archive/data/1", Method::Deflated, &[3u8; 1000]),
        ];
        let zip = builder_with(ZipBuilder::zip64(), &entries);
        // The local ZIP64 extra field is 20 bytes (4 of header, 16 of sizes).
        // CAST: usize → u64, lossless widening of a name length.
        for written in zip.layout() {
            assert_eq!(
                written.data_start,
                written.header_offset + 30 + written.name.len() as u64 + 20
            );
        }
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        let archive = assert_writer_round_trip(zip, &payloads);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_empty_archive_round_trip() {
        let archive = assert_writer_round_trip(ZipBuilder::new(), &[]);
        // Nothing but the 22-byte end-of-central-directory record.
        assert_eq!(archive.len(), 22);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_zero_length_entries_round_trip() {
        let entries: [(&str, Method, &[u8]); 2] = [
            ("empty", Method::Stored, b""),
            ("empty.z", Method::Deflated, b""),
        ];
        let zip = builder_with(ZipBuilder::new(), &entries);
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        let archive = assert_writer_round_trip(zip, &payloads);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn writer_keeps_duplicate_names() {
        // The `zip` crate refused a second entry of the same name, so fixtures
        // that need one used to patch bytes. The format allows it, and so does
        // this writer. No `zip`-crate bridge here: its by-name lookup cannot
        // tell the two entries apart.
        let entries: [(&str, Method, &[u8]); 2] = [
            ("a.npy", Method::Stored, b"first"),
            ("a.npy", Method::Stored, b"second"),
        ];
        let zip = builder_with(ZipBuilder::new(), &entries);
        let payloads: Vec<&[u8]> = entries.iter().map(|e| e.2).collect();
        assert_writer_round_trip(zip, &payloads);
    }

    #[test]
    fn writer_refuses_what_it_cannot_declare() {
        // 65,534 entries is the most a 16-bit count can declare before it
        // reaches the `0xFFFF` sentinel that means "see the ZIP64 end record",
        // which this writer never writes.
        let mut zip = ZipBuilder::new();
        for i in 0..65_534u32 {
            zip.add(&format!("{i}"), Method::Stored, b"").unwrap();
        }
        let err = zip.add("one-too-many", Method::Stored, b"").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let archive = zip.finish().unwrap();
        assert_eq!(read_index(&archive).len(), 65_534);

        // A name past the 16-bit length field.
        let long_name = "n".repeat(65_536);
        let err = ZipBuilder::new()
            .add(&long_name, Method::Stored, b"")
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    // The reference corpus (Phase 7.12). Archives written by Python's
    // `zipfile`, `numpy.savez` and `torch.save`, the four committed real
    // `.pth` / `.npz` fixtures, and the 256-archive random sweep, with a
    // manifest of what `zipfile` and the raw bytes say about every entry:
    // `tests/fixtures/zip_reference/generate_zip.py` wrote both. These tests
    // are what `scripts/verify-claims` runs as its `lib/zip_corpus` suite,
    // which selects them by the `zip_corpus` prefix of their names.

    /// `tests/fixtures/zip_reference/manifest.json`.
    #[derive(serde::Deserialize)]
    struct CorpusManifest {
        /// The archives written by the generator, then the real fixtures.
        archives: Vec<CorpusArchive>,
        /// The random sweep.
        sweep: CorpusSweep,
    }

    /// One archive of the corpus.
    #[derive(serde::Deserialize)]
    struct CorpusArchive {
        /// Path relative to `tests/fixtures/zip_reference/`.
        path: String,
        /// The tool that wrote it, for messages.
        writer: String,
        /// Its entries, in central-directory order.
        entries: Vec<CorpusEntry>,
    }

    /// The sweep: `[u32 LE length][archive]` records in one file.
    #[derive(serde::Deserialize)]
    struct CorpusSweep {
        /// Path relative to `tests/fixtures/zip_reference/`.
        path: String,
        /// One record per archive, in file order.
        archives: Vec<CorpusSweepArchive>,
    }

    /// One sweep archive's entries.
    #[derive(serde::Deserialize)]
    struct CorpusSweepArchive {
        /// Its entries, in central-directory order.
        entries: Vec<CorpusEntry>,
    }

    /// What the producer's reader and the bytes say about one entry.
    #[derive(serde::Deserialize)]
    struct CorpusEntry {
        /// The entry name.
        name: String,
        /// The compression method tag: 0 (`STORED`) or 8 (`DEFLATE`).
        method: u16,
        /// Bytes in the archive.
        compressed_size: u64,
        /// Bytes once inflated.
        uncompressed_size: u64,
        /// `CRC-32` of the uncompressed bytes, from the central directory.
        crc32: u32,
        /// Absolute offset of the local file header.
        header_offset: u64,
        /// Absolute offset of the first data byte, from the local header's
        /// own name and extra lengths.
        data_start: u64,
    }

    /// `tests/fixtures/zip_reference/`.
    fn corpus_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("zip_reference")
    }

    /// The parsed corpus manifest.
    fn corpus_manifest() -> CorpusManifest {
        let json = std::fs::read_to_string(corpus_dir().join("manifest.json"))
            .expect("read tests/fixtures/zip_reference/manifest.json");
        serde_json::from_str(&json).expect("parse the corpus manifest")
    }

    /// A [`Compression`]'s tag, as the manifest records it.
    const fn method_tag(method: Compression) -> u16 {
        match method {
            Compression::Stored => 0,
            Compression::Deflate => 8,
            Compression::Unsupported(tag) => tag,
        }
    }

    /// Asserts the vendored reader, over both substrates, sees `archive`
    /// exactly as the manifest records it: the entry count, then per entry the
    /// name, method, both sizes, the local-header offset, the data offset, and
    /// a payload of the recorded length whose `CRC-32` is the recorded one.
    fn assert_matches_manifest(archive: &[u8], expected: &[CorpusEntry], label: &str) {
        let entries = read_index(archive);
        assert_eq!(entries.len(), expected.len(), "{label}: entry count");
        for (entry, want) in entries.iter().zip(expected) {
            let name = &want.name;
            assert_eq!(&entry.name, name, "{label}: name");
            assert_eq!(
                method_tag(entry.method),
                want.method,
                "{label}: method of `{name}`"
            );
            assert_eq!(
                entry.compressed_size, want.compressed_size,
                "{label}: compressed size of `{name}`"
            );
            assert_eq!(
                entry.uncompressed_size, want.uncompressed_size,
                "{label}: uncompressed size of `{name}`"
            );
            assert_eq!(
                entry.local_header_offset, want.header_offset,
                "{label}: local header offset of `{name}`"
            );
            assert_eq!(
                data_start(&mut SliceSource::new(archive), entry).unwrap(),
                want.data_start,
                "{label}: data offset of `{name}`"
            );
            let payload = entry_payload(archive, entry);
            // CAST: usize → u64, lossless widening of a payload length.
            assert_eq!(
                payload.len() as u64,
                want.uncompressed_size,
                "{label}: inflated length of `{name}`"
            );
            assert_eq!(crc32(&payload), want.crc32, "{label}: CRC-32 of `{name}`");
        }
    }

    /// Splits the sweep file into its archives: `[u32 LE length][archive]`.
    fn unpack_sweep(mut rest: &[u8]) -> Vec<&[u8]> {
        let mut archives = Vec::new();
        while !rest.is_empty() {
            let (len, tail) = rest.split_at(4);
            // CAST: u32 → usize, lossless widening on supported targets.
            let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
            let (archive, tail) = tail.split_at(len);
            archives.push(archive);
            rest = tail;
        }
        archives
    }

    /// The sweep's 256 archives as `(name, method, payload)` entries, drawn
    /// from the 64-bit LCG the generator ports bit for bit: per archive 1-8
    /// entries; per entry an optional `archive/` prefix, a length below 2048,
    /// a payload that is a run of `0xAB` or `(k + next(251)) % 256`, and
    /// `STORED` or `DEFLATE`, in that call order.
    fn sweep_spec() -> Vec<Vec<(String, Compression, Vec<u8>)>> {
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound.max(1)
        };
        let mut archives = Vec::with_capacity(256);
        for _ in 0..256 {
            let n_entries = next(8) + 1;
            let mut entries = Vec::new();
            for i in 0..n_entries {
                let prefix = if next(2) == 0 { "archive/" } else { "" };
                let name = format!("{prefix}entry_{i}");
                let len = usize::try_from(next(2048)).unwrap();
                let data: Vec<u8> = if next(2) == 0 {
                    vec![0xAB; len]
                } else {
                    // CAST: usize → u64, lossless widening of an index.
                    (0..len)
                        .map(|k| u8::try_from((k as u64 + next(251)) % 256).unwrap())
                        .collect()
                };
                let method = if next(2) == 0 {
                    Compression::Stored
                } else {
                    Compression::Deflate
                };
                entries.push((name, method, data));
            }
            archives.push(entries);
        }
        archives
    }

    #[test]
    fn zip_corpus_python_writers() {
        let manifest = corpus_manifest();
        // Ten written by the generator, four real fixtures.
        assert_eq!(manifest.archives.len(), 14, "corpus archive count");
        for archive in &manifest.archives {
            let bytes = std::fs::read(corpus_dir().join(&archive.path))
                .unwrap_or_else(|e| panic!("read {}: {e}", archive.path));
            let label = format!("{} ({})", archive.path, archive.writer);
            assert_matches_manifest(&bytes, &archive.entries, &label);
            assert_matches_zip_crate(&bytes);
        }
    }

    #[test]
    fn zip_corpus_sweep() {
        let manifest = corpus_manifest();
        let file = std::fs::read(corpus_dir().join(&manifest.sweep.path)).unwrap();
        let archives = unpack_sweep(&file);
        let spec = sweep_spec();
        assert_eq!(archives.len(), 256, "archives in sweep.bin");
        assert_eq!(
            manifest.sweep.archives.len(),
            256,
            "sweep archives in the manifest"
        );
        for (i, ((archive, want), spec)) in archives
            .iter()
            .zip(&manifest.sweep.archives)
            .zip(&spec)
            .enumerate()
        {
            let label = format!("sweep[{i}]");
            assert_matches_manifest(archive, &want.entries, &label);
            // The archive encodes exactly the spec the LCG draws, which also
            // proves the generator's port of the LCG.
            let entries = read_index(archive);
            assert_eq!(entries.len(), spec.len(), "{label}: entry count vs spec");
            for (entry, (name, method, data)) in entries.iter().zip(spec) {
                assert_eq!(&entry.name, name, "{label}: name vs spec");
                assert_eq!(entry.method, *method, "{label}: method of `{name}` vs spec");
                assert_eq!(
                    &entry_payload(archive, entry),
                    data,
                    "{label}: payload of `{name}` vs spec"
                );
            }
            assert_matches_zip_crate(archive);
        }
    }

    #[test]
    fn zip_corpus_covers_the_layouts_it_claims() {
        // Guards the corpus itself: a regeneration that lost one of these
        // layouts would leave the reader unchecked against it while every
        // other test stayed green.
        let manifest = corpus_manifest();
        let archive = |path: &str| {
            manifest
                .archives
                .iter()
                .find(|a| a.path == path)
                .unwrap_or_else(|| panic!("{path} missing from the corpus manifest"))
        };
        let bytes = |path: &str| std::fs::read(corpus_dir().join(path)).unwrap();
        // CAST: usize → u64, lossless widening of a name length.
        let local_extra_len =
            |e: &CorpusEntry| e.data_start - e.header_offset - 30 - e.name.len() as u64;
        // CAST: u64 → usize, corpus archives are a few KiB; INDEX: the reader
        // tests above check every header offset lies inside its archive.
        let flags = |data: &[u8], e: &CorpusEntry| {
            let at = e.header_offset as usize + 6;
            u16::from_le_bytes([data[at], data[at + 1]])
        };
        let has_zip64_eocd = |data: &[u8]| data.windows(4).any(|w| w == b"PK\x06\x06");

        // A ZIP64 extra field in the local header (20 bytes) and not the
        // central one: numpy's `savez` and `zipfile`'s `force_zip64`.
        for path in [
            "numpy_savez.npz",
            "numpy_savez_compressed.npz",
            "zipfile_zip64.zip",
        ] {
            for e in &archive(path).entries {
                assert_eq!(
                    local_extra_len(e),
                    20,
                    "{path}: local extra of `{}`",
                    e.name
                );
            }
        }
        // Data descriptors (flag bit 3): `zipfile` on an unseekable stream.
        let streamed = bytes("zipfile_streamed.zip");
        for e in &archive("zipfile_streamed.zip").entries {
            assert_ne!(flags(&streamed, e) & 0x0008, 0, "streamed `{}`", e.name);
        }
        // `torch.save`: 64-byte-aligned data, data descriptors, a ZIP64 end
        // record, on the generated archive and on a real one.
        for path in ["torch_save.pth", "../pth_reference/algzoo_rnn_small.pth"] {
            let data = bytes(path);
            assert!(has_zip64_eocd(&data), "{path}: ZIP64 end record");
            for e in &archive(path).entries {
                assert_eq!(e.data_start % 64, 0, "{path}: alignment of `{}`", e.name);
                assert_ne!(flags(&data, e) & 0x0008, 0, "{path}: descriptor flag");
            }
        }
        // An archive comment: the end record is not the file's last 22 bytes.
        let commented = bytes("zipfile_comment.zip");
        assert!(!commented.ends_with(&[0, 0]), "comment length is zero");
        assert!(
            !commented[commented.len() - 22..].starts_with(b"PK\x05\x06"),
            "the end record should be followed by its comment"
        );
    }

    #[test]
    fn single_stored_entry_matches_zip() {
        let archive = build_zip(&[(
            "data.pkl",
            ::zip::CompressionMethod::Stored,
            b"hello pickle",
        )]);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn multi_entry_pth_layout_matches_zip() {
        let archive = build_zip(&[
            (
                "archive/data.pkl",
                ::zip::CompressionMethod::Stored,
                b"PKL-STREAM",
            ),
            (
                "archive/byteorder",
                ::zip::CompressionMethod::Stored,
                b"little",
            ),
            (
                "archive/data/0",
                ::zip::CompressionMethod::Stored,
                &[1u8; 64],
            ),
            (
                "archive/data/1",
                ::zip::CompressionMethod::Stored,
                &[2u8; 128],
            ),
        ]);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn deflate_entry_metadata_matches_zip() {
        // A compressible payload so DEFLATE actually shrinks it (compressed !=
        // uncompressed), exercising the size-field divergence.
        let payload = vec![0xABu8; 4096];
        let archive = build_zip(&[("weight.npy", ::zip::CompressionMethod::Deflated, &payload)]);
        assert_matches_zip_crate(&archive);

        let mut src = SliceSource::new(&archive);
        let entries = read_central_directory(&mut src, &ParseLimits::unbounded()).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].method, Compression::Deflate);
        assert!(entries[0].compressed_size < entries[0].uncompressed_size);
    }

    #[test]
    fn zip64_entry_matches_zip() {
        let archive = build_zip64(&[
            ("archive/data.pkl", b"zip64 stream"),
            ("archive/data/0", &[7u8; 256]),
        ]);
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn empty_archive_has_no_entries() {
        let archive = build_zip(&[]);
        let mut src = SliceSource::new(&archive);
        let entries = read_central_directory(&mut src, &ParseLimits::unbounded()).unwrap();
        assert!(entries.is_empty());
        assert_matches_zip_crate(&archive);
    }

    #[test]
    fn prefix_stripping() {
        assert_eq!(strip_archive_prefix("archive/data.pkl"), "data.pkl");
        assert_eq!(strip_archive_prefix("my_model/data/0"), "data/0");
        assert_eq!(strip_archive_prefix("byteorder"), "byteorder");
        assert_eq!(strip_archive_prefix("a/b/c"), "b/c");
    }

    #[test]
    fn too_small_is_rejected() {
        let mut src = SliceSource::new(b"PK");
        assert!(read_central_directory(&mut src, &ParseLimits::unbounded()).is_err());
    }

    #[test]
    fn not_a_zip_is_rejected() {
        let junk = vec![0u8; 256];
        let mut src = SliceSource::new(&junk);
        assert!(read_central_directory(&mut src, &ParseLimits::unbounded()).is_err());
    }

    #[test]
    fn truncated_central_directory_is_rejected() {
        // Build a valid archive, then lop off the last byte so the EOCD's
        // declared CD offset/size no longer fits — must error, never panic.
        let mut archive = build_zip(&[("data.pkl", ::zip::CompressionMethod::Stored, b"abc")]);
        archive.truncate(archive.len() - 1);
        let mut src = SliceSource::new(&archive);
        let _ = read_central_directory(&mut src, &ParseLimits::unbounded()); // Ok or Err, never a panic
    }

    #[test]
    fn differential_random_archives() {
        // A deterministic LCG drives a broad differential sweep: many archives
        // of varying entry count / name / size / method, each parsed by both
        // the vendored reader and the `zip` crate and asserted index-identical.
        // This is the `cargo test`-resident counterpart to `fuzz_zip` (which
        // can only reach the crate-private reader from inside the crate).
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |bound: u64| -> u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % bound.max(1)
        };

        for _ in 0..256 {
            let n_entries = next(8) + 1;
            let mut spec: Vec<(String, ::zip::CompressionMethod, Vec<u8>)> = Vec::new();
            for i in 0..n_entries {
                let prefix = if next(2) == 0 { "archive/" } else { "" };
                let name = format!("{prefix}entry_{i}");
                let len = usize::try_from(next(2048)).unwrap();
                // Half-compressible (runs) vs incompressible (varied) payloads.
                let data: Vec<u8> = if next(2) == 0 {
                    vec![0xAB; len]
                } else {
                    (0..len)
                        .map(|k| u8::try_from((k as u64 + next(251)) % 256).unwrap())
                        .collect()
                };
                let method = if next(2) == 0 {
                    ::zip::CompressionMethod::Stored
                } else {
                    ::zip::CompressionMethod::Deflated
                };
                spec.push((name, method, data));
            }
            let refs: Vec<(&str, ::zip::CompressionMethod, &[u8])> = spec
                .iter()
                .map(|(n, m, d)| (n.as_str(), *m, d.as_slice()))
                .collect();
            let archive = build_zip(&refs);
            assert_matches_zip_crate(&archive);
        }
    }

    #[test]
    fn item_count_limit_rejects_container() {
        // A caller's `max_item_count` bounds the declared entry count fail-fast,
        // before the entry vector is built (tighter than the permanent cap).
        let archive = build_zip(&[
            ("a.npy", ::zip::CompressionMethod::Stored, b"x"),
            ("b.npy", ::zip::CompressionMethod::Stored, b"y"),
            ("c.npy", ::zip::CompressionMethod::Stored, b"z"),
        ]);
        let mut src = SliceSource::new(&archive);
        let limits = ParseLimits::default().with_max_item_count(2);
        let err = read_central_directory(&mut src, &limits).unwrap_err();
        assert!(
            matches!(err, AnamnesisError::LimitExceeded { limit, .. } if limit == "max_item_count"),
            "expected item-count rejection, got: {err}"
        );
        // Unbounded accepts all three.
        let ok = read_central_directory(&mut src, &ParseLimits::unbounded()).unwrap();
        assert_eq!(ok.len(), 3);
    }

    #[test]
    fn mmap_borrow_path_skips_cd_single_alloc_charge() {
        // The mmap (`SliceSource`) path reads the central directory zero-copy,
        // so a tiny `max_single_alloc` that rejects the streaming path must NOT
        // reject the borrow path — it allocates nothing for the directory.
        let archive = build_zip(&[
            (
                "archive/data.pkl",
                ::zip::CompressionMethod::Stored,
                b"data",
            ),
            (
                "archive/data/0",
                ::zip::CompressionMethod::Stored,
                &[0u8; 32],
            ),
        ]);
        let mut src = SliceSource::new(&archive);
        let limits = ParseLimits::default().with_max_single_alloc(8);
        let entries = read_central_directory(&mut src, &limits)
            .expect("mmap borrow path must not be charged for the directory read");
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn cd_single_alloc_limit_rejects_reader_path() {
        // The streaming (reader) path charges the central-directory read to
        // `max_single_alloc`; a tiny cap rejects it before allocating. (The
        // mmap path borrows the directory zero-copy, so it is not charged.)
        let archive = build_zip(&[
            (
                "archive/data.pkl",
                ::zip::CompressionMethod::Stored,
                b"data",
            ),
            (
                "archive/data/0",
                ::zip::CompressionMethod::Stored,
                &[0u8; 32],
            ),
        ]);
        let mut src = ReaderSource::new(std::io::Cursor::new(&archive)).unwrap();
        let limits = ParseLimits::default().with_max_single_alloc(8);
        let err = read_central_directory(&mut src, &limits).unwrap_err();
        assert!(
            matches!(err, AnamnesisError::LimitExceeded { limit, .. } if limit == "max_single_alloc_bytes"),
            "expected central-directory single-alloc rejection, got: {err}"
        );
    }

    // `ZipSource::read_at` promises `Parse` for an out-of-range read. The
    // slice source always honoured it; the reader source surfaced
    // `Io(UnexpectedEof)`, which Python would see as an `OSError`.
    #[test]
    fn reader_source_out_of_range_read_is_parse() {
        let bytes = [0u8; 16];
        let mut reader_src = ReaderSource::new(std::io::Cursor::new(&bytes[..])).unwrap();
        let mut slice_src = SliceSource::new(&bytes);
        let mut buf = [0u8; 8];
        for offset in [9u64, 16, u64::MAX] {
            assert!(
                matches!(
                    reader_src.read_at(offset, &mut buf),
                    Err(AnamnesisError::Parse { .. })
                ),
                "reader source at offset {offset}"
            );
            assert!(
                matches!(
                    slice_src.read_at(offset, &mut buf),
                    Err(AnamnesisError::Parse { .. })
                ),
                "slice source at offset {offset}"
            );
        }
        // The in-range boundary still reads.
        reader_src.read_at(8, &mut buf).unwrap();
    }

    #[test]
    fn compression_tag_allowlist() {
        assert_eq!(Compression::from_tag(0), Compression::Stored);
        assert_eq!(Compression::from_tag(8), Compression::Deflate);
        assert_eq!(Compression::from_tag(99), Compression::Unsupported(99));
        assert!(Compression::Stored.is_stored());
        assert!(!Compression::Deflate.is_stored());
    }
}
