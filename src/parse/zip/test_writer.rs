// SPDX-License-Identifier: MIT OR Apache-2.0

//! A test-only `ZIP` writer, the fixture builder that replaced the `zip`
//! crate's `ZipWriter` in Phase 7.12.
//!
//! It writes exactly what the fixtures need and nothing more: `STORED` and
//! `DEFLATE` entries (through `flate2`, at its default level), an optional
//! `ZIP64` extended-information extra field on every entry, no data
//! descriptors, a fixed `DOS` timestamp (1980-01-01 00:00), and no archive
//! comment. It is deliberately **not** an oracle: what is correct for the
//! vendored reader is decided by the corpus under
//! `tests/fixtures/zip_reference/`, written by Python's `zipfile`,
//! `numpy.savez` and `torch.save`. This writer only produces inputs.
//!
//! One source file, three crates. The library declares it as
//! `parse::zip::test_writer` under `#[cfg(test)]`, for the tests of
//! `zip.rs`, `npz.rs`, `pth.rs` and `convert.rs`; `tests/common/mod.rs` and
//! `benches/common/mod.rs` include it with `#[path]`. It lives under `src/`,
//! not `tests/common/`, because the published crate excludes `tests/` but
//! ships `src/` and `benches/`: from the crate, an include reaching into
//! `tests/` would leave the benches and the lib tests uncompilable. Being
//! `cfg(test)` in the library, it costs a consumer's build nothing. It is
//! written to the library's lint floor (no `unwrap`, no indexing, no `as`), so
//! it builds clean under all three.
//!
//! Layout written per entry, all integers little-endian:
//!
//! ```text
//! local header   PK\x03\x04 | version 20 (45 for ZIP64) | flags 0 | method
//!                | time 0 | date 0x0021 | CRC-32 | compressed | uncompressed
//!                | name length | extra length (0, or 20 for ZIP64) | name
//!                | [ZIP64 extra: 0x0001, 16, uncompressed u64, compressed u64]
//! data           the STORED bytes, or the raw DEFLATE stream
//! ```
//!
//! then one central-directory header per entry (`PK\x01\x02`; for `ZIP64` its
//! two sizes and the local-header offset are `0xFFFF_FFFF`, carried by a
//! 28-byte extra field) and the 22-byte end-of-central-directory record
//! (`PK\x05\x06`).

use std::io::{self, Write};

/// Local file header signature, `PK\x03\x04`.
const LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
/// Central-directory file header signature, `PK\x01\x02`.
const CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
/// End-of-central-directory signature, `PK\x05\x06`.
const EOCD_SIG: u32 = 0x0605_4b50;
/// The `ZIP64` extended-information extra field's header ID.
const ZIP64_EXTRA_ID: u16 = 0x0001;
/// The value a 32-bit field holds when its real value is in the `ZIP64` extra.
const U32_SENTINEL: u32 = 0xFFFF_FFFF;
/// The value the 16-bit entry count holds when the real one is in a `ZIP64`
/// end-of-central-directory record, which this writer never writes.
const U16_SENTINEL: u16 = 0xFFFF;
/// "Version needed to extract": 2.0 for `STORED` / `DEFLATE`.
const VERSION_DEFAULT: u16 = 20;
/// "Version needed to extract": 4.5 once a `ZIP64` extra field is present.
const VERSION_ZIP64: u16 = 45;
/// `DOS` date for 1980-01-01: `(year - 1980) << 9 | month << 5 | day`.
const DOS_DATE_1980_01_01: u16 = 0x0021;
/// Compression method tag for `STORED`.
const METHOD_STORED: u16 = 0;
/// Compression method tag for `DEFLATE`.
const METHOD_DEFLATED: u16 = 8;

/// How an entry's bytes are stored in the archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Stored verbatim (method 0).
    Stored,
    /// A raw `DEFLATE` stream (method 8), written by `flate2` at its default
    /// level.
    Deflated,
}

impl Method {
    /// The method's tag in the local and central headers.
    const fn tag(self) -> u16 {
        match self {
            Self::Stored => METHOD_STORED,
            Self::Deflated => METHOD_DEFLATED,
        }
    }
}

/// Where and how one entry was written, for tests that check a reader's view
/// of the archive against the writer's intent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryLayout {
    /// The entry name, as written in both headers.
    pub name: String,
    /// The entry's compression method.
    pub method: Method,
    /// Absolute offset of the entry's local file header.
    pub header_offset: u64,
    /// Absolute offset of the entry's first data byte: `header_offset + 30` +
    /// the local name and extra lengths.
    pub data_start: u64,
    /// Bytes the entry occupies in the archive.
    pub compressed_size: u64,
    /// Bytes the entry holds once inflated.
    pub uncompressed_size: u64,
    /// `CRC-32` of the uncompressed bytes.
    pub crc32: u32,
}

/// An in-memory `ZIP` archive under construction.
///
/// ```ignore
/// let mut zip = ZipBuilder::new();
/// zip.add("archive/data.pkl", Method::Stored, b"...")?;
/// let bytes: Vec<u8> = zip.finish()?;
/// ```
#[derive(Debug, Default)]
pub struct ZipBuilder {
    /// Local headers and data written so far.
    out: Vec<u8>,
    /// Central-directory headers, appended to `out` by [`ZipBuilder::finish`].
    central: Vec<u8>,
    /// One record per entry added, in order.
    layout: Vec<EntryLayout>,
    /// Whether every entry carries a `ZIP64` extra field.
    zip64: bool,
}

impl ZipBuilder {
    /// An empty archive whose entries carry no extra field.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            out: Vec::new(),
            central: Vec::new(),
            layout: Vec::new(),
            zip64: false,
        }
    }

    /// An empty archive whose every entry carries a `ZIP64` extended-information
    /// extra field: 16 bytes in the local header (both sizes), 24 in the
    /// central directory (both sizes and the local-header offset), with the
    /// matching 32-bit fields set to `0xFFFF_FFFF`. This is not quite the `zip`
    /// crate's `large_file(true)`, which the fixtures used before Phase 7.12:
    /// `zip` 2.4 kept the real values in the central header's 32-bit fields
    /// and copied the local 20-byte sizes-only extra there, so it never
    /// exercised a reader's three-field `ZIP64` path the way this layout does.
    #[must_use]
    pub const fn zip64() -> Self {
        Self {
            out: Vec::new(),
            central: Vec::new(),
            layout: Vec::new(),
            zip64: true,
        }
    }

    /// Appends one entry. Duplicate names are written as given: the format
    /// allows them, and a reader's handling of them is something tests check.
    ///
    /// # Errors
    ///
    /// Returns an [`io::ErrorKind::InvalidInput`] error if the name is longer
    /// than 65,535 bytes, if the archive already holds 65,534 entries (the
    /// 16-bit count would reach its `ZIP64` sentinel), or, without `ZIP64`, if
    /// a size or the header offset does not fit below `0xFFFF_FFFF`.
    /// Returns any error `flate2` reports while compressing.
    pub fn add(&mut self, name: &str, method: Method, data: &[u8]) -> io::Result<()> {
        if self.layout.len() >= usize::from(U16_SENTINEL - 1) {
            return Err(invalid(format!(
                "archive already holds {} entries, the most a ZIP without a ZIP64 \
                 end record can declare",
                self.layout.len()
            )));
        }
        let name_len = u16::try_from(name.len()).map_err(|_| {
            invalid(format!(
                "entry name length {} exceeds the 65535-byte field",
                name.len()
            ))
        })?;

        let mut crc = flate2::Crc::new();
        crc.update(data);
        let crc32 = crc.sum();
        let payload = match method {
            Method::Stored => data.to_vec(),
            Method::Deflated => {
                let mut encoder =
                    flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
                encoder.write_all(data)?;
                encoder.finish()?
            }
        };

        let header_offset = len_u64(self.out.len())?;
        let compressed_size = len_u64(payload.len())?;
        let uncompressed_size = len_u64(data.len())?;
        let (version, local_extra_len, comp32, uncomp32, offset32) = if self.zip64 {
            (
                VERSION_ZIP64,
                20u16,
                U32_SENTINEL,
                U32_SENTINEL,
                U32_SENTINEL,
            )
        } else {
            (
                VERSION_DEFAULT,
                0u16,
                field_u32(compressed_size, || {
                    format!("compressed size of entry `{name}` {NEEDS_ZIP64}")
                })?,
                field_u32(uncompressed_size, || {
                    format!("uncompressed size of entry `{name}` {NEEDS_ZIP64}")
                })?,
                field_u32(header_offset, || {
                    format!("local header offset of entry `{name}` {NEEDS_ZIP64}")
                })?,
            )
        };

        // Local file header, then its ZIP64 extra (sizes only), then the data.
        put_u32(&mut self.out, LOCAL_HEADER_SIG);
        put_u16(&mut self.out, version);
        put_u16(&mut self.out, 0); // general-purpose flags: no data descriptor
        put_u16(&mut self.out, method.tag());
        put_u16(&mut self.out, 0); // modification time 00:00:00
        put_u16(&mut self.out, DOS_DATE_1980_01_01);
        put_u32(&mut self.out, crc32);
        put_u32(&mut self.out, comp32);
        put_u32(&mut self.out, uncomp32);
        put_u16(&mut self.out, name_len);
        put_u16(&mut self.out, local_extra_len);
        // BORROW: explicit .as_bytes(), the name's UTF-8 bytes as written.
        self.out.extend_from_slice(name.as_bytes());
        if self.zip64 {
            put_u16(&mut self.out, ZIP64_EXTRA_ID);
            put_u16(&mut self.out, 16);
            put_u64(&mut self.out, uncompressed_size);
            put_u64(&mut self.out, compressed_size);
        }
        let data_start = len_u64(self.out.len())?;
        self.out.extend_from_slice(&payload);

        // Central-directory header; its ZIP64 extra also carries the offset.
        let central_extra_len: u16 = if self.zip64 { 28 } else { 0 };
        put_u32(&mut self.central, CENTRAL_HEADER_SIG);
        put_u16(&mut self.central, version); // version made by
        put_u16(&mut self.central, version); // version needed to extract
        put_u16(&mut self.central, 0); // general-purpose flags
        put_u16(&mut self.central, method.tag());
        put_u16(&mut self.central, 0); // modification time
        put_u16(&mut self.central, DOS_DATE_1980_01_01);
        put_u32(&mut self.central, crc32);
        put_u32(&mut self.central, comp32);
        put_u32(&mut self.central, uncomp32);
        put_u16(&mut self.central, name_len);
        put_u16(&mut self.central, central_extra_len);
        put_u16(&mut self.central, 0); // file comment length
        put_u16(&mut self.central, 0); // disk number start
        put_u16(&mut self.central, 0); // internal attributes
        put_u32(&mut self.central, 0); // external attributes
        put_u32(&mut self.central, offset32);
        // BORROW: explicit .as_bytes(), the name's UTF-8 bytes as written.
        self.central.extend_from_slice(name.as_bytes());
        if self.zip64 {
            put_u16(&mut self.central, ZIP64_EXTRA_ID);
            put_u16(&mut self.central, 24);
            put_u64(&mut self.central, uncompressed_size);
            put_u64(&mut self.central, compressed_size);
            put_u64(&mut self.central, header_offset);
        }

        self.layout.push(EntryLayout {
            // BORROW: explicit .to_owned(), the layout record owns its name.
            name: name.to_owned(),
            method,
            header_offset,
            data_start,
            compressed_size,
            uncompressed_size,
            crc32,
        });
        Ok(())
    }

    /// One record per entry added so far, in order.
    #[must_use]
    pub fn layout(&self) -> &[EntryLayout] {
        &self.layout
    }

    /// Appends the central directory and the end-of-central-directory record,
    /// and returns the archive's bytes.
    ///
    /// # Errors
    ///
    /// Returns an [`io::ErrorKind::InvalidInput`] error if the central
    /// directory's size or offset does not fit below `0xFFFF_FFFF`: this
    /// writer never emits a `ZIP64` end-of-central-directory record.
    pub fn finish(self) -> io::Result<Vec<u8>> {
        let Self {
            mut out,
            central,
            layout,
            ..
        } = self;
        let entries = u16::try_from(layout.len())
            .map_err(|_| invalid(format!("{} entries exceed the 16-bit count", layout.len())))?;
        let cd_offset = field_u32(len_u64(out.len())?, || {
            format!("central directory offset {NO_ZIP64_EOCD}")
        })?;
        let cd_size = field_u32(len_u64(central.len())?, || {
            format!("central directory size {NO_ZIP64_EOCD}")
        })?;
        out.extend_from_slice(&central);
        put_u32(&mut out, EOCD_SIG);
        put_u16(&mut out, 0); // number of this disk
        put_u16(&mut out, 0); // disk where the central directory starts
        put_u16(&mut out, entries); // entries on this disk
        put_u16(&mut out, entries); // entries in total
        put_u32(&mut out, cd_size);
        put_u32(&mut out, cd_offset);
        put_u16(&mut out, 0); // archive comment length
        Ok(out)
    }
}

/// An archive holding `entries` in order, each `(name, method, data)`, with no
/// extra field: the one-call form of [`ZipBuilder`] most fixtures need.
///
/// # Errors
///
/// Returns any error [`ZipBuilder::add`] or [`ZipBuilder::finish`] returns.
pub fn archive(entries: &[(&str, Method, &[u8])]) -> io::Result<Vec<u8>> {
    let mut zip = ZipBuilder::new();
    for &(name, method, data) in entries {
        zip.add(name, method, data)?;
    }
    zip.finish()
}

/// Appends `value` little-endian.
fn put_u16(buf: &mut Vec<u8>, value: u16) {
    buf.extend_from_slice(&value.to_le_bytes());
}

/// Appends `value` little-endian.
fn put_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

/// Appends `value` little-endian.
fn put_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

/// A buffer length as `u64`.
fn len_u64(len: usize) -> io::Result<u64> {
    u64::try_from(len).map_err(|_| invalid(format!("length {len} does not fit in u64")))
}

/// The remedy an entry field too large for 32 bits points at.
const NEEDS_ZIP64: &str = "needs ZIP64 (use ZipBuilder::zip64)";
/// Why a central directory too large for 32 bits has no remedy here.
const NO_ZIP64_EOCD: &str = "needs a ZIP64 end record, which this writer never writes";

/// `value` as a 32-bit header field, refusing `0xFFFF_FFFF` and above: the
/// sentinel would tell a reader to look for a `ZIP64` field that is not there.
/// `what` names the field and the remedy for the error, and is only called on
/// failure.
fn field_u32(value: u64, what: impl FnOnce() -> String) -> io::Result<u32> {
    match u32::try_from(value) {
        Ok(v) if v != U32_SENTINEL => Ok(v),
        _ => Err(invalid(format!("{} (value {value})", what()))),
    }
}

/// An [`io::ErrorKind::InvalidInput`] error carrying `message`.
fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
