#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate the ZIP container reference corpus (Phase 7.12).

Writes ZIP archives with the tools that write real model files, and a
``manifest.json`` recording, for every entry of every archive, what those
tools' own reader (Python's ``zipfile``) and the raw bytes say about it. The
in-crate tests ``zip_corpus_*`` in ``src/parse/zip.rs`` check anamnesis's
vendored ZIP reader against that manifest.

Reference discipline (the canonical-fixture rule of v0.6.4, one level down):
the reference answer comes from the library that produces the files, never
from a reimplementation. Until Phase 7.12 the vendored reader was checked
against the ``zip`` crate, on archives the ``zip`` crate had itself written,
which never exercised the layouts real producers emit. This corpus does:

  - ``numpy.savez`` (and ``zipfile`` with ``force_zip64``) put a 20-byte
    ZIP64 extra field in the local header only, not in the central
    directory: the local-versus-central divergence the reader's data offset
    must survive;
  - ``torch.save`` pads each entry's data to a 64-byte boundary through the
    local extra field, sets the data-descriptor flag (bit 3), and writes a
    ZIP64 end-of-central-directory record even for a tiny file;
  - ``zipfile`` writing to an unseekable stream emits data descriptors with
    zero sizes in the local header;
  - an archive comment puts trailing bytes after the end-of-central-directory
    record, which the backward EOCD scan must step over.

(A comment holding a fake ``PK\\x05\\x06`` signature was tried and left out:
``zipfile`` itself cannot read such an archive, because its EOCD search takes
the last occurrence of the signature. The vendored reader accepts only a
position whose comment length runs exactly to the end of the file, so it is
not fooled, but a corpus entry needs ``zipfile``'s answer.)

Archives written (all beside this script):

  zipfile_stored.zip       STORED entries, ``archive/`` prefixes, a directory
                           entry
  zipfile_deflated.zip     DEFLATE: compressible, incompressible, empty
  zipfile_mixed.zip        both methods interleaved
  zipfile_zip64.zip        ``force_zip64`` entries of both methods
  zipfile_comment.zip      an archive comment
  zipfile_empty.zip        no entries
  zipfile_streamed.zip     written to an unseekable stream: data descriptors
  numpy_savez.npz          ``numpy.savez``: 2-D, 0-d, empty, bool, Fortran
                           order, a positional ``arr_0``
  numpy_savez_compressed.npz  ``numpy.savez_compressed``
  torch_save.pth           ``torch.save`` of a small ``state_dict`` (float32,
                           bfloat16, int64 scalar, a view sharing a storage)
  sweep.bin                the 256-archive random sweep, see below

The manifest also lists four committed real fixtures in place (no copy):
the three AlgZoo ``.pth`` files and the Gemma Scope ``.npz``. The fuzz
regression ``.pth`` is left out on purpose: it is a libFuzzer mutation whose
``archive/data.pkl`` CRC no longer matches, not a producer's output.

The sweep is the former ``differential_random_archives`` test of
``src/parse/zip.rs``, ported exactly: the same 64-bit LCG (seed
``0x9E37_79B9_7F4A_7C15``, multiplier ``6_364_136_223_846_793_005``,
increment ``1_442_695_040_888_963_407``, output ``(state >> 33) % bound``)
draws, per archive, 1-8 entries; per entry an optional ``archive/`` prefix, a
length below 2048, a payload that is either a run of ``0xAB`` or
``(k + next(251)) % 256``, and STORED or DEFLATE, in that call order. Each
archive is written by ``zipfile`` and stored in ``sweep.bin`` as a
little-endian ``u32`` length followed by the archive bytes. The Rust test
regenerates the spec and checks each archive encodes it.

Per entry the manifest records ``name``, ``method`` (0 or 8),
``compressed_size``, ``uncompressed_size``, ``crc32``, ``header_offset`` and
``data_start``. The last is computed from the bytes, not trusted from any
reader: ``header_offset + 30`` plus the **local** header's own name and extra
lengths (offsets 26 and 28). Before writing it, the script reads every entry
back with ``zipfile`` (which checks the CRC) and checks that the bytes at
``data_start`` are the entry (verbatim for STORED, inflated for DEFLATE).

Byte-for-byte regeneration is not possible: ``numpy.savez`` stamps the
current time and ``torch.save`` writes a random serialization id. The
committed archives are the corpus, and ``--check`` re-derives the manifest
from them and fails if it differs from the committed one.

Usage (from the repository root; recorded run: Python 3.14.0, numpy 2.4.2,
torch 2.10.0, Windows):

  pip install numpy torch
  python tests/fixtures/zip_reference/generate_zip.py           # write all
  python tests/fixtures/zip_reference/generate_zip.py --check   # verify only

``--check`` needs nothing beyond the standard library: numpy and torch are
imported only when the archives are written.
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import struct
import sys
import zipfile
import zlib
from pathlib import Path


OUT_DIR = Path(__file__).parent
FIXTURES = OUT_DIR.parent
MANIFEST = OUT_DIR / "manifest.json"
SWEEP = OUT_DIR / "sweep.bin"
# A fixed timestamp for every archive this script writes through `zipfile`.
DATE_TIME = (1980, 1, 1, 0, 0, 0)

LOCAL_HEADER_SIG = 0x04034B50
MASK64 = (1 << 64) - 1

# The committed real fixtures the manifest lists in place, with their writer.
REAL_FIXTURES = [
    ("pth_reference/algzoo_rnn_small.pth", "torch.save (AlgZoo, committed)"),
    ("pth_reference/algzoo_transformer_small.pth", "torch.save (AlgZoo, committed)"),
    ("pth_reference/algzoo_rnn_blog.pth", "torch.save (AlgZoo, committed)"),
    ("npz_reference/gemma_scope_small.npz", "numpy.savez (Gemma Scope, committed)"),
]


# ---------------------------------------------------------------------------
# Manifest derivation: what the producer's own reader and the bytes say
# ---------------------------------------------------------------------------


def describe(data: bytes, label: str) -> list[dict]:
    """Return one manifest record per entry of the archive ``data``.

    Every entry is read back with ``zipfile`` (which verifies its CRC), and the
    bytes at the computed ``data_start`` must be the entry itself.
    """
    records = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            (sig,) = struct.unpack_from("<I", data, info.header_offset)
            if sig != LOCAL_HEADER_SIG:
                raise SystemExit(f"{label}: no local header at {info.header_offset}")
            name_len, extra_len = struct.unpack_from("<HH", data, info.header_offset + 26)
            data_start = info.header_offset + 30 + name_len + extra_len
            raw = data[data_start : data_start + info.compress_size]
            payload = archive.read(info)  # raises on a CRC mismatch
            if info.compress_type == zipfile.ZIP_STORED:
                at_offset = raw
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                at_offset = zlib.decompress(raw, -15)
            else:
                raise SystemExit(f"{label}: {info.filename}: method {info.compress_type}")
            if at_offset != payload or len(payload) != info.file_size:
                raise SystemExit(f"{label}: {info.filename}: bytes at data_start differ")
            if zlib.crc32(payload) != info.CRC:
                raise SystemExit(f"{label}: {info.filename}: CRC mismatch")
            records.append(
                {
                    "name": info.filename,
                    "method": info.compress_type,
                    "compressed_size": info.compress_size,
                    "uncompressed_size": info.file_size,
                    "crc32": info.CRC,
                    "header_offset": info.header_offset,
                    "data_start": data_start,
                }
            )
    return records


# ---------------------------------------------------------------------------
# Archives written by Python's `zipfile`
# ---------------------------------------------------------------------------


def entry_info(name: str, method: int) -> zipfile.ZipInfo:
    """A ``ZipInfo`` with the fixed timestamp and the given method."""
    info = zipfile.ZipInfo(name, DATE_TIME)
    info.compress_type = method
    return info


def write_zipfile(entries: list[tuple[str, int, bytes]], *, zip64: bool = False,
                  comment: bytes = b"") -> bytes:
    """Write ``(name, method, data)`` entries with ``zipfile`` to memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, method, data in entries:
            with archive.open(entry_info(name, method), "w", force_zip64=zip64) as f:
                f.write(data)
        archive.comment = comment
    return buf.getvalue()


class Unseekable(io.RawIOBase):
    """A write-only stream ``zipfile`` cannot seek, so it emits data
    descriptors instead of patching sizes into the local headers."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def writable(self) -> bool:
        return True

    def write(self, b) -> int:
        self.buf += b
        return len(b)


def incompressible(n: int) -> bytes:
    """``n`` bytes DEFLATE cannot shrink (a multiplicative hash of the index)."""
    return bytes(((k * 2654435761) >> 24) & 0xFF for k in range(n))


def build_zipfile_archives() -> dict[str, tuple[bytes, str]]:
    """The archives written by ``zipfile``: ``{file name: (bytes, writer)}``."""
    s, d = zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED
    out = {}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(entry_info("archive/", s), b"")  # a directory entry
        archive.writestr(entry_info("archive/data.pkl", s), b"\x80\x02}q\x00.")
        archive.writestr(entry_info("archive/byteorder", s), b"little")
        archive.writestr(entry_info("archive/data/0", s), bytes(range(256)) * 3)
    out["zipfile_stored.zip"] = (buf.getvalue(), "zipfile")

    out["zipfile_deflated.zip"] = (write_zipfile([
        ("runs.bin", d, b"\xab" * 8192),
        ("incompressible.bin", d, incompressible(3000)),
        ("empty.bin", d, b""),
    ]), "zipfile")

    out["zipfile_mixed.zip"] = (write_zipfile([
        ("a.npy", s, b"stored first"),
        ("b.npy", d, bytes(4096)),
        ("c.npy", s, incompressible(777)),
        ("d.npy", d, b"x" * 100),
    ]), "zipfile")

    out["zipfile_zip64.zip"] = (write_zipfile([
        ("archive/data.pkl", s, b"forced zip64, stored"),
        ("archive/data/0", d, bytes(5000)),
        ("archive/data/1", s, incompressible(1234)),
    ], zip64=True), "zipfile (force_zip64)")

    out["zipfile_comment.zip"] = (write_zipfile([
        ("model.bin", s, b"payload before a commented end record"),
    ], comment=b"an archive comment the end-of-central-directory scan steps over"),
        "zipfile (archive comment)")

    out["zipfile_empty.zip"] = (write_zipfile([]), "zipfile")

    stream = Unseekable()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr(entry_info("streamed/stored.bin", s), b"stored, streamed")
        archive.writestr(entry_info("streamed/deflated.bin", d), b"\x00" * 3000)
        archive.writestr(entry_info("streamed/varied.bin", d), incompressible(900))
    out["zipfile_streamed.zip"] = (bytes(stream.buf), "zipfile (unseekable stream)")
    return out


# ---------------------------------------------------------------------------
# Archives written by numpy and torch
# ---------------------------------------------------------------------------


def build_producer_archives() -> dict[str, tuple[bytes, str]]:
    """The archives written by ``numpy.savez`` / ``savez_compressed`` and
    ``torch.save``."""
    import numpy as np  # noqa: PLC0415, only the write path needs numpy
    import torch  # noqa: PLC0415, nor torch

    out = {}

    buf = io.BytesIO()
    np.savez(
        buf,
        np.arange(6, dtype=np.int16),  # positional: stored as `arr_0`
        weight=np.arange(12, dtype=np.float32).reshape(3, 4),
        scalar=np.array(3.5),
        empty=np.zeros((0, 4), dtype=np.int64),
        mask=np.array([True, False, True]),
        fortran=np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
    )
    out["numpy_savez.npz"] = (buf.getvalue(), "numpy.savez")

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        zeros=np.zeros(4096, dtype=np.float32),
        ramp=np.arange(1000, dtype=np.float64),
        bytes_=np.frombuffer(incompressible(2048), dtype=np.uint8),
    )
    out["numpy_savez_compressed.npz"] = (buf.getvalue(), "numpy.savez_compressed")

    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    state = {
        "weight": weight,
        "row": weight[1],  # a view sharing `weight`'s storage
        "bias": torch.ones(4, dtype=torch.bfloat16),
        "steps": torch.tensor(7, dtype=torch.int64),
    }
    buf = io.BytesIO()
    torch.save(state, buf)
    out["torch_save.pth"] = (buf.getvalue(), "torch.save")
    return out


# ---------------------------------------------------------------------------
# The random sweep (the former `differential_random_archives`, ported)
# ---------------------------------------------------------------------------


class Lcg:
    """The sweep's 64-bit LCG, bit for bit the Rust test's."""

    def __init__(self) -> None:
        self.state = 0x9E3779B97F4A7C15

    def next(self, bound: int) -> int:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & MASK64
        return (self.state >> 33) % max(bound, 1)


def sweep_spec() -> list[list[tuple[str, int, bytes]]]:
    """The 256 archives' ``(name, method, data)`` entries, in LCG call order."""
    rng = Lcg()
    archives = []
    for _ in range(256):
        entries = []
        for i in range(rng.next(8) + 1):
            prefix = "archive/" if rng.next(2) == 0 else ""
            length = rng.next(2048)
            if rng.next(2) == 0:
                data = b"\xab" * length
            else:
                data = bytes((k + rng.next(251)) % 256 for k in range(length))
            method = zipfile.ZIP_STORED if rng.next(2) == 0 else zipfile.ZIP_DEFLATED
            entries.append((f"{prefix}entry_{i}", method, data))
        archives.append(entries)
    return archives


def build_sweep() -> list[bytes]:
    """The 256 sweep archives, each written by ``zipfile``."""
    return [write_zipfile(entries) for entries in sweep_spec()]


def check_sweep(archives: list[bytes]) -> None:
    """Fail unless ``archives`` encode exactly the LCG spec, entry by entry."""
    spec = sweep_spec()
    if len(archives) != len(spec):
        raise SystemExit(f"sweep holds {len(archives)} archives, the spec {len(spec)}")
    for i, (data, entries) in enumerate(zip(archives, spec)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            got = [(n.filename, n.compress_type, archive.read(n)) for n in archive.infolist()]
        if got != entries:
            raise SystemExit(f"sweep[{i}] does not encode its spec")


def pack_sweep(archives: list[bytes]) -> bytes:
    """``[u32 LE length][archive]`` records, one per archive."""
    return b"".join(struct.pack("<I", len(a)) + a for a in archives)


def unpack_sweep(data: bytes) -> list[bytes]:
    """The inverse of :func:`pack_sweep`."""
    archives, pos = [], 0
    while pos < len(data):
        (length,) = struct.unpack_from("<I", data, pos)
        archives.append(data[pos + 4 : pos + 4 + length])
        pos += 4 + length
    return archives


# ---------------------------------------------------------------------------
# Manifest assembly
# ---------------------------------------------------------------------------


def build_manifest(files: dict[str, tuple[bytes, str]], sweep: list[bytes],
                   versions: dict[str, str]) -> dict:
    """The manifest for ``files`` (written here), the real fixtures, and the
    sweep."""
    archives = [
        {"path": name, "writer": writer, "entries": describe(data, name)}
        for name, (data, writer) in files.items()
    ]
    for rel, writer in REAL_FIXTURES:
        data = (FIXTURES / rel).read_bytes()
        archives.append(
            {"path": f"../{rel}", "writer": writer, "entries": describe(data, rel)}
        )
    return {
        "generator": "tests/fixtures/zip_reference/generate_zip.py",
        "versions": versions,
        "archives": archives,
        "sweep": {
            "path": SWEEP.name,
            "writer": "zipfile",
            "archives": [
                {"entries": describe(a, f"sweep[{i}]")} for i, a in enumerate(sweep)
            ],
        },
    }


def versions_now() -> dict[str, str]:
    """The versions of everything that wrote or read the corpus."""
    import numpy as np  # noqa: PLC0415, see build_producer_archives
    import torch  # noqa: PLC0415

    return {
        "python": sys.version.split()[0],
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "date": datetime.date.today().isoformat(),
    }


def dump(manifest: dict) -> str:
    """The manifest as committed: indented JSON, one trailing newline."""
    return json.dumps(manifest, indent=1) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="re-derive the manifest from the committed archives; exit 1 on a difference",
    )
    args = parser.parse_args()

    if args.check:
        committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
        files = {
            a["path"]: ((OUT_DIR / a["path"]).read_bytes(), a["writer"])
            for a in committed["archives"]
            if not a["path"].startswith("../")
        }
        sweep = unpack_sweep(SWEEP.read_bytes())
        check_sweep(sweep)
        derived = build_manifest(files, sweep, committed["versions"])
        if dump(derived) != MANIFEST.read_text(encoding="utf-8"):
            raise SystemExit("manifest.json differs from what the committed archives say")
        print(f"manifest.json matches the {len(files)} archives, "
              f"{len(REAL_FIXTURES)} real fixtures and {len(sweep)} sweep archives")
        return

    files = build_zipfile_archives() | build_producer_archives()
    sweep = build_sweep()
    check_sweep(sweep)
    manifest = build_manifest(files, sweep, versions_now())
    for name, (data, _) in files.items():
        (OUT_DIR / name).write_bytes(data)
    SWEEP.write_bytes(pack_sweep(sweep))
    MANIFEST.write_text(dump(manifest), encoding="utf-8", newline="\n")
    entries = sum(len(a["entries"]) for a in manifest["archives"])
    sweep_entries = sum(len(a["entries"]) for a in manifest["sweep"]["archives"])
    print(f"wrote {len(files)} archives, sweep.bin ({SWEEP.stat().st_size} B, "
          f"{len(sweep)} archives, {sweep_entries} entries) and manifest.json "
          f"({entries} entries over {len(manifest['archives'])} archives)")


if __name__ == "__main__":
    main()
