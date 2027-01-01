"""Deterministic engine v1 package archives and their data-only verification.

Verification reads the compressed bytes into memory and never extracts or
executes a member. Every header must equal the one this module writes.
"""

import gzip
import hashlib
import io
import json
import re
import tarfile
import zlib
from dataclasses import dataclass

from .engine_descriptor import (
    MAX_DESCRIPTOR_BYTES, SHA256, EngineDataError, engine_id, parse_descriptor, require_object,
    require_text, strict_json,
)
from .release_version import parse_tag

MAX_PROVENANCE_BYTES = 64 * 1024
MAX_EXECUTABLE_BYTES = 512 * 1024 * 1024
MAX_LICENSE_BYTES = 1024 * 1024
MAX_ARCHIVE_BYTES = 520 * 1024 * 1024
# The four member limits plus headers, padding and trailer fit within this bound.
MAX_TAR_BYTES = MAX_ARCHIVE_BYTES
ENTRIES = (
    ("engine.json", 0o644, MAX_DESCRIPTOR_BYTES),
    ("provenance.json", 0o644, MAX_PROVENANCE_BYTES),
    ("engine", 0o755, MAX_EXECUTABLE_BYTES),
    ("LICENSE", 0o644, MAX_LICENSE_BYTES),
)
PROVENANCE_KEYS = (
    "schema_version", "id", "release_version", "source_kind", "source", "os", "arch",
    "executable_sha256", "descriptor_sha256", "license_sha256", "recipe_sha256", "image_sha256",
)
SOURCE_KINDS = ("commit", "tree")
# Supported package targets: name -> (Rust os, Rust arch).
TARGETS = {
    "linux-x86_64": ("linux", "x86_64"),
    "linux-aarch64": ("linux", "aarch64"),
    "macos-aarch64": ("macos", "aarch64"),
}
GIT_OBJECT = re.compile(r"[0-9a-f]{40}")
ELF_MACHINE = {"x86_64": 62, "aarch64": 183}
MACHO_CPU = {"x86_64": 0x01000007, "aarch64": 0x0100000C}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def archive_name(engine, operating_system, arch):
    return f"skippy-engine-{engine}-{operating_system}-{arch}.tar.gz"


def executable_matches(data, operating_system, arch):
    """True for a 64-bit little-endian executable of exactly this os and arch.

    Linux: ELF64 LSB (EI_CLASS 2, EI_DATA 1, EI_VERSION 1), e_type EXEC or DYN,
    e_machine EM_X86_64 (62) or EM_AARCH64 (183). macOS: thin Mach-O 64
    (MH_MAGIC_64 little-endian), cputype x86_64 or arm64, filetype MH_EXECUTE.
    """
    if (operating_system, arch) not in TARGETS.values():
        return False
    if operating_system == "linux":
        if len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01":
            return False
        kind, machine = int.from_bytes(data[16:18], "little"), int.from_bytes(data[18:20], "little")
        return kind in (2, 3) and machine == ELF_MACHINE[arch]
    if len(data) < 32 or data[:4] != b"\xcf\xfa\xed\xfe":
        return False
    cpu, filetype = int.from_bytes(data[4:8], "little"), int.from_bytes(data[12:16], "little")
    return cpu == MACHO_CPU[arch] and filetype == 2


def provenance_bytes(value):
    """Canonical provenance encoding: fixed key order, two-space indent, LF."""
    ordered = {key: value[key] for key in PROVENANCE_KEYS}
    return (json.dumps(ordered, indent=2) + "\n").encode("ascii")


def validate_provenance(value):
    require_object(value, PROVENANCE_KEYS, "provenance")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise EngineDataError("provenance schema_version must be 1")
    engine_id(value["id"])
    if type(value["release_version"]) is not str:
        raise EngineDataError("release_version must be a string")
    try:
        parse_tag("v" + value["release_version"])
    except ValueError:
        raise EngineDataError("release_version is not canonical SemVer") from None
    if type(value["source_kind"]) is not str or value["source_kind"] not in SOURCE_KINDS:
        raise EngineDataError("source_kind must be commit or tree")
    require_text(value["source"], GIT_OBJECT, "source")
    if (type(value["os"]) is not str or type(value["arch"]) is not str
            or (value["os"], value["arch"]) not in TARGETS.values()):
        raise EngineDataError("unsupported os and arch combination")
    for key in ("executable_sha256", "descriptor_sha256", "license_sha256", "recipe_sha256"):
        require_text(value[key], SHA256, key)
    if value["image_sha256"] is not None:
        require_text(value["image_sha256"], SHA256, "image_sha256")
    return value


def parse_provenance(data):
    return validate_provenance(strict_json(data, MAX_PROVENANCE_BYTES))


def _header(name, mode, size):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = size, mode, 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.type = tarfile.REGTYPE
    return info


def tar_bytes(members):
    """USTAR bytes for the four members, as written by Python tarfile."""
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, mode, _ in ENTRIES:
            data = members[name]
            archive.addfile(_header(name, mode, len(data)), io.BytesIO(data))
    return output.getvalue()


def archive_bytes(members):
    """Gzip-compressed USTAR with gzip mtime zero and no stored filename."""
    output = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0, compresslevel=9) as stream:
        stream.write(tar_bytes(members))
    return output.getvalue()


def _gunzip(data):
    if len(data) > MAX_ARCHIVE_BYTES:
        raise EngineDataError("archive exceeds the compressed size limit")
    # Fixed header: magic, deflate, no flags (no name, comment or extra), mtime zero.
    if len(data) < 18 or data[:4] != b"\x1f\x8b\x08\x00" or data[4:8] != b"\0\0\0\0":
        raise EngineDataError("archive is not a plain gzip stream with mtime zero")
    inflater = zlib.decompressobj(wbits=31)
    try:
        output = inflater.decompress(data, MAX_TAR_BYTES + 1)
    except zlib.error:
        raise EngineDataError("archive gzip data or checksum is corrupt") from None
    if len(output) > MAX_TAR_BYTES or inflater.unconsumed_tail:
        raise EngineDataError("archive exceeds the decompressed size limit")
    if not inflater.eof or inflater.unused_data:
        raise EngineDataError("archive is truncated or has trailing data")
    return output


def _members(tar):
    members, offset = {}, 0
    for name, mode, limit in ENTRIES:
        block = tar[offset:offset + tarfile.BLOCKSIZE]
        if len(block) != tarfile.BLOCKSIZE:
            raise EngineDataError("archive ends before all entries")
        try:
            info = tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
        except tarfile.TarError:
            raise EngineDataError(f"invalid tar header where {name} was expected") from None
        if info.name != name:
            raise EngineDataError(f"unexpected archive entry where {name} was expected")
        if not 0 <= info.size <= limit:
            raise EngineDataError(f"archive entry {name} exceeds its size limit")
        if block != _header(name, mode, info.size).tobuf(tarfile.USTAR_FORMAT, "utf-8",
                                                          "surrogateescape"):
            raise EngineDataError(f"archive entry {name} has non-canonical metadata")
        offset += tarfile.BLOCKSIZE
        data = tar[offset:offset + info.size]
        if len(data) != info.size:
            raise EngineDataError(f"archive entry {name} is truncated")
        members[name] = data
        offset += -(-info.size // tarfile.BLOCKSIZE) * tarfile.BLOCKSIZE
    if tar != tar_bytes(members):
        raise EngineDataError("archive padding, trailer or record layout is not canonical")
    return members


@dataclass(frozen=True)
class Package:
    archive_sha256: str
    descriptor: dict
    provenance: dict
    members: dict


def read_package(data, archive_sha256=None):
    """Verify archive bytes and return their parsed, cross-checked contents."""
    digest = sha256(data)
    if archive_sha256 is not None and digest != archive_sha256:
        raise EngineDataError("archive SHA-256 does not match its trusted digest")
    members = _members(_gunzip(data))
    descriptor = parse_descriptor(members["engine.json"])
    provenance = parse_provenance(members["provenance.json"])
    if provenance["id"] != descriptor["id"]:
        raise EngineDataError("provenance id does not match engine.json")
    for key, name in (("descriptor_sha256", "engine.json"), ("executable_sha256", "engine"),
                      ("license_sha256", "LICENSE")):
        if provenance[key] != sha256(members[name]):
            raise EngineDataError(f"provenance {key} does not match {name}")
    if not members["LICENSE"].strip():
        raise EngineDataError("LICENSE is empty")
    if not executable_matches(members["engine"], provenance["os"], provenance["arch"]):
        raise EngineDataError("engine is not an executable for the declared os and arch")
    # An accelerator engine may JIT without an embedded image; CPU never embeds one.
    if descriptor["hardware"]["backend"] == "cpu" and provenance["image_sha256"] is not None:
        raise EngineDataError("a CPU engine cannot declare image_sha256")
    return Package(digest, descriptor, provenance, members)


def require_identity(package, expected):
    """Compare provenance fields with trusted expectations (absent keys are unchecked)."""
    unknown = set(expected) - set(PROVENANCE_KEYS)
    if unknown:
        raise ValueError(f"unknown provenance expectations: {sorted(unknown)}")
    for key, value in expected.items():
        if package.provenance[key] != value:
            raise EngineDataError(f"provenance {key} does not match the expected value")
