"""Offline checks for the engine registry, descriptors, archives and source trees."""

import copy
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_archive as archive  # noqa: E402
from lib import engine_registry as registry  # noqa: E402
from lib.engine_descriptor import EngineDataError, parse_descriptor  # noqa: E402
from lib.engine_paths import RUSTFLAGS_ENV  # noqa: E402
from lib import engine_build  # noqa: E402
from lib import engine_recipes as recipes  # noqa: E402
from lib.engine_source import commit_source, tree_id, tree_source  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NINFER = "ninfer-qwen38-27b-nvfp4-rtx5090"
TABLE = "table-example-cpu"
NINFER_DESCRIPTOR = (
    b'{"schema_version":1,"protocol_version":1,"id":"ninfer-qwen38-27b-nvfp4-rtx5090",'
    b'"format":{"id":"ninfer-v3","magic_hex":"4e494e4645520003"},"models":[{"model_id":'
    b'"qwen3.8-27b:text:ninfer-v3-control-v1","weights_id":"sha256:74d2c57145e6ff11d1d2faa'
    b'79594477f9bc903a611af1fb20218189fbbb77d82","source":{"repo":'
    b'"neroued/Qwen3.8-27B-nvfp4-NInfer","revision":"2d8d5ac9d0ef7bb94905f6dd5b2a7827be1e64de",'
    b'"file":"qwen3_8_27b_nvfp4.ninfer","size_bytes":23719715844}}],'
    b'"hardware":{"backend":"cuda","device_name":'
    b'"NVIDIA GeForce RTX 5090","architecture":"sm_120","min_driver_api":13050,'
    b'"min_memory_bytes":27013878752},"profiles":["mtp4","ordinary","mtp4-early",'
    b'"mtp4-early-graph"],"default_profile":"mtp4","max_context":40960,"max_output_tokens":513,'
    b'"capabilities":["chat","completion","count","stream","raw_tokens","greedy","stop"],'
    b'"priority":100}\n'
)
TABLE_DESCRIPTOR = (ROOT / "crates/skippy-engine-table/fixtures/descriptor.json").read_bytes()
LICENSE = b"Synthetic licence text\n"


def elf(machine=62, kind=3):
    """Minimal ELF64 LSB header bytes (class 2, data 1, version 1) and a body."""
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    return ident + kind.to_bytes(2, "little") + machine.to_bytes(2, "little") + bytes(44) + b"body"


def macho(cpu=0x0100000C, filetype=2):
    """Minimal thin little-endian Mach-O 64 header bytes and a body."""
    return (b"\xcf\xfa\xed\xfe" + cpu.to_bytes(4, "little") + bytes(4)
            + filetype.to_bytes(4, "little") + bytes(16) + b"body")


EXECUTABLE = elf()
IMAGE_ENV, IMAGE_SHA_ENV = "FIXTURE_IMAGE", "FIXTURE_IMAGE_SHA256"
IMAGE_RECIPE = recipes.DeviceImage(
    producer=("fixture-producer",), output="target/fixture/device.image", inputs=(),
    path_env=IMAGE_ENV, sha_env=IMAGE_SHA_ENV, toolchain=mock.Mock(spec=recipes.RustToolchain))


def members(descriptor=TABLE_DESCRIPTOR, executable=EXECUTABLE, raw_provenance=None, **changes):
    value = parse_descriptor(descriptor)
    provenance = {
        "schema_version": 1, "id": value["id"], "release_version": "0.80.0",
        "source_kind": "commit", "source": "a" * 40, "os": "linux", "arch": "x86_64",
        "executable_sha256": archive.sha256(executable),
        "descriptor_sha256": archive.sha256(descriptor),
        "license_sha256": archive.sha256(LICENSE), "recipe_sha256": "b" * 64,
        "image_sha256": None if value["hardware"]["backend"] == "cpu" else "c" * 64,
    }
    provenance.update(changes)
    encoded = raw_provenance(provenance) if raw_provenance else archive.provenance_bytes(provenance)
    return {"engine.json": descriptor, "provenance.json": encoded, "engine": executable,
            "LICENSE": LICENSE}


def gz(raw):
    output = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as stream:
        stream.write(raw)
    return output.getvalue()


class DescriptorTests(unittest.TestCase):
    def test_fixtures_are_valid_and_ninfer_bytes_are_exact(self):
        fixture = (ROOT / "crates/skippy-engine-ninfer/fixtures/descriptor.json").read_bytes()
        self.assertEqual(fixture, NINFER_DESCRIPTOR)
        self.assertEqual(parse_descriptor(fixture)["capabilities"][-1], "stop")
        self.assertNotIn("stop", parse_descriptor(TABLE_DESCRIPTOR)["capabilities"])

    def test_rejects_invalid_descriptors(self):
        base = json.loads(TABLE_DESCRIPTOR)
        cases = {
            "unknown key": lambda d: d.update(extra=1),
            "missing key": lambda d: d.pop("priority"),
            "reserved id": lambda d: d.update(id="auto"),
            "double hyphen": lambda d: d.update(id="a--b"),
            "cpu detail": lambda d: d["hardware"].update(device_name="x"),
            "default profile": lambda d: d.update(default_profile="other"),
            "output over context": lambda d: d.update(max_output_tokens=5000),
            "missing capability": lambda d: d["capabilities"].remove("count"),
            "unknown capability": lambda d: d["capabilities"].append("tools"),
            "duplicate capability": lambda d: d["capabilities"].append("chat"),
            "priority range": lambda d: d.update(priority=65536),
            "boolean integer": lambda d: d.update(max_context=True),
            "short magic": lambda d: d["format"].update(magic_hex="534b"),
            "weights prefix": lambda d: d["models"][0].update(weights_id="0" * 64),
        }
        for name, mutate in cases.items():
            value = copy.deepcopy(base)
            mutate(value)
            with self.subTest(name), self.assertRaises(EngineDataError):
                parse_descriptor(json.dumps(value).encode())
        for name, data in {
            "duplicate key": b'{"id":1,"id":2}',
            "fraction": TABLE_DESCRIPTOR.replace(b'"priority":0', b'"priority":0.0'),
            "negative zero": TABLE_DESCRIPTOR.replace(b'"priority":0', b'"priority":-0'),
            "nested negative zero": TABLE_DESCRIPTOR.replace(b'"min_memory_bytes":0',
                                                             b'"min_memory_bytes":-0'),
            "long integer": TABLE_DESCRIPTOR.replace(b'"priority":0', b'"priority":' + b"9" * 5000),
            "deep nesting": b"[" * 10000 + b"]" * 10000,
            "backend list": TABLE_DESCRIPTOR.replace(b'"backend":"cpu"', b'"backend":["cpu"]'),
            "backend object": TABLE_DESCRIPTOR.replace(b'"backend":"cpu"', b'"backend":{}'),
            "byte order mark": b"\xef\xbb\xbf" + TABLE_DESCRIPTOR,
            "invalid utf-8": b'{"id":"\xff"}',
            "oversize": b" " * (64 * 1024 + 1),
        }.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                parse_descriptor(data)

    def test_model_source_is_optional_and_names_one_published_file(self):
        self.assertNotIn("source", parse_descriptor(TABLE_DESCRIPTOR)["models"][0])
        base = json.loads(NINFER_DESCRIPTOR)

        def parsed(field, value):
            changed = copy.deepcopy(base)
            changed["models"][0]["source"][field] = value
            return parse_descriptor(json.dumps(changed).encode())

        valid = {
            "repo": ("o/m", "o_1/m.x-2", "a" * 96 + "/" + "a" * 96),
            "revision": ("0123456789abcdef0123456789abcdef01234567",),
            "file": ("model.bin", "a/b/M-00001-of-00003.gguf", "m+lora.x", "a" * 256),
            "size_bytes": (1, 2**64 - 1),
        }
        invalid = {
            "repo": ("", "m", "/m", "o/", "o/m/x", "../m", "o/.m", "-o/m", "o/m.", "o/a..b",
                     "o/a--b", "o/m x", "o/m@main", "o\\m/x", "o/m%2f", "o/\u00e9", "o/m\n",
                     "o/" + "a" * 97, None, ["o", "m"]),
            "revision": ("", "main", "v1.0", "0" * 39, "0" * 41, "A" * 40, "0" * 40 + "\n", None),
            "file": ("", "/etc/passwd", "a//b", "a/", "./a", "../a", "a/../b", "a/..b", ".hidden/a",
                     "a/-b", "a.", "a\\b", "C:/a", "a b", "a?download=1", "a#b", "a%2fb", "a\0",
                     "a\n", "\u00e9.bin", "a" * 257, None, ["a"]),
            "size_bytes": (0, -1, 2**64, True, "1", None),
        }
        for field, values in valid.items():
            for value in values:
                with self.subTest(field=field, valid=value):
                    self.assertEqual(parsed(field, value)["models"][0]["source"][field], value)
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, invalid=value), self.assertRaises(EngineDataError):
                    parsed(field, value)
        with self.assertRaises(EngineDataError):
            parsed("branch", "main")
        for source in (None, "o/m", ["o/m", "0" * 40, "m.bin", 1]):
            changed = copy.deepcopy(base)
            changed["models"][0]["source"] = source
            with self.subTest(source=source), self.assertRaises(EngineDataError):
                parse_descriptor(json.dumps(changed).encode())
        for field in ("repo", "revision", "file", "size_bytes"):
            changed = copy.deepcopy(base)
            del changed["models"][0]["source"][field]
            with self.subTest(missing=field), self.assertRaises(EngineDataError):
                parse_descriptor(json.dumps(changed).encode())

    def test_accelerator_without_driver_api_is_valid_outside_cuda(self):
        value = json.loads(NINFER_DESCRIPTOR)
        value["hardware"].update(backend="vulkan")
        del value["hardware"]["min_driver_api"]
        self.assertEqual(parse_descriptor(json.dumps(value).encode())["hardware"]["backend"], "vulkan")

    def test_cuda_requires_driver_api_and_rejects_null(self):
        value = json.loads(NINFER_DESCRIPTOR)
        value["hardware"]["min_driver_api"] = None
        with self.assertRaises(EngineDataError):
            parse_descriptor(json.dumps(value).encode())
        del value["hardware"]["min_driver_api"]
        with self.assertRaises(EngineDataError):
            parse_descriptor(json.dumps(value).encode())


class ArchiveTests(unittest.TestCase):
    def test_archive_is_deterministic_and_round_trips(self):
        first = archive.archive_bytes(members())
        self.assertEqual(first, archive.archive_bytes(members()))
        self.assertEqual(first[4:10], b"\0\0\0\0\x02\xff")
        package = archive.read_package(first, archive.sha256(first))
        self.assertEqual(package.members, members())
        with tarfile.open(fileobj=io.BytesIO(first)) as tar:
            entries = tar.getmembers()
        self.assertEqual([m.name for m in entries], ["engine.json", "provenance.json", "engine", "LICENSE"])
        self.assertEqual([m.mode for m in entries], [0o644, 0o644, 0o755, 0o644])
        self.assertTrue(all(m.mtime == 0 and m.uid == 0 and m.uname == "" and m.isreg() for m in entries))

    def test_accelerator_image_is_optional_and_cpu_image_is_forbidden(self):
        data = archive.archive_bytes(members(NINFER_DESCRIPTOR))
        self.assertEqual(archive.read_package(data).provenance["image_sha256"], "c" * 64)
        jit = archive.archive_bytes(members(NINFER_DESCRIPTOR, image_sha256=None))
        self.assertIsNone(archive.read_package(jit).provenance["image_sha256"])
        with self.assertRaises(EngineDataError):
            archive.read_package(archive.archive_bytes(members(image_sha256="c" * 64)))

    def test_executable_header_must_match_os_and_arch(self):
        valid = {
            ("linux", "x86_64"): elf(62), ("linux", "aarch64"): elf(183, kind=2),
            ("macos", "aarch64"): macho(),
        }
        for (os_name, arch), data in valid.items():
            with self.subTest(os_name=os_name, arch=arch):
                package = archive.read_package(archive.archive_bytes(
                    members(executable=data, os=os_name, arch=arch)))
                self.assertEqual(package.members["engine"], data)
        invalid = {
            "arm elf as x86": (elf(183), "linux", "x86_64"),
            "x86 elf as arm": (elf(62), "linux", "aarch64"),
            "relocatable elf": (elf(62, kind=1), "linux", "x86_64"),
            "32-bit elf": (b"\x7fELF\x01" + elf()[5:], "linux", "x86_64"),
            "big-endian elf": (b"\x7fELF\x02\x02" + elf()[6:], "linux", "x86_64"),
            "short elf": (elf()[:32], "linux", "x86_64"),
            "x86 mach-o as arm": (macho(0x01000007), "macos", "aarch64"),
            "mach-o dylib": (macho(filetype=6), "macos", "aarch64"),
            "fat mach-o": (b"\xca\xfe\xba\xbe" + macho()[4:], "macos", "aarch64"),
            "elf as macos": (elf(183), "macos", "aarch64"),
            "unsupported target": (macho(0x01000007), "macos", "x86_64"),
            "windows": (b"MZ" + bytes(64), "windows", "x86_64"),
        }
        for name, (data, os_name, arch) in invalid.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                archive.read_package(archive.archive_bytes(
                    members(executable=data, os=os_name, arch=arch)))

    def test_rejects_provenance_mismatches(self):
        cases = {
            "id": {"id": "other-engine"}, "descriptor": {"descriptor_sha256": "0" * 64},
            "executable": {"executable_sha256": "0" * 64}, "license": {"license_sha256": "0" * 64},
            "source kind": {"source_kind": "branch"}, "short source": {"source": "a" * 39},
            "version": {"release_version": "01.0.0"}, "os": {"os": "darwin"},
            "image on cpu": {"image_sha256": "c" * 64}, "upper digest": {"recipe_sha256": "B" * 64},
            "os list": {"os": ["linux"]}, "source kind list": {"source_kind": ["commit"]},
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                archive.read_package(archive.archive_bytes(members(**change)))
        with self.assertRaises(EngineDataError):
            archive.read_package(archive.archive_bytes(members()), "0" * 64)

    def test_provenance_accepts_other_valid_spacing_and_key_order(self):
        self.assertTrue(members()["provenance.json"].startswith(b'{\n  "schema_version": 1,\n'))
        for name, encode in {
            "compact": lambda v: json.dumps(v, separators=(",", ":")).encode(),
            "reversed": lambda v: json.dumps(dict(reversed(list(v.items())))).encode(),
            "whitespace": lambda v: b"\t\r\n " + json.dumps(v, indent=7).encode() + b" \n",
        }.items():
            with self.subTest(name):
                data = archive.archive_bytes(members(raw_provenance=encode))
                self.assertEqual(archive.read_package(data).provenance["id"], TABLE)

    def test_rejects_invalid_provenance_json(self):
        for name, encode in {
            "duplicate key": lambda v: archive.provenance_bytes(v).replace(
                b'{\n', b'{\n  "id": "x",\n', 1),
            "negative zero": lambda v: archive.provenance_bytes(v).replace(
                b'"schema_version": 1', b'"schema_version": -0'),
            "extra key": lambda v: json.dumps({**v, "extra": None}).encode(),
        }.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                archive.read_package(archive.archive_bytes(members(raw_provenance=encode)))

    def test_rejects_structural_tampering(self):
        good = members()
        raw = archive.tar_bytes(good)

        def tar_with(build):
            output = io.BytesIO()
            with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                build(tar)
            return gz(output.getvalue())

        def add(tar, name, data, **fields):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), fields.pop("mode", 0o644), 0
            for key, value in fields.items():
                setattr(info, key, value)
            tar.addfile(info, io.BytesIO(data))

        def ordered(tar, skip=None, extra=None, **overrides):
            for name, mode, _ in archive.ENTRIES:
                if name != skip:
                    add(tar, name, good[name], **{"mode": mode, **overrides.get(name, {})})
            if extra:
                extra(tar)

        cases = {
            "trailing gzip data": archive.archive_bytes(good) + b"\0",
            "second gzip member": archive.archive_bytes(good) + gz(b""),
            "trailing tar data": gz(raw + b"\0" * 512),
            "truncated": archive.archive_bytes(good)[:-9],
            "gzip filename": gzip.compress(raw, mtime=0)[:3] + b"\x08" + gzip.compress(raw, mtime=0)[4:],
            "gzip mtime": gzip.compress(raw, mtime=1),
            "gzip crc": (lambda d: d[:-8] + bytes([d[-8] ^ 1]) + d[-7:])(archive.archive_bytes(good)),
            "gzip size": (lambda d: d[:-4] + bytes([d[-4] ^ 1]) + d[-3:])(archive.archive_bytes(good)),
            "corrupt deflate": (lambda d: d[:10] + b"\xff" * 8 + d[18:])(archive.archive_bytes(good)),
            "missing entry": tar_with(lambda t: ordered(t, skip="LICENSE")),
            "extra entry": tar_with(lambda t: ordered(t, extra=lambda x: add(x, "notes", b"x"))),
            "wrong mode": tar_with(lambda t: ordered(t, **{"engine": {"mode": 0o644}})),
            "owner": tar_with(lambda t: ordered(t, **{"LICENSE": {"uid": 1}})),
            "mtime": tar_with(lambda t: ordered(t, **{"LICENSE": {"mtime": 1}})),
            "uname": tar_with(lambda t: ordered(t, **{"LICENSE": {"uname": "root"}})),
        }
        order = list(reversed(archive.ENTRIES))
        cases["order"] = tar_with(lambda t: [add(t, n, good[n], mode=m) for n, m, _ in order])
        for kind, name in ((tarfile.SYMTYPE, "engine"), (tarfile.DIRTYPE, "engine"),
                           (tarfile.LNKTYPE, "engine")):
            def link(tar, kind=kind, name=name):
                for entry, mode, _ in archive.ENTRIES:
                    if entry == name:
                        info = tarfile.TarInfo(entry)
                        info.type, info.linkname, info.mode = kind, "engine.json", mode
                        tar.addfile(info)
                    else:
                        add(tar, entry, good[entry], mode=mode)
            cases[f"type {kind!r}"] = tar_with(link)
        for name, path in (("traversal", "../engine"), ("absolute", "/engine"), ("nested", "x/engine")):
            cases[name] = tar_with(lambda t, p=path: [
                add(t, p if n == "engine" else n, good[n], mode=m) for n, m, _ in archive.ENTRIES])
        pax = io.BytesIO()
        with tarfile.open(fileobj=pax, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name, mode, _ in archive.ENTRIES:
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.pax_headers = len(good[name]), mode, {"comment": "x"}
                tar.addfile(info, io.BytesIO(good[name]))
        cases["pax header"] = gz(pax.getvalue())
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                archive.read_package(data)

    def test_rejects_oversized_member_before_reading_it(self):
        header = archive._header("engine.json", 0o644, 64 * 1024 + 1)
        raw = header.tobuf(tarfile.USTAR_FORMAT, "utf-8", "surrogateescape") + b"\0" * 1024
        with self.assertRaisesRegex(EngineDataError, "size limit"):
            archive.read_package(gz(raw))

    def test_decompressed_bound_is_exact(self):
        data = archive.archive_bytes(members())
        size = len(archive.tar_bytes(members()))
        with mock.patch.object(archive, "MAX_TAR_BYTES", size):
            archive.read_package(data)
        with mock.patch.object(archive, "MAX_TAR_BYTES", size - 1), \
                self.assertRaisesRegex(EngineDataError, "decompressed size"):
            archive.read_package(data)

    def test_member_limits_fit_within_the_archive_bound(self):
        empty = {name: b"" for name, _, _ in archive.ENTRIES}
        # Empty members give the headers and record padding; each member may add one padding block.
        overhead = len(archive.tar_bytes(empty)) + len(empty) * tarfile.BLOCKSIZE
        self.assertLessEqual(sum(limit for _, _, limit in archive.ENTRIES) + overhead,
                             archive.MAX_TAR_BYTES)

    def test_archive_name(self):
        self.assertEqual(archive.archive_name(TABLE, "macos", "aarch64"),
                         "skippy-engine-table-example-cpu-macos-aarch64.tar.gz")


class RegistryTests(unittest.TestCase):
    def test_registry_declares_both_engines(self):
        engines = registry.load(ROOT)
        registry.check_cargo(ROOT, engines)
        ninfer, table = engines[NINFER], engines[TABLE]
        self.assertEqual((ninfer.package, ninfer.bin, ninfer.features, ninfer.recipe),
                         ("skippy-engine-ninfer", "skippy-engine-ninfer", ("ninfer-cuda",),
                          "ninfer-ptx"))
        self.assertEqual(ninfer.image_sha256,
                         "57f94a34b6fc9cadee4b38f0cc34db1023a86c8d1349fdc67c1a1a572dc20078")
        self.assertEqual((ninfer.targets, ninfer.release), (("linux-x86_64",), False))
        self.assertEqual((table.targets, table.release, table.image_sha256),
                         (("linux-x86_64", "macos-aarch64"), False, None))

    def test_ninfer_notice_names_every_revision_its_kernels_derive_from(self):
        notice = (ROOT / registry.load(ROOT)[NINFER].notice).read_text(encoding="utf-8")
        self.assertIn("https://github.com/Neroued/ninfer", notice)
        named = re.findall(r"\b[0-9a-f]{40}\b", notice)
        used = set()
        for path in (ROOT / "crates/skippy-specialize/kernels").rglob("*.rs"):
            lines = path.read_text(encoding="utf-8").splitlines()
            header = "\n".join(line for line in lines[:20] if line.startswith("//"))
            if "ninfer" not in header.lower():
                continue
            # A header may shorten a revision to its first eight digits.
            for revision in re.findall(r"\b(?:[0-9a-f]{40}|[0-9a-f]{8})\b", header):
                with self.subTest(path=path.name, revision=revision):
                    full = [name for name in named if name.startswith(revision)]
                    self.assertEqual(len(full), 1)
                    used.update(full)
        self.assertEqual(used, set(named))

    def test_recipe_digest_binds_registration_and_target(self):
        engines = registry.load(ROOT)
        table = engines[TABLE]
        digest = registry.recipe_sha256(ROOT, table, "linux-x86_64")
        self.assertEqual(digest, registry.recipe_sha256(ROOT, table, "linux-x86_64"))
        self.assertNotEqual(digest, registry.recipe_sha256(ROOT, table, "macos-aarch64"))
        changed = registry.Engine(**{**table.__dict__, "registration": {**table.registration, "release": True}})
        self.assertNotEqual(digest, registry.recipe_sha256(ROOT, changed, "linux-x86_64"))

    def registry_copy(self):
        """A scratch root holding the registry and every file it registers."""
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        source = json.loads((ROOT / registry.REGISTRY).read_bytes())
        for entry in source["engines"]:
            for name in filter(None, (entry["descriptor"], entry["notice"])):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
        (root / "ci").mkdir()
        return root, source

    def load_with(self, root, value):
        (root / registry.REGISTRY).write_text(json.dumps(value))
        return registry.load(root)

    @staticmethod
    def entry(value, ident):
        return next(entry for entry in value["engines"] if entry["id"] == ident)

    def test_scratch_copy_is_valid(self):
        root, source = self.registry_copy()
        self.assertEqual(set(self.load_with(root, source)), set(registry.load(ROOT)))

    def test_rejects_invalid_registrations(self):
        root, source = self.registry_copy()
        cases = {
            "unknown key": (TABLE, lambda e: e.update(command="make")),
            "unknown recipe": (TABLE, lambda e: e.update(recipe="shell")),
            "recipe list": (TABLE, lambda e: e.update(recipe=["cargo"])),
            "traversal": (TABLE, lambda e: e.update(descriptor="../descriptor.json")),
            "absolute": (TABLE, lambda e: e.update(descriptor="/etc/hosts")),
            "missing descriptor": (TABLE, lambda e: e.update(descriptor="ci/absent.json")),
            "unknown target": (TABLE, lambda e: e.update(targets=["windows-x86_64"])),
            "target list": (TABLE, lambda e: e.update(targets=[["linux-x86_64"]])),
            "target object": (TABLE, lambda e: e.update(targets=[{}])),
            "duplicate target": (TABLE, lambda e: e.update(targets=["linux-x86_64"] * 2)),
            "notice path": (TABLE, lambda e: e.update(notice="ci/absent.txt")),
            "notice type": (TABLE, lambda e: e.update(notice=["LICENSE"])),
            "notice omitted": (TABLE, lambda e: e.pop("notice")),
            "release string": (TABLE, lambda e: e.update(release="false")),
            "cpu image": (TABLE, lambda e: e.update(image_sha256="0" * 64)),
            "id mismatch": (TABLE, lambda e: e.update(id="other-engine")),
            "feature syntax": (TABLE, lambda e: e.update(features=["a,b"])),
            "feature list": (TABLE, lambda e: e.update(features=[["a"]])),
            "required image missing": (NINFER, lambda e: e.update(image_sha256=None)),
            "image case": (NINFER, lambda e: e.update(image_sha256="A" * 64)),
        }
        for name, (ident, mutate) in cases.items():
            value = copy.deepcopy(source)
            mutate(self.entry(value, ident))
            with self.subTest(name), self.assertRaises(EngineDataError):
                self.load_with(root, value)
        value = copy.deepcopy(source)
        value["engines"].append(copy.deepcopy(self.entry(value, TABLE)))
        with self.assertRaises(EngineDataError):
            self.load_with(root, value)
        for data in (b"{", b'{"schema_version":1,"engines":-0}', b"[]"):
            (root / registry.REGISTRY).write_bytes(data)
            with self.subTest(data), self.assertRaises(EngineDataError):
                registry.load(root)
        (root / registry.REGISTRY).unlink()
        with self.assertRaises(EngineDataError):
            registry.load(root)

    def test_accelerator_cargo_recipe_may_omit_image(self):
        root, source = self.registry_copy()
        value = copy.deepcopy(source)
        entry = self.entry(value, NINFER)
        entry.update(recipe="cargo", image_sha256=None)
        self.assertIsNone(self.load_with(root, value)[NINFER].image_sha256)
        entry["image_sha256"] = "0" * 64
        with self.assertRaises(EngineDataError):
            self.load_with(root, value)

    def test_check_cargo_requires_matching_manifest_package(self):
        root, source = self.registry_copy()
        engines = self.load_with(root, source)
        table = engines[TABLE]
        manifest = root / table.manifest
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text('[package]\nname = "other"\n[[bin]]\nname = "skippy-engine-table"\n')
        with self.assertRaises(EngineDataError):
            registry.check_cargo(root, {TABLE: table})
        manifest.write_text(
            f'[package]\nname = "{table.package}"\n[[bin]]\nname = "{table.bin}"\n')
        registry.check_cargo(root, {TABLE: table})


@unittest.skipIf(shutil.which("git") is None, "git is required for tree identities")
class SourceTreeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "source"
        (self.root / "src").mkdir(parents=True)
        (self.root / "src/lib.rs").write_text("fn main() {}\n")
        (self.root / ".gitignore").write_text("*.rs\n")
        (self.root / "target").mkdir()
        (self.root / "target/out").write_text("ignored\n")
        (self.root / "dist").mkdir()
        (self.root / "dist/a.tar.gz").write_text("ignored\n")

    def reference_tree(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        with tempfile.TemporaryDirectory() as store:
            git = ["git", f"--git-dir={store}/g", f"--work-tree={self.root}"]
            subprocess.run(["git", "init", "-q", "--bare", f"{store}/g"], check=True, env=env)
            subprocess.run([*git, "add", "-f", "src/lib.rs", ".gitignore", "nested/target/x"],
                           check=True, env=env, cwd=self.root)
            return subprocess.check_output([*git, "write-tree"], env=env, text=True).strip()

    def test_tree_excludes_only_root_outputs_and_ignores_gitignore(self):
        (self.root / "nested/target").mkdir(parents=True)
        (self.root / "nested/target/x").write_text("kept\n")
        self.assertEqual(tree_id(self.root), self.reference_tree())
        self.assertEqual(tree_source(self.root, self.reference_tree()).kind, "tree")

    def test_rejects_changed_extra_or_marked_sources(self):
        (self.root / "nested/target").mkdir(parents=True)
        (self.root / "nested/target/x").write_text("kept\n")
        expected = self.reference_tree()
        (self.root / "notes.md").write_text("extra\n")
        with self.assertRaises(ValueError):
            tree_source(self.root, expected)
        (self.root / "notes.md").unlink()
        (self.root / ".git").write_text("gitdir: elsewhere\n")
        with self.assertRaises(ValueError):
            tree_source(self.root, expected)
        (self.root / ".git").unlink()
        for bad in ("A" * 40, "a" * 39, None):
            with self.subTest(bad), self.assertRaises(ValueError):
                tree_source(self.root, bad)

    def test_commit_mode_requires_the_repository_top_level(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
        subprocess.run([*git, "init", "-q"], check=True, env=env, cwd=self.root)
        subprocess.run([*git, "add", "-f", "-A"], check=True, env=env, cwd=self.root)
        subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True, env=env, cwd=self.root)
        with mock.patch.dict(os.environ, env, clear=True):
            with chdir(self.root):
                self.assertEqual(commit_source(self.root).kind, "commit")
            nested = self.root / "src"
            with chdir(nested), self.assertRaisesRegex(ValueError, "top level"):
                commit_source(nested)
            exported = self.root / "target/export"
            exported.mkdir()
            with chdir(exported), self.assertRaisesRegex(ValueError, "top level"):
                commit_source(exported)
            with chdir(self.root), mock.patch.dict(os.environ, {"GIT_DIR": str(self.root / ".git")}), \
                    self.assertRaises(ValueError):
                commit_source(self.root)


class ImageReceiptTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.image = Path(scratch.name) / "device.image"
        self.image.write_bytes(b"synthetic device image\n")
        self.digest = archive.sha256(self.image.read_bytes())
        self.receipt = self.image.with_name(self.image.name + ".receipt")
        self.engine = mock.Mock(id="synthetic", image_sha256=self.digest)

    def test_accepts_exact_130_byte_receipt(self):
        line = f"{self.digest} {'d' * 64}\n".encode()
        self.assertEqual(len(line), 130)
        self.receipt.write_bytes(line)
        self.assertEqual(engine_build.verified_image(self.image, self.engine),
                         self.image.read_bytes())

    def test_rejects_invalid_receipts_and_digests(self):
        cases = {
            "short": f"{self.digest} {'d' * 63}\n".encode(),
            "oversized": f"{self.digest} {'d' * 64}\n\n".encode(),
            "no newline": f"{self.digest} {'d' * 64}".encode(),
            "wrong digest": f"{'0' * 64} {'d' * 64}\n".encode(),
            "upper case": f"{self.digest.upper()} {'d' * 64}\n".encode(),
            "missing": None,
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.receipt.unlink(missing_ok=True)
                if data is not None:
                    self.receipt.write_bytes(data)
                with self.assertRaises(ValueError):
                    engine_build.verified_image(self.image, self.engine)
        self.receipt.write_bytes(f"{self.digest} {'d' * 64}\n".encode())
        with self.assertRaises(ValueError):
            engine_build.verified_image(self.image, mock.Mock(id="x", image_sha256="0" * 64))
        self.image.unlink()
        with self.assertRaises(ValueError):
            engine_build.verified_image(self.image, self.engine)


class CargoEnvironmentTests(unittest.TestCase):
    def test_tree_builds_default_linker_probes_into_target(self):
        root = Path("/source")
        image = {IMAGE_ENV: "/device.image", IMAGE_SHA_ENV: "e" * 64}
        tree, commit = mock.Mock(kind="tree"), mock.Mock(kind="commit")
        key = engine_build.LINKER_PROBE_ENV
        for environ in ({}, {key: ""}):
            with self.subTest(environ=environ):
                result = engine_build.cargo_environment(root, tree, image, environ)
                self.assertEqual(result, {**image, key: str(root / "target/engine-linker-probes")})
        supplied = engine_build.cargo_environment(root, tree, image, {key: "/operator/probes"})
        self.assertEqual(supplied, image)
        self.assertEqual(engine_build.cargo_environment(root, commit, image, {}), image)
        self.assertEqual(image, {IMAGE_ENV: "/device.image", IMAGE_SHA_ENV: "e" * 64})


class ImageProducerEnvironmentTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.engine = mock.Mock(id="synthetic", package="pkg", bin="bin", features=(),
                                recipe="fixture-image", image_sha256="e" * 64,
                                targets=("linux-x86_64",),
                                descriptor="d.json", manifest="crates/pkg/Cargo.toml")
        self.enterContext(mock.patch.dict(recipes.RECIPES, {"fixture-image": IMAGE_RECIPE}))
        self.calls = []

    def run_build(self, environ):
        def record(args, **kwargs):
            self.calls.append((args, dict(kwargs.get("overrides") or {})))
            raise RuntimeError("stop after recording")

        with mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(engine_build, "resolve", return_value=mock.Mock(kind="tree")), \
                mock.patch.object(engine_build, "expected_identity",
                                  return_value={"os": "linux", "arch": "x86_64"}), \
                mock.patch.object(engine_build, "verified_image", return_value=b"image"), \
                mock.patch.object(engine_build, "command", side_effect=record), \
                mock.patch.object(Path, "read_bytes", return_value=b"{}"):
            with self.assertRaises(RuntimeError):
                engine_build.build(self.root, self.engine, "linux-x86_64", "a" * 40)

    def test_image_producer_and_worker_share_the_linker_probe_override(self):
        key = engine_build.LINKER_PROBE_ENV
        default = str(self.root.resolve() / "target/engine-linker-probes")
        for environ, expected in (({}, {key: default}), ({key: "/operator/probes"}, {})):
            with self.subTest(environ=environ):
                self.calls.clear()
                self.run_build(environ)
                self.assertEqual(self.calls[0], (["fixture-producer"], expected))

    def test_worker_build_keeps_probe_and_image_overrides(self):
        self.calls.clear()

        def record(args, **kwargs):
            self.calls.append((args, dict(kwargs.get("overrides") or {})))
            if args[0] == "cargo":
                raise RuntimeError("stop after recording")

        key = engine_build.LINKER_PROBE_ENV
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(engine_build, "resolve", return_value=mock.Mock(kind="tree")), \
                mock.patch.object(engine_build, "expected_identity",
                                  return_value={"os": "linux", "arch": "x86_64"}), \
                mock.patch.object(engine_build, "verified_image", return_value=b"image"), \
                mock.patch.object(engine_build, "command", side_effect=record), \
                mock.patch.object(Path, "read_bytes", return_value=b"{}"), \
                self.assertRaises(RuntimeError):
            engine_build.build(self.root, self.engine, "linux-x86_64", "a" * 40)
        (producer, producer_env), (cargo, cargo_env) = self.calls
        self.assertEqual(producer, ["fixture-producer"])
        self.assertEqual(cargo[:2], ["cargo", "build"])
        self.assertEqual(cargo_env[key], producer_env[key])
        self.assertEqual(cargo_env[IMAGE_SHA_ENV], "e" * 64)
        self.assertNotIn(RUSTFLAGS_ENV, producer_env)
        self.assertIn(f"--remap-path-prefix={self.root.resolve()}=/skippy",
                      cargo_env[RUSTFLAGS_ENV].split("\x1f"))

    def test_supplied_image_does_not_run_the_producer(self):
        environ = {IMAGE_ENV: "/supplied/device.image", IMAGE_SHA_ENV: "e" * 64}
        with mock.patch.dict(os.environ, environ, clear=True), \
                mock.patch.object(engine_build, "verified_image", return_value=b"image"), \
                mock.patch.object(engine_build, "command") as run:
            _, overrides = engine_build.produce_image(self.root, self.engine,
                                                      overrides={"X": "1"})
        run.assert_not_called()
        self.assertEqual(overrides[IMAGE_ENV], "/supplied/device.image")


class CargoArgsTests(unittest.TestCase):
    def test_platform_specific_arguments(self):
        engine = mock.Mock(package="pkg", bin="bin", features=("a", "b"))
        common = ["--locked", "--release", "-p", "pkg", "--bin", "bin",
                  "--message-format=json-render-diagnostics", "--no-default-features",
                  "--features", "a,b"]
        for target in ("linux-x86_64", "linux-aarch64"):
            self.assertEqual(engine_build.cargo_args(engine, target), ["cargo", "build", *common])
        self.assertEqual(engine_build.cargo_args(engine, "macos-aarch64"),
                         ["cargo", "rustc", *common, "--", "-C", "link-arg=-Wl,-S"])
        engine.features = ()
        self.assertEqual(engine_build.cargo_args(engine, "linux-x86_64")[-1], "--no-default-features")


class VerifyFileTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.data = archive.archive_bytes(members())
        self.path = self.directory / archive.archive_name(TABLE, "linux", "x86_64")
        self.path.write_bytes(self.data)
        self.sidecar = self.path.with_name(self.path.name + ".sha256")
        self.sidecar.write_bytes(engine_build.sidecar(self.path, self.data))
        self.engines = registry.load(ROOT)

    def verify(self):
        return engine_build.verify_file(ROOT, self.engines, self.path)

    def test_sidecar_matches_write_checksum_format(self):
        from lib import ci_artifacts
        ci_artifacts.check_checksum(self.path)

    def test_rejects_unsafe_or_mismatched_files_before_parsing(self):
        with mock.patch.object(engine_build, "read_package") as parse:
            for name, setup in {
                "archive symlink": lambda: (self.path.rename(self.directory / "real"),
                                            self.path.symlink_to(self.directory / "real")),
                "sidecar symlink": lambda: (self.sidecar.rename(self.directory / "sum"),
                                            self.sidecar.symlink_to(self.directory / "sum")),
                "sidecar too large": lambda: self.sidecar.write_bytes(b"0" * 513),
                "sidecar mismatch": lambda: self.sidecar.write_bytes(b"0" * 64 + b"  x\n"),
                "missing sidecar": lambda: self.sidecar.unlink(),
                "archive directory": lambda: (self.path.unlink(), self.path.mkdir()),
            }.items():
                with self.subTest(name):
                    self.setUp()
                    setup()
                    with self.assertRaises(ValueError):
                        self.verify()
            parse.assert_not_called()

    def test_rejects_oversized_archive_without_reading(self):
        with mock.patch.object(engine_build, "MAX_ARCHIVE_BYTES", len(self.data) - 1), \
                mock.patch.object(Path, "open", side_effect=AssertionError("read")), \
                self.assertRaisesRegex(ValueError, "exceeds"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
