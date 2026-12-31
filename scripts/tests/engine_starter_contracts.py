"""Offline checks for the engine starter generator on isolated source copies."""

import json
import os
import shutil
import stat
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_registry as registry  # noqa: E402
from lib import engine_starter as starter  # noqa: E402
from lib.engine_descriptor import EngineDataError, parse_descriptor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "crates" / starter.REFERENCE_PACKAGE
REFERENCE_FILES = (*starter.COPIED, "Cargo.toml", "fixtures/descriptor.json", "src/main.rs")


def tree(root):
    """Every entry under `root`: file bytes and mode, directory mode or link target."""
    entries = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        relative = path.relative_to(root).as_posix()
        if stat.S_ISLNK(info.st_mode):
            entries[relative] = ("link", os.readlink(path))
        elif stat.S_ISDIR(info.st_mode):
            entries[relative] = ("dir", stat.S_IMODE(info.st_mode))
        elif stat.S_ISREG(info.st_mode):
            entries[relative] = ("file", stat.S_IMODE(info.st_mode), path.read_bytes())
        else:
            entries[relative] = ("special", info.st_mode)
    return entries


def reference_entry():
    value = json.loads((ROOT / registry.REGISTRY).read_bytes())
    [entry] = [entry for entry in value["engines"] if entry["id"] == starter.REFERENCE_ID]
    return entry


class StarterTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="engine starter ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "source tree"
        (self.root / "ci").mkdir(parents=True)
        for relative in REFERENCE_FILES:
            target = self.root / "crates" / starter.REFERENCE_PACKAGE / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(TABLE / relative, target)
        self.write_registry([reference_entry()])
        os.chmod(self.root / registry.REGISTRY, 0o640)

    def write_registry(self, entries, indent=2):
        text = json.dumps({"schema_version": 1, "engines": entries}, indent=indent)
        (self.root / registry.REGISTRY).write_text(text + "\n")

    def create(self, ident):
        return starter.create(self.root, ident)

    def assert_rejected(self, ident, message):
        target = self.root / f"crates/skippy-engine-{ident}"
        existed = os.path.lexists(target)
        before = tree(self.root)
        with self.assertRaisesRegex(EngineDataError, message):
            self.create(ident)
        self.assertEqual(tree(self.root), before)
        if not existed and "/" not in ident:
            self.assertFalse(os.path.lexists(target))

    def assert_generated(self, ident):
        package = self.create(ident)
        lib = package.replace("-", "_")
        crate = self.root / "crates" / package
        self.assertEqual(package, f"skippy-engine-{ident}")
        for relative in starter.COPIED:
            self.assertEqual((crate / relative).read_bytes(), (TABLE / relative).read_bytes())
        manifest = tomllib.loads((crate / "Cargo.toml").read_text())
        source = tomllib.loads((TABLE / "Cargo.toml").read_text())
        self.assertEqual(manifest["package"]["name"], package)
        self.assertFalse(manifest["package"]["publish"])
        self.assertEqual(manifest["lib"], {"name": lib, "path": "src/lib.rs"})
        self.assertEqual(manifest["bin"], [{"name": package, "path": "src/main.rs"}])
        self.assertEqual(manifest["dependencies"], source["dependencies"])
        self.assertEqual(manifest["dev-dependencies"], source["dev-dependencies"])
        raw = (crate / "fixtures/descriptor.json").read_bytes()
        self.assertTrue(raw.endswith(b"}\n") and raw.count(b"\n") == 1)
        reference = parse_descriptor((TABLE / "fixtures/descriptor.json").read_bytes())
        self.assertEqual(parse_descriptor(raw), {**reference, "id": ident})
        main = (crate / "src/main.rs").read_text()
        self.assertIn(f"use {lib}::TableAdapter;", main)
        self.assertIn('format_args!("{}: {error}", env!("CARGO_PKG_NAME"))', main)
        readme = (crate / "README.md").read_text()
        self.assertIn(f"--engine {ident}", readme)
        self.assertIn(starter.GUIDE, readme)
        engines = registry.load(self.root)
        registry.check_cargo(self.root, engines)
        entry = engines[ident]
        self.assertEqual((entry.package, entry.bin, entry.features, entry.recipe,
                          entry.image_sha256, entry.targets, entry.release),
                         (package, package, (), "cargo", None,
                          engines[starter.REFERENCE_ID].targets, False))
        return package

    def test_generates_registered_private_crates(self):
        original = (self.root / registry.REGISTRY).read_bytes()
        reference = json.loads(original)["engines"]
        for ident in ("demo", "demo-cpu", "demo-cpu-two", "demo-cpu-two-x", "my-format-cpu2"):
            self.assert_generated(ident)
        raw = (self.root / registry.REGISTRY).read_bytes()
        self.assertTrue(raw.startswith(original.rstrip()[:-1].rstrip()[:-1].rstrip()))
        self.assertEqual(json.loads(raw)["engines"][:len(reference)], reference)
        self.assertEqual(stat.S_IMODE((self.root / registry.REGISTRY).stat().st_mode), 0o640)
        self.assertFalse(os.path.lexists(self.root / starter.LOCK))

    def test_generates_a_crate_next_to_every_registered_engine(self):
        shutil.copyfile(ROOT / registry.REGISTRY, self.root / registry.REGISTRY)
        for engine in registry.load(ROOT).values():
            for relative in (engine.descriptor, engine.manifest, engine.notice):
                if relative is not None:
                    target = self.root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / relative, target)
        self.assert_generated("demo")

    def test_appends_to_compact_and_crlf_registries(self):
        for layout in ("compact", "crlf"):
            with self.subTest(layout):
                self.setUp()
                path = self.root / registry.REGISTRY
                if layout == "compact":
                    path.write_text(json.dumps(json.loads(path.read_bytes()),
                                               separators=(",", ":")))
                else:
                    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
                original = path.read_bytes()
                self.assert_generated("demo")
                raw = path.read_bytes()
                self.assertEqual(json.loads(raw)["engines"][0], reference_entry())
                if layout == "crlf":
                    self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
                else:
                    self.assertNotIn(b"\n", raw)
                self.assertTrue(raw.startswith(original[:original.rindex(b"}", 0, original.rindex(b"]"))]))

    def test_next_steps_name_no_checkout_path(self):
        text = starter.next_steps("demo", "skippy-engine-demo")
        self.assertNotIn(str(ROOT), text)
        self.assertIn("Cargo.lock", text)
        self.assertIn("release false", text)
        self.assertIn("--engine demo", text)
        self.assertIn(starter.GUIDE, text)

    def test_rejects_invalid_ids(self):
        for ident, message in (("Bad", "invalid"), ("a/b", "invalid"), ("native", "reserved"),
                               ("auto", "reserved"), ("", "invalid"), ("a" * 51, "too long"),
                               ("a" * 65, "64")):
            with self.subTest(ident=ident):
                self.assert_rejected(ident, message)
        self.assertEqual(starter.starter_names("a" * 50)[0], "skippy-engine-" + "a" * 50)

    def test_rejects_conflicts(self):
        self.assert_rejected(starter.REFERENCE_ID, "already registered")
        self.assert_rejected("table", "already")
        (self.root / "crates/skippy-engine-demo").mkdir()
        self.assert_rejected("demo", "already exists")
        os.rmdir(self.root / "crates/skippy-engine-demo")
        os.symlink(self.root / "elsewhere", self.root / "crates/skippy-engine-demo")
        self.assert_rejected("demo", "already exists")
        os.unlink(self.root / "crates/skippy-engine-demo")
        (self.root / "crates/other").mkdir()
        (self.root / "crates/other/Cargo.toml").write_text(
            '[package]\nname = "other"\n\n[[bin]]\nname = "skippy-engine-demo"\n')
        self.assert_rejected("demo", "Cargo names already in use")

    def test_rejects_unreadable_sibling_manifests(self):
        other = self.root / "crates/other"
        other.mkdir()
        (other / "Cargo.toml").write_bytes(b"\xff[package\n")
        self.assert_rejected("demo", "cannot read crates/other/Cargo.toml")
        (other / "Cargo.toml").unlink()
        if hasattr(os, "mkfifo"):
            os.mkfifo(other / "Cargo.toml")
            self.assert_rejected("demo", "not a regular file")
            (other / "Cargo.toml").unlink()
        os.symlink(TABLE / "Cargo.toml", other / "Cargo.toml")
        self.assert_rejected("demo", "not a regular file")

    def test_rejects_invalid_registered_manifest(self):
        (self.root / "crates/skippy-engine-table/Cargo.toml").write_bytes(b"\xff\n")
        self.assert_rejected("demo", "not valid UTF-8 TOML")

    def test_rejects_conflicting_registration(self):
        other = {**reference_entry(), "id": "other-cpu", "package": "skippy-engine-demo",
                 "bin": "skippy-engine-demo", "descriptor": "crates/other/descriptor.json"}
        descriptor = json.loads((TABLE / "fixtures/descriptor.json").read_bytes())
        descriptor["id"] = "other-cpu"
        path = self.root / "crates/other/descriptor.json"
        path.parent.mkdir()
        path.write_text(json.dumps(descriptor, separators=(",", ":")) + "\n")
        self.write_registry([reference_entry(), other])
        (self.root / "crates/skippy-engine-demo").mkdir()
        (self.root / "crates/skippy-engine-demo/Cargo.toml").write_text(
            '[package]\nname = "skippy-engine-demo"\n\n[[bin]]\nname = "skippy-engine-demo"\n')
        self.assert_rejected("demo", "already registered")

    def test_rejects_invalid_registry(self):
        path = self.root / registry.REGISTRY
        path.write_bytes(path.read_bytes().replace(b'"release": false', b'"release": 0'))
        self.assert_rejected("demo", "release must be a boolean")

    def test_rejects_missing_or_linked_inputs(self):
        source = self.root / "crates/skippy-engine-table/src/table.rs"
        moved = source.with_name("moved.rs")
        source.rename(moved)
        self.assert_rejected("demo", "missing input")
        os.symlink(moved, source)
        self.assert_rejected("demo", "symbolic link")
        source.unlink()
        moved.rename(source)
        crate = self.root / "crates/skippy-engine-table"
        crate.rename(self.root / "table-copy")
        os.symlink(self.root / "table-copy", crate)
        self.assert_rejected("demo", "")

    def test_rejects_registry_edited_during_generation(self):
        path = self.root / registry.REGISTRY
        original = starter._validate

        def edit(*args):
            original(*args)
            path.write_bytes(path.read_bytes().replace(b'"schema_version": 1',
                                                       b'"schema_version":1'))

        with mock.patch.object(starter, "_validate", edit):
            with self.assertRaisesRegex(EngineDataError, "changed during generation"):
                self.create("demo")
        self.assertIn(b'"schema_version":1', path.read_bytes())
        self.assertFalse(os.path.lexists(self.root / "crates/skippy-engine-demo"))
        self.assertEqual(sorted(p.name for p in (self.root / "ci").iterdir()), ["engines.json"])

    def test_held_lock_prevents_registry_update(self):
        lock = self.root / starter.LOCK
        lock.write_bytes(b"")
        before = tree(self.root)
        with self.assertRaisesRegex(EngineDataError, "stale"):
            self.create("demo")
        self.assertEqual(tree(self.root), before)
        self.assertTrue(lock.exists())

    def test_rolls_back_crate_when_registry_replace_fails(self):
        before = tree(self.root)
        with mock.patch.object(starter.os, "replace", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.create("demo")
        self.assertEqual(tree(self.root), before)

    def test_keeps_crate_changed_before_registry_replace_fails(self):
        crate = self.root / "crates/skippy-engine-demo"
        registry_before = (self.root / registry.REGISTRY).read_bytes()

        def interfere(*_):
            (crate / "notes.txt").write_text("user file\n")
            (crate / "src/lib.rs").write_text("// edited\n")
            raise OSError("disk full")

        with mock.patch.object(starter.os, "replace", side_effect=interfere):
            with self.assertRaisesRegex(OSError, "disk full") as caught:
                self.create("demo")
        self.assertTrue(any("left in place" in note for note in caught.exception.__notes__))
        self.assertEqual((crate / "notes.txt").read_text(), "user file\n")
        self.assertEqual((crate / "src/lib.rs").read_text(), "// edited\n")
        self.assertEqual((self.root / registry.REGISTRY).read_bytes(), registry_before)
        self.assertFalse(os.path.lexists(self.root / starter.LOCK))


if __name__ == "__main__":
    unittest.main()
