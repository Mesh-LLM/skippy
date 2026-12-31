"""Offline contracts for the engine release roster, catalog and release verification."""

import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_archive as archive  # noqa: E402
from lib import engine_qualification as qualification  # noqa: E402
from lib import engine_registry as registry  # noqa: E402
from lib import engine_release  # noqa: E402
from lib.engine_build import expected_identity, license_bytes, sidecar  # noqa: E402
from lib.engine_descriptor import EngineDataError  # noqa: E402
from lib.engine_recipes import RECIPES  # noqa: E402
from lib.engine_source import Source  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
TAG = "v0.81.0-rc.1"
SOURCE = "a" * 40
URL = "https://github.com/Mesh-LLM/skippy/releases"
LICENSE = b"Synthetic licence text\n"


def unused_id(base):
    """An engine ID, package and descriptor directory no checkout registration uses."""
    value = json.loads((ROOT / registry.REGISTRY).read_bytes())
    taken = {entry["id"] for entry in value["engines"]}
    taken |= {entry[key] for entry in value["engines"] for key in ("package", "bin")}
    taken |= {path.name for path in (ROOT / "crates").iterdir()}
    for index in range(1000):
        ident = f"{base}-{index}"
        if not taken & {ident, f"release-fixture-{ident}"}:
            return ident
    raise AssertionError("no free synthetic engine ID")


EXTRA = unused_id("release-fixture-cpu")
EXTRA_PACKAGE = f"release-fixture-{EXTRA}"


def elf(machine=62):
    return b"\x7fELF\x02\x01\x01" + bytes(9) + (3).to_bytes(2, "little") \
        + machine.to_bytes(2, "little") + bytes(44) + b"engine body"


def release_script():
    spec = importlib.util.spec_from_file_location("ci_release", SCRIPTS / "ci-release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Fixture:
    """A scratch registry that releases both a device image and a CPU worker."""

    def __init__(self, base):
        self.root = Path(base) / "source"
        self.root.mkdir()
        value = json.loads((ROOT / registry.REGISTRY).read_bytes())
        # Catalog ordering and swapped-archive checks need two release entries.
        device = next(entry for entry in value["engines"] if entry["image_sha256"] is not None)
        device["release"] = True
        template = next(entry for entry in value["engines"] if entry["image_sha256"] is None)
        descriptor = json.loads((ROOT / template["descriptor"]).read_bytes())
        descriptor["id"] = EXTRA
        extra = {**template, "id": EXTRA, "package": EXTRA_PACKAGE, "bin": EXTRA_PACKAGE,
                 "descriptor": f"crates/{EXTRA_PACKAGE}/descriptor.json",
                 "targets": ["linux-x86_64"], "release": True}
        self.write(extra["descriptor"], json.dumps(descriptor, separators=(",", ":")).encode() + b"\n")
        for entry in value["engines"]:
            for name in filter(None, (entry["descriptor"], entry["notice"])):
                self.write(name, (ROOT / name).read_bytes())
        value["engines"].append(extra)
        self.registry = value
        self.write(registry.REGISTRY, json.dumps(value).encode())
        self.write("Cargo.toml", f'[workspace.package]\nversion = "{TAG[1:]}"\n'.encode())
        self.write("LICENSE", LICENSE)
        images = [image for image in RECIPES.values() if image is not None]
        for relative in (*registry.RECIPE_INPUTS, *(name for image in images for name in image.inputs)):
            if not (self.root / relative).exists():
                self.write(relative, f"synthetic {relative}\n".encode())
        for entry in value["engines"]:
            manifest = self.root / f"crates/{entry['package']}/Cargo.toml"
            if not manifest.exists():
                self.write(manifest.relative_to(self.root).as_posix(), b"[package]\n")
        self.engines = registry.load(self.root)

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def package(self, engine, target, *, executable=None, descriptor=None, licence=None, **changes):
        descriptor = descriptor if descriptor is not None else engine.descriptor_bytes(self.root)
        executable = executable if executable is not None else elf()
        licence = licence if licence is not None else license_bytes(self.root, engine)
        identity = expected_identity(self.root, engine, Source("commit", SOURCE), target)
        provenance = {"schema_version": 1, **identity, "executable_sha256": archive.sha256(executable),
                      "descriptor_sha256": archive.sha256(descriptor),
                      "license_sha256": archive.sha256(licence), **changes}
        return archive.archive_bytes({"engine.json": descriptor,
                                      "provenance.json": archive.provenance_bytes(provenance),
                                      "engine": executable, "LICENSE": licence})

    def write_inputs(self, directory, **overrides):
        directory.mkdir(parents=True, exist_ok=True)
        for name, (engine, target) in engine_release.roster(self.engines).items():
            data = overrides.get(name) or self.package(engine, target)
            (directory / name).write_bytes(data)
            (directory / (name + ".sha256")).write_bytes(sidecar(directory / name, data))
        self.write_roster(directory)
        return directory

    def write_roster(self, directory, source=SOURCE):
        digests = {path.name: archive.sha256(path.read_bytes()) for path in directory.glob("*.tar.gz")}
        (directory / engine_release.STAGED_ROSTER).write_bytes(
            engine_release.staged_roster_bytes(source, digests))

    def release_nothing(self):
        for entry in self.registry["engines"]:
            entry["release"] = False
        self.write(registry.REGISTRY, json.dumps(self.registry).encode())
        self.engines = registry.load(self.root)


class RosterContract(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.fixture = Fixture(self.base)

    def test_roster_is_every_registered_release_target_and_excludes_examples(self):
        expected = {archive.archive_name(engine.id, *archive.TARGETS[target])
                    for engine in self.fixture.engines.values() if engine.release
                    for target in engine.targets}
        names = engine_release.roster(self.fixture.engines)
        self.assertEqual(set(names), expected)
        self.assertEqual(list(names), sorted(names))
        self.assertIn(archive.archive_name(EXTRA, "linux", "x86_64"), names)
        for engine in self.fixture.engines.values():
            per_target = {archive.archive_name(engine.id, *archive.TARGETS[target])
                          for target in engine.targets}
            if engine.release:
                self.assertLessEqual(per_target, set(names))
                self.assertTrue(all(names[name][0] is engine for name in per_target))
            else:
                self.assertFalse(per_target & set(names))
                self.assertFalse(any(row[0] is engine for row in names.values()))

    def test_real_registry_roster_is_buildable_by_ci(self):
        engines = registry.load(ROOT)
        names = engine_release.roster(engines)
        self.assertEqual(set(names), {archive.archive_name(engine.id, "linux", "x86_64")
                                      for engine in engines.values() if engine.release})

    def test_release_target_without_a_ci_producer_is_rejected(self):
        value = json.loads(json.dumps(self.fixture.registry))
        next(entry for entry in value["engines"] if entry["id"] == EXTRA)["targets"].append("macos-aarch64")
        self.fixture.write(registry.REGISTRY, json.dumps(value).encode())
        with self.assertRaisesRegex(EngineDataError, "CI does not build"):
            engine_release.roster(registry.load(self.fixture.root))


class EmptyRosterContract(unittest.TestCase):
    """`release: false` on every engine is a working state, not a missing build."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.fixture = Fixture(self.base)
        self.fixture.release_nothing()
        self.staged = self.base / "staged"

    def read(self):
        return engine_release.read_verified(self.fixture.root, self.fixture.engines, self.staged,
                                            TAG, SOURCE, exact=True)

    def test_stage_states_the_empty_roster_and_the_catalog_lists_nothing(self):
        with patch.object(engine_release, "resolve", return_value=Source("commit", SOURCE)):
            self.assertEqual(engine_release.stage(self.fixture.root, self.fixture.engines,
                                                  self.base / "absent", self.staged), [])
        self.assertEqual([path.name for path in self.staged.iterdir()], [engine_release.STAGED_ROSTER])
        verified = self.read()
        value = engine_release.catalog(TAG, SOURCE, verified, URL)
        self.assertEqual(value["engines"], [])
        engine_release.verify_catalog(engine_release.catalog_bytes(value), TAG, SOURCE, verified, URL)

    def test_absent_input_and_unreleased_archive_are_not_an_empty_roster(self):
        with self.assertRaises(EngineDataError):
            self.read()
        self.staged.mkdir()
        with self.assertRaisesRegex(EngineDataError, "roster mismatch"):
            self.read()
        self.fixture.write_roster(self.staged)
        (self.staged / archive.archive_name(EXTRA, "linux", "x86_64")).write_bytes(b"x")
        with self.assertRaisesRegex(EngineDataError, "roster mismatch"):
            self.read()

    def test_roster_of_another_commit_is_rejected(self):
        self.staged.mkdir()
        self.fixture.write_roster(self.staged, source="b" * 40)
        with self.assertRaisesRegex(EngineDataError, "staged engine roster"):
            self.read()


class ReleaseInputContract(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.fixture = Fixture(self.base)
        self.rows = engine_release.roster(self.fixture.engines)
        self.name = archive.archive_name(EXTRA, "linux", "x86_64")
        self.inputs = self.fixture.write_inputs(self.base / "release-engines")

    def read(self, directory=None, tag=TAG, source=SOURCE, exact=True):
        return engine_release.read_verified(self.fixture.root, self.fixture.engines,
                                            directory or self.inputs, tag, source, exact=exact)

    def test_exact_roster_verifies_and_builds_a_sorted_catalog(self):
        verified = self.read()
        self.assertEqual(list(verified), list(self.rows))
        value = engine_release.catalog(TAG, SOURCE, verified, URL)
        self.assertEqual(set(value), {"schema_version", "tag", "source", "engines"})
        self.assertEqual((value["schema_version"], value["tag"], value["source"]), (1, TAG, SOURCE))
        keys = [(e["provenance"]["id"], e["provenance"]["os"], e["provenance"]["arch"])
                for e in value["engines"]]
        self.assertEqual(keys, sorted(keys))
        for entry in value["engines"]:
            self.assertEqual(set(entry), {"descriptor", "provenance", "url", "sha256", "size_bytes"})
            name = archive.archive_name(*keys[value["engines"].index(entry)])
            data = (self.inputs / name).read_bytes()
            self.assertEqual(entry["url"], f"{URL}/download/{TAG}/{name}")
            self.assertEqual((entry["sha256"], entry["size_bytes"]), (archive.sha256(data), len(data)))
            self.assertEqual(entry["descriptor"]["id"], entry["provenance"]["id"])
            engine = self.fixture.engines[entry["descriptor"]["id"]]
            registered = engine.descriptor_bytes(self.fixture.root)
            self.assertEqual(entry["descriptor"], json.loads(registered))
            self.assertEqual(entry["provenance"]["source_kind"], "commit")
            self.assertEqual(entry["provenance"]["release_version"], TAG[1:])
        data = engine_release.catalog_bytes(value)
        engine_release.verify_catalog(data, TAG, SOURCE, verified, URL)

    def test_missing_extra_and_unregistered_inputs_are_rejected(self):
        cases = {
            "missing archive": lambda: (self.inputs / self.name).unlink(),
            "missing roster": lambda: (self.inputs / engine_release.STAGED_ROSTER).unlink(),
            "missing sidecar": lambda: (self.inputs / (self.name + ".sha256")).unlink(),
            "unregistered archive": lambda: (self.inputs / "skippy-engine-other-linux-x86_64.tar.gz")
            .write_bytes(b"x"),
            "non-release example": lambda: (self.inputs / archive.archive_name(
                next(e.id for e in self.fixture.engines.values() if not e.release), "linux", "x86_64"))
            .write_bytes(b"x"),
            "receipt": lambda: (self.inputs / "provenance.json").write_bytes(b"{}"),
            "weights": lambda: (self.inputs / "model.ninfer").write_bytes(b"weights"),
            "directory": lambda: (self.inputs / "nested").mkdir(),
        }
        for label, mutate in cases.items():
            with self.subTest(label):
                self.setUp()
                mutate()
                with self.assertRaisesRegex(EngineDataError, "roster mismatch|not a regular file"):
                    self.read()

    def test_tampered_foreign_and_cross_wired_archives_are_rejected(self):
        engine, target = self.rows[self.name]
        other = next(name for name in self.rows if name != self.name)
        cases = {
            "tampered bytes": self.fixture.package(engine, target)[:-8] + b"\0" * 8,
            "foreign source": self.fixture.package(engine, target, source="b" * 40),
            "local tree receipt": self.fixture.package(engine, target, source_kind="tree"),
            "other release version": self.fixture.package(engine, target, release_version="0.80.0"),
            "other recipe": self.fixture.package(engine, target, recipe_sha256="0" * 64),
            "wrong machine": self.fixture.package(engine, target, executable=elf(183)),
            "foreign licence": self.fixture.package(engine, target, licence=b"Other licence\n"),
            "cross-wired": (self.inputs / other).read_bytes(),
        }
        for label, data in cases.items():
            with self.subTest(label):
                self.setUp()
                (self.inputs / self.name).write_bytes(data)
                (self.inputs / (self.name + ".sha256")).write_bytes(sidecar(self.inputs / self.name, data))
                with self.assertRaises(EngineDataError):
                    self.read()

    def test_sidecar_must_match_bytes(self):
        (self.inputs / (self.name + ".sha256")).write_bytes(b"0" * 64 + f"  {self.name}\n".encode())
        with self.assertRaisesRegex(EngineDataError, "checksum sidecar"):
            self.read()

    def test_tag_and_source_must_match_the_release(self):
        with self.assertRaisesRegex(EngineDataError, "release tag"):
            self.read(tag="v0.82.0")
        with self.assertRaises(EngineDataError):
            self.read(source="b" * 40)
        with self.assertRaisesRegex(EngineDataError, "40-character"):
            self.read(source="HEAD")

    def test_validation_never_executes_or_extracts(self):
        with patch("subprocess.run", side_effect=AssertionError("executed")), \
                patch("subprocess.Popen", side_effect=AssertionError("executed")), \
                patch("tarfile.TarFile.extractall", side_effect=AssertionError("extracted")):
            self.read()

    def test_catalog_rejects_changes(self):
        verified = self.read()
        value = engine_release.catalog(TAG, SOURCE, verified, URL)
        mutations = {
            "sha": lambda v: v["engines"][0].update(sha256="0" * 64),
            "size": lambda v: v["engines"][0].update(size_bytes=1),
            "url": lambda v: v["engines"][0].update(url="https://example.invalid/e.tar.gz"),
            "tag": lambda v: v.update(tag="v0.82.0"),
            "source": lambda v: v.update(source="b" * 40),
            "missing": lambda v: v["engines"].pop(),
            "order": lambda v: v["engines"].reverse(),
            "schema": lambda v: v.update(schema_version=2),
        }
        for label, mutate in mutations.items():
            with self.subTest(label):
                changed = json.loads(json.dumps(value))
                mutate(changed)
                with self.assertRaises(EngineDataError):
                    engine_release.verify_catalog(engine_release.catalog_bytes(changed), TAG, SOURCE,
                                                  verified, URL)


class CiReleaseIntegration(unittest.TestCase):
    """Native and engine assets are inventoried and re-verified together."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name)
        self.fixture = Fixture(self.base)
        self.release = release_script()
        self.variant, self.host_id = "linux-x86_64-cpu", "linux-x86_64"
        self.host = {"target": "x86_64-unknown-linux-gnu", "os": "linux", "arch": "x86_64"}
        runtime = {"host": self.host_id, "backend": "cpu", "validation": "package"}
        self.enterContext(chdir(self.fixture.root))
        self.enterContext(patch.object(self.release, "targets",
                                       return_value=({self.host_id: self.host}, {self.variant: runtime})))
        self.enterContext(patch.object(self.release.artifacts, "source", return_value=SOURCE))
        self.enterContext(patch.object(self.release, "github_output"))
        self.enterContext(patch.object(self.release, "validate_native_identity"))
        self.fixture.write("llama_cpp/upstream.txt", b"b" * 40)
        product = self.base / "product"
        native = product / "native-runtimes" / self.variant
        native.mkdir(parents=True)
        self.release.artifacts.write_json(native / "manifest.json", {"runtime": {
            "platform": self.host, "backend": {"kind": "cpu"},
            "release_version": TAG[1:], "skippy_abi": "0.1.87",
        }})
        self.release.artifacts.receipt(product, "product", self.host["target"], self.variant)
        self.inputs = Path("release-artifacts")
        self.release.artifacts.archive(
            product, self.inputs / f"release-product-{self.variant}" / f"skippy-{self.variant}.tar.gz")
        self.fixture.write_inputs(self.inputs / self.release.ENGINE_INPUTS)

    def test_inventory_publishes_engines_and_catalog_beside_native_products(self):
        self.release.inventory(TAG, self.inputs, SOURCE)
        output = Path("dist/release")
        index = self.release.verify(output)
        names = set(engine_release.roster(self.fixture.engines))
        self.assertEqual(set(index["assets"]), {f"skippy-{TAG}-{self.variant}.tar.gz",
                                                 self.release.CATALOG, self.release.ENGINE_CATALOG} | names)
        self.assertEqual(index["variants"], [self.variant])
        native = json.loads((output / self.release.CATALOG).read_text())
        self.assertEqual([entry["url"].rsplit("/", 1)[1] for entry in native["artifacts"]],
                         [f"skippy-{TAG}-{self.variant}.tar.gz"])
        catalog = json.loads((output / self.release.ENGINE_CATALOG).read_bytes())
        self.assertEqual({entry["url"].rsplit("/", 1)[1] for entry in catalog["engines"]}, names)

    def test_inventory_without_released_engines_publishes_an_empty_catalog(self):
        import shutil
        self.fixture.release_nothing()
        shutil.rmtree(self.inputs / self.release.ENGINE_INPUTS)
        self.fixture.write_inputs(self.inputs / self.release.ENGINE_INPUTS)
        self.release.inventory(TAG, self.inputs, SOURCE)
        index = self.release.verify(Path("dist/release"))
        self.assertEqual(set(index["assets"]), {f"skippy-{TAG}-{self.variant}.tar.gz",
                                                 self.release.CATALOG, self.release.ENGINE_CATALOG})
        catalog = json.loads((Path("dist/release") / self.release.ENGINE_CATALOG).read_bytes())
        self.assertEqual(catalog["engines"], [])

    def notes(self, text):
        body = self.base / "body.md"
        body.write_text(text)
        self.release.engine_notes(Path("dist/release"), body)
        first = body.read_text()
        self.release.engine_notes(Path("dist/release"), body)
        self.assertEqual(body.read_text(), first)
        return first

    def test_release_body_states_every_engine_once_above_the_entries(self):
        self.release.inventory(TAG, self.inputs, SOURCE)
        text = self.notes(f"Skippy source: {SOURCE}\n## What's Changed\n* fix: a\n")
        source, *lines, heading = text.split("\n\n")
        self.assertEqual(source, f"Skippy source: {SOURCE}")
        self.assertEqual(heading, "## What's Changed\n* fix: a\n")
        self.assertEqual(len(lines), len(engine_release.roster(self.fixture.engines)))
        self.assertTrue(all("device qualification pending for this build" in line for line in lines))
        self.assertTrue(any(line.startswith(f"Engine `{EXTRA}` (linux-x86_64):") for line in lines))
        with self.assertRaisesRegex(ValueError, "source line"):
            self.notes("Another body\n")

    def test_release_body_names_the_qualified_executable(self):
        self.release.inventory(TAG, self.inputs, SOURCE)
        self.fixture.write(qualification.RECORDS, json.dumps({"schema_version": 1, "qualifications": [{
            "id": EXTRA, "target": "linux-x86_64", "source": SOURCE,
            "executable_sha256": archive.sha256(elf()), "image_sha256": None, "profiles": ["default"],
            "hardware": "Fixture CPU", "date": "2026-01-02"}]}).encode())
        self.assertIn(f"Engine `{EXTRA}` (linux-x86_64): device qualified.",
                      self.notes(f"Skippy source: {SOURCE}"))

    def test_verify_rejects_changed_or_missing_engine_assets(self):
        self.release.inventory(TAG, self.inputs, SOURCE)
        output = Path("dist/release")
        name = archive.archive_name(EXTRA, "linux", "x86_64")
        engine, target = engine_release.roster(self.fixture.engines)[name]
        replacement = self.fixture.package(engine, target, executable=elf() + b"changed")
        original = (output / name).read_bytes()
        (output / name).write_bytes(replacement)
        self.release.artifacts.write_checksum(output / name)
        with self.assertRaises(ValueError):
            self.release.verify(output)
        (output / name).write_bytes(original)
        self.release.artifacts.write_checksum(output / name)
        catalog = output / self.release.ENGINE_CATALOG
        catalog.write_bytes(catalog.read_bytes().replace(b'"tag"', b'"tag" ', 1))
        with self.assertRaises(ValueError):
            self.release.verify(output)

    def test_inventory_rejects_a_missing_engine_input(self):
        (self.inputs / self.release.ENGINE_INPUTS / archive.archive_name(EXTRA, "linux", "x86_64")).unlink()
        with self.assertRaisesRegex(EngineDataError, "roster mismatch"):
            self.release.inventory(TAG, self.inputs, SOURCE)
        self.assertFalse(Path("dist/release").exists())

    def test_inventory_rejects_missing_engine_artifact_directory(self):
        import shutil
        shutil.rmtree(self.inputs / self.release.ENGINE_INPUTS)
        with self.assertRaises(EngineDataError):
            self.release.inventory(TAG, self.inputs, SOURCE)


if __name__ == "__main__":
    unittest.main()
