"""Offline contracts for build recipes: toolchains, device images and embedded paths."""

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_archive as archive  # noqa: E402
from lib import engine_build, engine_paths  # noqa: E402
from lib import engine_products as products  # noqa: E402
from lib import engine_recipes as recipes  # noqa: E402
from lib import engine_registry as registry  # noqa: E402
from lib.engine_descriptor import EngineDataError  # noqa: E402
from lib.engine_source import tree_id  # noqa: E402
from lib.upgrade_source import ALLOWED  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TARGET = "linux-x86_64"
CHANNEL = "nightly-2000-01-01"
IMAGE = b"synthetic code object for one accelerator\n"
IMAGE_SHA = archive.sha256(IMAGE)
ELF = (b"\x7fELF\x02\x01\x01" + bytes(9) + (3).to_bytes(2, "little") + (62).to_bytes(2, "little")
       + bytes(44)).hex()

PRODUCER = f"""#!{sys.executable}
import hashlib, os, pathlib
image = pathlib.Path("source.txt").read_bytes()
output = pathlib.Path("target/fixture/device.hsaco")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(image)
digest = hashlib.sha256(image).hexdigest()
pathlib.Path(str(output) + ".receipt").write_text(digest + " " + "d" * 64 + "\\n")
"""

# Links the image and a dependency's source path, as rustc does for panic locations.
CARGO = f"""#!{sys.executable}
import json, os, pathlib, sys
root = pathlib.Path.cwd()
flags = [flag.removeprefix("--remap-path-prefix=").rsplit("=", 1)
         for flag in os.environ["CARGO_ENCODED_RUSTFLAGS"].split(chr(31))]
location = os.environ["CARGO_HOME"] + "/registry/src/index/dependency-1.0.0/src/lib.rs"
if not (root / "keep-build-paths").exists():
    for prefix, name in flags:
        if location.startswith(prefix + "/"):
            location = name + location[len(prefix):]
            break
image = pathlib.Path(os.environ["FIXTURE_HSACO"]).read_bytes()
path = root / "target/release/fixture-engine"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(bytes.fromhex("{ELF}") + image + location.encode())
print(json.dumps({{"reason": "compiler-artifact", "target": {{"name": "fixture-engine", "kind": ["bin"]}},
                  "manifest_path": str(root / "crates/fixture-engine/Cargo.toml"),
                  "executable": str(path)}}))
"""


class Toolchain:
    """A toolchain that is not managed by rustup."""

    def __init__(self):
        self.checks = 0

    def check(self, _run):
        self.checks += 1


class ToolchainContract(unittest.TestCase):
    def setUp(self):
        self.toolchain = recipes.RustToolchain(CHANNEL, ("rust-src", "llvm-bitcode-linker", "llvm-tools"))

    def check(self, *installed):
        with_run = mock.Mock(return_value="\n".join(installed) + "\n")
        self.toolchain.check(with_run)
        return with_run

    def test_complete_toolchain_passes_without_installing(self):
        run = self.check("rustc-aarch64-apple-darwin", "rust-src",
                         "llvm-bitcode-linker-aarch64-apple-darwin", "llvm-tools-aarch64-apple-darwin")
        self.assertEqual(run.call_args.args[0][:3], ["rustup", "component", "list"])
        self.assertEqual(run.call_args.kwargs["overrides"], {"RUSTUP_AUTO_INSTALL": "0"})

    def test_every_missing_component_is_named_with_advice(self):
        with self.assertRaisesRegex(ValueError, "lacks llvm-bitcode-linker, llvm-tools; run: just engine-toolchains"):
            self.check("rust-src", "rustc-x86_64-unknown-linux-gnu")
        with self.assertRaisesRegex(ValueError, "lacks llvm-tools;"):
            self.check("rust-src", "llvm-bitcode-linker-x86_64-unknown-linux-gnu")

    def test_absent_toolchain_and_absent_rustup_are_reported_with_advice(self):
        for error in (subprocess.CalledProcessError(1, ["rustup"]), FileNotFoundError("rustup")):
            with self.subTest(error), self.assertRaisesRegex(
                    ValueError, f"{CHANNEL} is not installed; run: just engine-toolchains"):
                self.toolchain.check(mock.Mock(side_effect=error))

    def test_install_selects_every_component_once_per_toolchain(self):
        image = mock.Mock(toolchain=self.toolchain)
        run = mock.Mock()
        with mock.patch.dict(recipes.RECIPES, {"one": image, "two": image}):
            recipes.install_toolchains({"a": mock.Mock(recipe="one"), "b": mock.Mock(recipe="two"),
                                        "c": mock.Mock(recipe="cargo")}, run)
        run.assert_called_once_with([
            "rustup", "toolchain", "install", CHANNEL, "--profile", "minimal", "--component", "rust-src",
            "--component", "llvm-bitcode-linker", "--component", "llvm-tools"])

    def test_nvptx_recipe_pins_the_channel_and_linker_components_its_producer_uses(self):
        image = recipes.RECIPES["ninfer-ptx"]
        producer = (ROOT / "scripts/specialize-ptx.sh").read_text()
        self.assertEqual(re.findall(r"^toolchain=(\S+)$", producer, re.M), [image.toolchain.channel])
        self.assertLessEqual({"rust-src", "llvm-bitcode-linker", "llvm-tools"},
                             set(image.toolchain.components))
        self.assertIn(image.toolchain.channel, image.prepare[0])

    def test_shared_modules_name_no_device_format(self):
        names = [f"scripts/lib/{path.name}" for path in (ROOT / "scripts/lib").glob("engine_*.py")
                 if path.name != "engine_recipes.py"]
        self.assertIn("scripts/lib/engine_build.py", names)
        for name in ("scripts/engine.py", "ci/engines.just", *names):
            with self.subTest(name):
                self.assertNotRegex((ROOT / name).read_text(), re.compile(r"ptx|ninfer|nightly-", re.I))


class DeviceImageRecipe(unittest.TestCase):
    """A second accelerator recipe runs its own producer through to a verified archive."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.base = Path(scratch.name).resolve()
        self.root, bin_directory = self.base / "source", self.base / "bin"
        self.toolchain = Toolchain()
        image = recipes.DeviceImage(
            producer=(str(bin_directory / "produce-hsaco"),), output="target/fixture/device.hsaco",
            inputs=("source.txt",), path_env="FIXTURE_HSACO", sha_env="FIXTURE_HSACO_SHA256",
            toolchain=self.toolchain)
        self.enterContext(mock.patch.dict(recipes.RECIPES, {"fixture-hsaco": image}))
        for name, text in (("produce-hsaco", PRODUCER), ("cargo", CARGO)):
            self.write(bin_directory / name, text.encode())
            (bin_directory / name).chmod(0o755)
        environ = {name: value for name, value in os.environ.items() if "RUSTFLAGS" not in name}
        self.enterContext(mock.patch.dict(os.environ, {
            **environ, "PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}",
            "CARGO_HOME": str(self.base / "cargo home")}, clear=True))
        self.write_source()

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def write_source(self):
        reference = next(entry for entry in json.loads((ROOT / registry.REGISTRY).read_bytes())["engines"]
                         if entry["image_sha256"] is None)
        descriptor = json.loads((ROOT / reference["descriptor"]).read_bytes())
        descriptor.update(id="fixture-engine", hardware={
            "backend": "rocm", "device_name": "Fixture Accelerator", "architecture": "gfx0000",
            "min_memory_bytes": 1})
        self.descriptor = json.dumps(descriptor, separators=(",", ":")).encode() + b"\n"
        self.registration = {
            "id": "fixture-engine", "package": "fixture-engine", "bin": "fixture-engine", "features": [],
            "recipe": "fixture-hsaco", "descriptor": "crates/fixture-engine/descriptor.json",
            "image_sha256": IMAGE_SHA, "notice": None, "targets": [TARGET], "release": False}
        self.write(self.root / "crates/fixture-engine/descriptor.json", self.descriptor)
        for relative in registry.RECIPE_INPUTS:
            self.write(self.root / relative, f"synthetic {relative}\n".encode())
        self.write(self.root / "Cargo.toml", b'[workspace.package]\nversion = "0.1.0"\n')
        self.write(self.root / "crates/fixture-engine/Cargo.toml", b'[package]\nname = "fixture-engine"\n')
        self.write(self.root / "source.txt", IMAGE)

    def build(self, **changes):
        self.write(self.root / registry.REGISTRY, json.dumps(
            {"schema_version": 1, "engines": [{**self.registration, **changes}]}).encode())
        self.engines = registry.load(self.root)
        self.tree = tree_id(self.root)
        with mock.patch.object(engine_build, "describe", return_value=self.descriptor):
            return engine_build.build(self.root, self.engines["fixture-engine"], TARGET, self.tree)

    def test_image_is_produced_verified_and_packaged(self):
        path = self.build()
        package = engine_build.verify_file(self.root, self.engines, path, self.tree)
        self.assertEqual(package.provenance["image_sha256"], IMAGE_SHA)
        self.assertEqual(package.descriptor["hardware"]["backend"], "rocm")
        self.assertIn(IMAGE, (self.root / "target/release/fixture-engine").read_bytes())
        self.assertEqual(self.toolchain.checks, 1)

    def test_notice_is_packaged_after_the_license_and_verified(self):
        notice = b"Fixture project, used under its own license\n"
        path = "crates/fixture-engine/NOTICE"
        self.write(self.root / path, notice)
        archive = self.build(notice=path)
        package = engine_build.verify_file(self.root, self.engines, archive, self.tree)
        self.assertEqual(package.members["LICENSE"],
                         b"synthetic LICENSE\n" + engine_build.NOTICE_SEPARATOR + notice)
        engine = self.engines["fixture-engine"]
        recipe = registry.recipe_sha256(self.root, engine, TARGET)
        self.write(self.root / path, b"Another credit\n")
        self.assertNotEqual(registry.recipe_sha256(self.root, engine, TARGET), recipe)
        with self.assertRaisesRegex(EngineDataError, "source license and notice"):
            engine_build.verify_file(self.root, self.engines, archive, tree_id(self.root))
        self.write(self.root / path, b" \n")
        with self.assertRaisesRegex(ValueError, "NOTICE is empty"):
            engine_build.license_bytes(self.root, engine)

    def test_wrong_image_digest_stops_before_the_worker_build(self):
        with self.assertRaisesRegex(ValueError, "does not match the registered digest"):
            self.build(image_sha256="0" * 64)
        self.assertFalse((self.root / "target/release").exists())
        self.assertFalse((self.root / "dist").exists())

    def test_image_is_supplied_through_the_names_of_its_own_recipe(self):
        supplied = self.base / "supplied.hsaco"
        self.write(supplied, IMAGE)
        self.write(self.base / "supplied.hsaco.receipt", f"{IMAGE_SHA} {'d' * 64}\n".encode())
        with mock.patch.dict(os.environ, {"FIXTURE_HSACO": str(supplied), "FIXTURE_HSACO_SHA256": IMAGE_SHA}):
            self.build()
            with self.assertRaisesRegex(ValueError, "FIXTURE_HSACO/FIXTURE_HSACO_SHA256"):
                products.images(self.root, self.engines, TARGET, {**os.environ, "CI": "true"})
        self.assertFalse((self.root / "target/fixture").exists())
        self.assertEqual(self.toolchain.checks, 0)

    def test_incomplete_toolchain_stops_before_the_producer(self):
        with mock.patch.object(self.toolchain, "check", side_effect=ValueError("lacks device-linker")), \
                self.assertRaisesRegex(ValueError, "lacks device-linker"):
            self.build()
        self.assertFalse((self.root / "target/fixture").exists())

    def test_recipe_requires_a_pin_and_binds_its_own_inputs(self):
        with self.assertRaises(EngineDataError):
            self.build(image_sha256=None)
        self.build()
        engine = self.engines["fixture-engine"]
        before = registry.recipe_sha256(self.root, engine, TARGET)
        (self.root / "source.txt").write_bytes(b"changed")
        self.assertNotEqual(registry.recipe_sha256(self.root, engine, TARGET), before)

    def test_archive_does_not_depend_on_the_cargo_home(self):
        first = self.build().read_bytes()
        with mock.patch.dict(os.environ, {"CARGO_HOME": str(self.base / "elsewhere/cargo")}):
            self.assertEqual(self.build().read_bytes(), first)
        self.assertNotIn(os.fsencode(self.base), (self.root / "target/release/fixture-engine").read_bytes())

    def test_executable_that_keeps_a_build_path_is_not_packaged(self):
        self.write(self.root / "keep-build-paths", b"")
        with self.assertRaisesRegex(ValueError, "embeds the build path .*cargo home"):
            self.build()
        self.assertFalse((self.root / "dist").exists())


def local_crates(package):
    """Directories of `package` and its local dependencies, whatever feature or target selects them."""
    shared = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"].get("dependencies", {})
    pending, found = [ROOT / "crates" / package], set()
    while pending:
        crate = Path(os.path.normpath(pending.pop()))
        if crate in found:
            continue
        found.add(crate)
        manifest = tomllib.loads((crate / "Cargo.toml").read_text(encoding="utf-8"))
        for table in (manifest, *manifest.get("target", {}).values()):
            for kind in ("dependencies", "build-dependencies", "dev-dependencies"):
                for name, value in table.get(kind, {}).items():
                    base = crate
                    if isinstance(value, dict) and value.get("workspace"):
                        base, value = ROOT, shared[name]
                    if isinstance(value, dict) and "path" in value:
                        pending.append(base / value["path"])
    return {crate.relative_to(ROOT).as_posix() for crate in found}


def engine_sources():
    """Repository paths every registered engine is built, tested and packaged from."""
    engines = registry.load(ROOT)
    sources = {registry.REGISTRY, *registry.RECIPE_INPUTS, *local_crates(products.SDK)}
    for engine in engines.values():
        sources |= local_crates(engine.package) | {engine.descriptor, engine.manifest}
        sources |= {engine.notice} if engine.notice else set()
        sources |= set(recipes.RECIPES[engine.recipe].inputs) if recipes.RECIPES[engine.recipe] else set()
    return sources


def shared_paths(allowed, sources):
    return sorted((path, source) for path in allowed for source in sources
                  if path == source or path.startswith(source + "/") or source.startswith(path + "/"))


class UpgradeCandidateContract(unittest.TestCase):
    """CI builds no engine for an upgrade candidate, so a candidate must not be able to change one."""

    def test_no_engine_is_built_from_a_path_a_candidate_may_change(self):
        self.assertEqual(shared_paths(ALLOWED, engine_sources()), [])

    def test_no_engine_crate_names_a_path_a_candidate_may_change(self):
        names = [path.removeprefix("crates/") for path in ALLOWED]
        for crate in sorted(source for source in engine_sources() if (ROOT / source / "Cargo.toml").is_file()):
            for path in (ROOT / crate).rglob("*"):
                if path.suffix in (".rs", ".toml", ".json") and "target" not in path.relative_to(ROOT).parts:
                    text = path.read_text(encoding="utf-8")
                    self.assertEqual([name for name in names if name in text], [], path.relative_to(ROOT))

    def test_engine_sources_cover_optional_and_indirect_crates(self):
        sources = engine_sources()
        for path in ("Cargo.lock", "crates/skippy-engine/src/lib.rs", "crates/skippy-specialize/kernels",
                     "crates/skippy-hardware-profile/src/lib.rs", "tools/process-supervision/src",
                     "scripts/specialize-ptx.sh", "crates", "tools"):
            with self.subTest(path=path):
                self.assertNotEqual(shared_paths((path,), sources), [])


class BuildPathContract(unittest.TestCase):
    def test_checkout_cargo_home_and_target_get_neutral_names(self):
        root = Path("/build/checkout")
        self.assertEqual(engine_paths.build_directories(root, {"HOME": "/users/builder"}), {
            root: "/skippy", Path("/users/builder/.cargo"): "/cargo", root / "target": "/skippy-target"})
        self.assertEqual(engine_paths.build_directories(
            root, {"HOME": "/users/builder", "CARGO_HOME": "/cache/cargo", "CARGO_TARGET_DIR": "/big/target"}),
            {root: "/skippy", Path("/cache/cargo"): "/cargo", Path("/big/target"): "/skippy-target"})

    def test_symbolic_link_spellings_share_one_name(self):
        with tempfile.TemporaryDirectory() as scratch:
            real = Path(scratch).resolve() / "real"
            real.mkdir()
            link = real.with_name("link")
            link.symlink_to(real)
            named = engine_paths.build_directories(real, {"HOME": "/h", "CARGO_HOME": str(link)})
        self.assertEqual({named[link], named[real]}, {"/cargo", "/skippy"})

    def test_nested_directories_are_remapped_last(self):
        root = Path("/build/checkout")
        flags = engine_paths.remap_flags({root / ".cache/cargo": "/cargo", root: "/skippy"})
        self.assertEqual(flags.split("\x1f"), ["--remap-path-prefix=/build/checkout=/skippy",
                                               "--remap-path-prefix=/build/checkout/.cache/cargo=/cargo"])

    def test_only_directories_of_this_build_are_refused(self):
        directories = {Path("/build/checkout"): "/skippy", Path("/src"): "/cargo"}
        engine_paths.refuse_build_paths(b"/cargo/registry/src/a.rs /build/checkout-2/a.rs", directories)
        with self.assertRaisesRegex(ValueError, "/build/checkout"):
            engine_paths.refuse_build_paths(b"\0/build/checkout/src/lib.rs\0", directories)


if __name__ == "__main__":
    unittest.main()
