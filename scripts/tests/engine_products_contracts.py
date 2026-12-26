#!/usr/bin/env python3
"""Offline contracts for host engine products: Cargo feature sets, device images and ordering."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_products as products  # noqa: E402
from lib import engine_recipes as recipes  # noqa: E402

TARGET = "linux-x86_64"
PIN = "b" * 64
IMAGE_ENV, IMAGE_SHA_ENV = "FIXTURE_IMAGE", "FIXTURE_IMAGE_SHA256"


def setUpModule():
    image = recipes.DeviceImage(producer=("fixture-producer",), output="target/device.image", inputs=(),
                                path_env=IMAGE_ENV, sha_env=IMAGE_SHA_ENV, toolchain=None)
    unittest.enterModuleContext(mock.patch.dict(recipes.RECIPES, {"fixture-image": image}))


class Entry:
    def __init__(self, ident, package, features=(), image=None, targets=(TARGET,), recipe="cargo"):
        self.id, self.package, self.features = ident, package, tuple(features)
        self.image_sha256, self.targets, self.recipe = image, tuple(targets), recipe


def registry(*entries):
    return {entry.id: entry for entry in entries}


CPU = registry(Entry("table", "skippy-engine-table"),
               Entry("mac-only", "skippy-engine-mac", targets=("macos-aarch64",)))
EXTRA = registry(*CPU.values(), Entry("synthetic", "synthetic-engine", ["fast-path", "extra"]),
                 Entry("synthetic-plain", "synthetic-engine"))
GPU = registry(Entry("gpu-a", "gpu-engine", ["cuda"], PIN, recipe="fixture-image"),
               Entry("gpu-b", "gpu-engine", ["cuda", "probe"], PIN, recipe="fixture-image"))


class Recorder:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail

    def run(self, argv, **kwargs):
        self.calls.append(("run", list(argv), dict(kwargs.get("overrides") or {})))
        if self.fail and self.fail in argv:
            raise subprocess.CalledProcessError(101, argv)

    def produce(self, _root, engine):
        self.calls.append(("produce", engine.id))
        return b"image", {IMAGE_ENV: "/scratch/device.image", IMAGE_SHA_ENV: engine.image_sha256}

    def build(self, _root, engine, target):
        self.calls.append(("build", engine.id, target))
        return Path(f"/dist/{engine.id}")

    def stage(self, _root, _engines, _built, output):
        self.calls.append(("stage", str(output)))
        return ["staged"]


class FeatureSetContract(unittest.TestCase):
    def test_cpu_only_host_tests_sdk_and_its_engine_without_images(self):
        commands = [argv for _p, _f, argv in products.cargo_commands(CPU, TARGET, {})]
        self.assertEqual(commands, [
            ["cargo", "test", "--locked", "-p", "skippy-engine", "--no-default-features"],
            ["cargo", "test", "--locked", "-p", "skippy-engine-table", "--no-default-features"],
            ["cargo", "clippy", "--locked", "--all-targets", "-p", "skippy-engine",
             "--no-default-features", "--", "-D", "warnings"],
            ["cargo", "clippy", "--locked", "--all-targets", "-p", "skippy-engine-table",
             "--no-default-features", "--", "-D", "warnings"],
        ])
        recorder = Recorder()
        self.assertEqual(products.images(Path("/r"), CPU, TARGET, {}, recorder.produce), {})
        self.assertEqual(recorder.calls, [])

    def test_extra_registered_engine_gets_its_exact_feature_set_separately(self):
        sets = products.feature_sets(EXTRA, TARGET)
        self.assertEqual(sets, [("skippy-engine", ()), ("skippy-engine-table", ()),
                                ("synthetic-engine", ("fast-path", "extra")),
                                ("synthetic-engine", ())])
        commands = [argv for _p, _f, argv in products.cargo_commands(EXTRA, TARGET, {})]
        self.assertIn(["cargo", "test", "--locked", "-p", "synthetic-engine", "--no-default-features",
                       "--features", "fast-path,extra"], commands)
        self.assertIn(["cargo", "clippy", "--locked", "--all-targets", "-p", "synthetic-engine",
                       "--no-default-features", "--features", "fast-path,extra", "--", "-D",
                       "warnings"], commands)
        self.assertFalse(any("skippy-engine-mac" in argv for argv in commands))

    def test_offline_cargo_is_preserved(self):
        for _p, _f, argv in products.cargo_commands(CPU, TARGET, {"CARGO_NET_OFFLINE": "true"}):
            self.assertEqual(argv[2:4], ["--locked", "--offline"])


class ImageContract(unittest.TestCase):
    def test_image_is_produced_once_per_recipe_and_pin(self):
        recorder = Recorder()
        result = products.images(Path("/r"), GPU, TARGET, {}, recorder.produce)
        self.assertEqual(recorder.calls, [("produce", "gpu-a")])
        self.assertEqual(set(result), {"gpu-a", "gpu-b"})

    def test_clean_ci_rejects_supplied_pair(self):
        for environ in ({IMAGE_ENV: "/device.image", "CI": "true"}, {IMAGE_SHA_ENV: PIN, "CI": "true"},
                        {IMAGE_ENV: "/device.image", IMAGE_SHA_ENV: PIN, "CI": "true"}):
            with self.assertRaisesRegex(ValueError, "just engine-build"):
                products.images(Path("/r"), GPU, TARGET, environ, Recorder().produce)

    def test_local_supplied_pair_is_verified_by_the_producer_not_discarded(self):
        recorder = Recorder()
        environ = {IMAGE_ENV: "/device.image", IMAGE_SHA_ENV: PIN}
        products.images(Path("/r"), GPU, TARGET, environ, recorder.produce)
        self.assertEqual(recorder.calls, [("produce", "gpu-a")])

    def test_supplied_pair_without_an_image_engine_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "embeds that device image"):
            products.images(Path("/r"), CPU, TARGET, {IMAGE_ENV: "/device.image", IMAGE_SHA_ENV: PIN},
                            Recorder().produce)


class OrderingContract(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_products(self, engines, recorder, environ=None):
        environ = {} if environ is None else environ
        return products.products(self.root, engines, TARGET, "out", environ, recorder.run,
                                 recorder.produce, recorder.build, recorder.stage)

    def test_builds_then_tests_then_lints_then_stages(self):
        recorder = Recorder()
        self.assertEqual(self.run_products(EXTRA, recorder), ["staged"])
        kinds = [call[0] if call[0] != "run" else call[1][1] for call in recorder.calls]
        self.assertEqual(kinds, ["build"] * 3 + ["test"] * 4 + ["clippy"] * 4 + ["stage"])
        self.assertNotIn(("build", "mac-only", TARGET), recorder.calls)

    def test_image_engines_build_and_test_with_their_image_only(self):
        recorder, environ = Recorder(), {}
        self.run_products(GPU, recorder, environ)
        self.assertNotIn(IMAGE_ENV, environ)
        runs = [call for call in recorder.calls if call[0] == "run" and call[1][0] == "cargo"]
        for _kind, argv, overrides in runs:
            self.assertEqual(IMAGE_ENV in overrides, "gpu-engine" in argv)

    def test_failure_stops_before_later_commands_and_staging(self):
        recorder = Recorder(fail="test")
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_products(CPU, recorder)
        self.assertEqual(recorder.calls[-1][1][:2], ["cargo", "test"])
        self.assertFalse(any(call[0] == "stage" for call in recorder.calls))


if __name__ == "__main__":
    unittest.main()
