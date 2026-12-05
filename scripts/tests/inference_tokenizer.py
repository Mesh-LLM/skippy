"""Keep pinned tokenizer admission working when the lab cache is unavailable."""

import errno
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lib.inference_tokenizer import tokenizer, writable_cache


class TokenizerTests(unittest.TestCase):
    fixture = {"tokenizer_repo": "Fixture/Model", "tokenizer_revision": "a" * 40,
               "tokenizer_files": ["config.json", "tokenizer.json"]}

    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.root = Path(self.directory)
        self.home, self.cache = self.root / "home", self.root / "supplied"
        self.enterContext(patch.dict(os.environ, HOME=str(self.home), HF_HOME=str(self.cache),
                                     HF_HUB_CACHE=str(self.cache / "hub"), HF_XET_CACHE=str(self.cache / "xet")))

    def test_writable_supplied_cache_is_preserved(self):
        self.assertEqual(writable_cache(), {})
        for path in (self.cache, self.cache / "hub", self.cache / "xet"):
            self.assertEqual(set(path.iterdir()), set() if path != self.cache else {self.cache / "hub", self.cache / "xet"})

    def test_enodev_uses_local_cache_without_changing_the_parent_environment(self):
        mkdir = Path.mkdir
        def unavailable(path, *args, **kwargs):
            if path == self.cache / "hub":
                raise OSError(errno.ENODEV, "No such device")
            return mkdir(path, *args, **kwargs)
        with patch.object(Path, "mkdir", unavailable):
            overrides = writable_cache()
        local = self.home / ".cache/skippy/inference-tokenizers"
        self.assertEqual(overrides, {"HF_HOME": str(local), "HF_HUB_CACHE": str(local / "hub"),
                                     "HF_XET_CACHE": str(local / "xet")})
        self.assertEqual(os.environ["HF_HUB_CACHE"], str(self.cache / "hub"))

    def test_real_child_receives_exact_inputs_and_inherits_job_authentication(self):
        # A non-directory cache reproduces the unavailable filesystem without
        # requiring a mount or altering the machine's real Hub configuration.
        self.cache.write_text("unavailable cache")
        tools = self.root / "bin"
        tools.mkdir()
        cli = tools / "hf"
        cli.write_text(f"#!{sys.executable}\n" + """import os, sys
from pathlib import Path
assert os.environ['TOKENIZER_TEST_CREDENTIAL'] == 'inherited'
assert os.environ['TOKENIZER_TEST_OTHER'] == 'retained'
args = sys.argv[1:]
assert args[:5] == ['download', 'Fixture/Model', '--revision', 'a' * 40, '--quiet']
cache = Path(os.environ['HF_HUB_CACHE'])
snapshot = cache / 'snapshot'
snapshot.mkdir(parents=True)
for name in args[5:]:
    (snapshot / name).write_text('{}')
print(snapshot)
""")
        cli.chmod(0o755)
        with patch.dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"],
                        TOKENIZER_TEST_CREDENTIAL="inherited", TOKENIZER_TEST_OTHER="retained"):
            result = tokenizer(self.fixture)
        self.assertEqual(result, self.home / ".cache/skippy/inference-tokenizers/hub/snapshot")
        self.assertEqual({p.name for p in result.iterdir()}, set(self.fixture["tokenizer_files"]))

    def test_download_failures_and_missing_or_empty_assets_still_fail(self):
        original = subprocess.TimeoutExpired(["hf", "download"], 600)
        with patch("lib.inference_tokenizer.command", side_effect=original):
            with self.assertRaises(subprocess.TimeoutExpired) as raised:
                tokenizer(self.fixture)
            self.assertIs(raised.exception, original)
        snapshot = self.root / "snapshot"
        snapshot.mkdir()
        with patch("lib.inference_tokenizer.command", return_value=str(snapshot)):
            with self.assertRaises(FileNotFoundError):
                tokenizer(self.fixture)
            for name in self.fixture["tokenizer_files"]:
                (snapshot / name).touch()
            with self.assertRaisesRegex(ValueError, "empty pinned tokenizer"):
                tokenizer(self.fixture)

    def test_unpinned_revisions_and_unsafe_assets_fail_before_download(self):
        with patch("lib.inference_tokenizer.command") as download:
            for fixture in ({**self.fixture, "tokenizer_revision": "main"},
                            {**self.fixture, "tokenizer_files": ["../outside"]}):
                with self.assertRaises(ValueError):
                    tokenizer(fixture)
            download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
