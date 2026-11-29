"""Offline release selection and early-exit contracts for evening upgrades."""

import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lib import upgrade_resolution

SPEC = importlib.util.spec_from_file_location(
    "upgrade_source_command", Path(__file__).resolve().parents[1] / "upgrade-source.py")
SOURCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOURCE)
CURRENT = "a" * 40
NEW = "b" * 40


class Resolution(unittest.TestCase):
    def resolve(self, current=CURRENT, latest=CURRENT, force="false", upstream=None, existing=None):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pin = root / "llama_cpp/upstream.txt"
            pin.parent.mkdir()
            pin.write_text(current + "\n")
            result = root / "outputs"
            try:
                os.chdir(root)
                with patch.dict(os.environ, GITHUB_OUTPUT=str(result)), \
                     patch.object(SOURCE, "latest", return_value=latest) as release, \
                     patch.object(SOURCE, "open_upgrade", return_value=existing) as lookup, \
                     patch("sys.stdout", io.StringIO()) as stdout:
                    SOURCE.resolve(upstream, force)
                outputs = dict(line.split("=", 1) for line in result.read_text().splitlines())
                return outputs, stdout.getvalue(), release, lookup
            finally:
                os.chdir(previous)

    def test_already_latest_stops_before_any_pr_lookup(self):
        outputs, log, release, lookup = self.resolve()
        release.assert_called_once_with()
        lookup.assert_not_called()
        self.assertEqual(outputs, {"upstream_sha": CURRENT, "changed": "false", "validate": "false"})
        self.assertIn("Already pinned", log)
        self.assertIn("stopping before candidate preparation", log)

    def test_new_release_admits_existing_full_ci_and_publication_path(self):
        outputs, _, _, lookup = self.resolve(latest=NEW)
        lookup.assert_called_once_with(NEW)
        self.assertEqual(outputs, {"upstream_sha": NEW, "changed": "true", "validate": "true"})

    def test_existing_upgrade_pr_avoids_duplicate_preparation(self):
        url = "https://github.com/Mesh-LLM/skippy/pull/123"
        outputs, _, _, lookup = self.resolve(latest=NEW, existing=url)
        lookup.assert_called_once_with(NEW)
        self.assertEqual(outputs, {"existing_pr": url, "upstream_sha": NEW,
                                   "changed": "true", "validate": "false"})

    def test_explicit_manual_force_check_validates_without_publication(self):
        outputs, _, _, lookup = self.resolve(force="true")
        lookup.assert_called_once_with(CURRENT)
        self.assertEqual(outputs, {"upstream_sha": CURRENT, "changed": "false", "validate": "true"})

    def test_explicit_unchanged_sha_needs_neither_release_nor_pr_api(self):
        outputs, _, release, lookup = self.resolve(upstream=CURRENT)
        release.assert_not_called()
        lookup.assert_not_called()
        self.assertEqual(outputs["validate"], "false")

    def test_invalid_pins_fail_closed(self):
        for args in ({"current": "main"}, {"latest": "latest"}):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "complete lowercase Git"):
                self.resolve(**args)

    def test_latest_release_uses_published_time_and_peeled_immutable_tag(self):
        releases = "2026-11-28T01:00:00Z\tb12780\n2026-11-27T23:00:00Z\tb12779\n"
        for annotated in (False, True):
            with self.subTest(annotated=annotated):
                target = f"{CURRENT}\trefs/tags/b12780\n"
                if annotated:
                    target += f"{NEW}\trefs/tags/b12780^{{}}\n"
                with patch.object(upgrade_resolution, "gh", return_value=releases), \
                     patch.object(upgrade_resolution, "command", return_value=target) as remote:
                    self.assertEqual(upgrade_resolution.latest(), NEW if annotated else CURRENT)
                self.assertEqual(remote.call_args.args[0][-2:],
                                 ["refs/tags/b12780", "refs/tags/b12780^{}"])


if __name__ == "__main__":
    unittest.main()
