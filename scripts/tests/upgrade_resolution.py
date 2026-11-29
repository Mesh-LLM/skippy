"""Offline release selection and early-exit contracts for evening upgrades."""

import importlib.util
import io
import json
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


class ExistingUpgrade(unittest.TestCase):
    def pull(self, **changes):
        return {"headRefName": "automation/llama-" + CURRENT[:12], "headRefOid": NEW,
                "baseRefName": "main", "isCrossRepository": False,
                "url": "https://github.com/Mesh-LLM/skippy/pull/123", **changes}

    def find(self, pull, pin=NEW):
        def gh(*args, **_options):
            if args[:2] == ("pr", "list"):
                return json.dumps([pull])
            self.assertEqual(args[-1],
                             f"/repos/Mesh-LLM/skippy/contents/llama_cpp/upstream.txt?ref={NEW}")
            return pin
        with patch.object(upgrade_resolution, "gh", side_effect=gh) as api:
            result = upgrade_resolution.open_upgrade(NEW)
        return result, api

    def test_repair_and_merge_commits_reuse_the_original_pr_branch(self):
        pull = self.pull()
        result, api = self.find(pull)
        self.assertEqual(result, pull["url"])
        self.assertEqual(api.call_count, 2)

    def test_a_different_upstream_pin_does_not_block_the_new_release(self):
        result, _ = self.find(self.pull(), pin=CURRENT)
        self.assertIsNone(result)

    def test_forks_and_other_branches_cannot_suppress_upgrades(self):
        for change in ({"isCrossRepository": True}, {"isCrossRepository": None},
                       {"baseRefName": "other"}, {"headRefName": "unrelated"}):
            with self.subTest(change=change):
                result, api = self.find(self.pull(**change))
                self.assertIsNone(result)
                self.assertEqual(api.call_count, 1)

    def test_malformed_automation_identity_still_fails_closed(self):
        for change in ({"headRefName": "automation/llama-not-a-hash"},
                       {"headRefOid": "main"}, {"url": "https://github.com/other/repo/pull/123"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.find(self.pull(**change))

    def test_publisher_reports_existing_repair_pr_without_pushing_or_replacing_it(self):
        spec = importlib.util.spec_from_file_location(
            "upgrade_publisher", Path(__file__).resolve().parents[1] / "upgrade-publish.py")
        publisher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(publisher)
        pull = self.pull()
        with patch.object(publisher, "open_upgrade", return_value=pull["url"]), \
             patch.object(publisher, "authenticated") as write, \
             patch("sys.stdout", io.StringIO()) as stdout:
            publisher.publish({"candidate_sha": "c" * 40, "upstream_sha": NEW})
        write.assert_not_called()
        self.assertEqual(stdout.getvalue().strip(), pull["url"])


if __name__ == "__main__":
    unittest.main()
