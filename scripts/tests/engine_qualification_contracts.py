"""Offline contracts for device qualification records and the release lines they produce."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import engine_qualification as qualification  # noqa: E402
from lib import engine_registry as registry  # noqa: E402
from lib.engine_descriptor import EngineDataError  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENGINES = {"gpu-engine": mock.Mock(targets=("linux-x86_64",))}
RECORD = {
    "id": "gpu-engine", "target": "linux-x86_64", "source": "a" * 40, "executable_sha256": "b" * 64,
    "image_sha256": "c" * 64, "profiles": ["fast", "exact"], "hardware": "Fixture GPU 1",
    "date": "2026-01-02",
}


class QualificationContract(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        (self.root / "ci").mkdir()

    def load(self, *records, **document):
        (self.root / qualification.RECORDS).write_text(json.dumps(
            {"schema_version": 1, "qualifications": list(records), **document}))
        return qualification.load(self.root, ENGINES)

    @staticmethod
    def line(records, **changes):
        provenance = {"id": "gpu-engine", "os": "linux", "arch": "x86_64",
                      "executable_sha256": "b" * 64, "image_sha256": "c" * 64, **changes}
        [line] = qualification.release_lines(records, [mock.Mock(provenance=provenance)])
        return line

    def test_committed_records_are_valid(self):
        qualification.load(ROOT, registry.load(ROOT))

    def test_records_do_not_change_a_recipe_digest(self):
        self.assertNotIn(qualification.RECORDS, registry.RECIPE_INPUTS)

    def test_rejects_invalid_records(self):
        cases = {
            "missing field": {key: value for key, value in RECORD.items() if key != "date"},
            "unknown field": {**RECORD, "note": "x"},
            "unregistered engine": {**RECORD, "id": "other-engine"},
            "unregistered target": {**RECORD, "target": "macos-aarch64"},
            "short commit": {**RECORD, "source": "a" * 12},
            "executable digest": {**RECORD, "executable_sha256": "B" * 64},
            "image digest": {**RECORD, "image_sha256": "c"},
            "no profiles": {**RECORD, "profiles": []},
            "repeated profile": {**RECORD, "profiles": ["fast", "fast"]},
            "markup in hardware": {**RECORD, "hardware": "GPU [x](https://example.invalid)"},
            "mention in hardware": {**RECORD, "hardware": "GPU @someone"},
            "impossible date": {**RECORD, "date": "2026-02-30"},
            "compact date": {**RECORD, "date": "20260102"},
            "not an object": [],
        }
        for name, record in cases.items():
            with self.subTest(name), self.assertRaises(EngineDataError):
                self.load(record)
        with self.assertRaisesRegex(EngineDataError, "more than one"):
            self.load(RECORD, RECORD)
        for document in ({"schema_version": 2}, {"extra": 1}, {"qualifications": {}}):
            with self.subTest(document), self.assertRaises(EngineDataError):
                self.load(**document)

    def test_only_the_tested_executable_is_reported_as_qualified(self):
        line = self.line(self.load(RECORD))
        self.assertEqual(line, "Engine `gpu-engine` (linux-x86_64): device qualified. This executable ran on "
                               f"Fixture GPU 1 on 2026-01-02, profiles fast, exact, source {'a' * 40}.")

    def test_other_executables_are_pending_and_state_the_device_image(self):
        records = self.load(RECORD)
        same = self.line(records, executable_sha256="d" * 64)
        self.assertIn("device qualification pending for this build", same)
        self.assertIn(f"Last qualified source {'a' * 40} on Fixture GPU 1", same)
        self.assertIn("device image is unchanged", same)
        changed = self.line(records, executable_sha256="d" * 64, image_sha256="e" * 64)
        self.assertIn("device qualification pending for this build", changed)
        self.assertIn("device image has changed", changed)
        self.assertIn("embeds no device image", self.line(records, executable_sha256="d" * 64,
                                                            image_sha256=None))

    def test_missing_record_and_missing_file_are_pending(self):
        for records in (self.load(), qualification.load(self.root / "absent", ENGINES)):
            self.assertEqual(self.line(records), "Engine `gpu-engine` (linux-x86_64): device qualification "
                                                 "pending for this build. No earlier qualification is recorded.")


if __name__ == "__main__":
    unittest.main()
