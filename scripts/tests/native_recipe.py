"""Offline regressions for scripts/check-native-recipe.py."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native_recipe_check = load_module("check_native_recipe", "scripts/check-native-recipe.py")


class NativeRecipeContracts(unittest.TestCase):
    def make_checkout(self, files: dict[str, str]) -> Path:
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        root = Path(sandbox.name)
        for rel, content in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return root

    def test_repository_native_recipe_is_clean(self):
        self.assertEqual(native_recipe_check.check_native_recipe(ROOT), 0)

    def test_native_recipe_check_fails_on_drift(self):
        root = self.make_checkout({
            "llama_cpp/upstream.txt": "deadbeef\n",
            "llama_cpp/patches/0001-demo.patch": "diff\n",
            "llama_cpp/patches/model_support/series": "",
            "llama_cpp/patches/generated/series": "",
            "crates/skippy-api/src/native-recipe.json": json.dumps({
                "llama_upstream_sha": "deadbeef",
                "patch_queue_sha256": "0" * 64,
            }),
        })
        self.assertEqual(native_recipe_check.check_native_recipe(root), 1)


if __name__ == "__main__":
    unittest.main()
