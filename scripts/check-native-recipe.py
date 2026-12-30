#!/usr/bin/env python3
"""Fail when crates/skippy-api/src/native-recipe.json drifts from the patch queue."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from lib.native_recipe import compute_native_recipe  # noqa: E402


def check_native_recipe(checkout: Path) -> int:
    recipe_path = checkout / "crates/skippy-api/src/native-recipe.json"
    expected = compute_native_recipe(checkout)
    actual = json.loads(recipe_path.read_text(encoding="utf-8"))
    if actual != expected:
        print(
            "crates/skippy-api/src/native-recipe.json is out of date with "
            "llama_cpp/upstream.txt and llama_cpp/patches/:\n"
            f"  actual:   {actual}\n"
            f"  expected: {expected}\n"
            "Refresh with: python3 -c \"from pathlib import Path; "
            "from scripts.lib.native_recipe import write_native_recipe; "
            "write_native_recipe(Path('.'))\"",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(check_native_recipe(ROOT))
