"""Materialize one research variant in a new, detached Skippy worktree."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RECIPE = Path("crates/skippy-api/src/native-recipe.json")
BASE = "caa6b5b25bd809b2a34ccf36f85861ba1e8c45941db605c849b402b2f4caff57"


def git(root, *args):
    subprocess.run(["git", "-C", root, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("original", "calibrated"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    target = args.destination.absolute()
    if target.exists() or target.is_symlink():
        parser.error("choose a path that does not already exist")

    git(ROOT, "worktree", "add", "--detach", target, "HEAD")
    # Keep the checkout for inspection if any step fails. Never reset or clean it.
    print(f"Research worktree: {target}", flush=True)
    sys.path.insert(0, str(target / "scripts"))
    from lib.native_recipe import write_native_recipe

    write_native_recipe(target)
    if json.loads((target / RECIPE).read_text())["patch_queue_sha256"] != BASE:
        raise SystemExit("Native queue changed. Rebase and validate the research patches first.")

    kit = target / HERE.relative_to(ROOT)
    git(target, "apply", "--whitespace=error", kit / "serving.patch")
    if args.variant == "calibrated":
        git(target, "apply", "--whitespace=error", kit / "checkpoints.patch")
    queue = target / "llama_cpp/patches/model_support"
    with (queue / "series").open("a") as series:
        for index, name in enumerate(("wide", args.variant), 101):
            filename = f"{index:04d}-inkling-{name}.patch"
            with (queue / filename).open("xb") as out:
                with (kit / f"{name}.patch").open("rb") as src:
                    shutil.copyfileobj(src, out)
            print(filename, file=series)
    # The model builders moved, so the generated shard needs fresh context and hashes.
    git(target, "apply", kit / f"{args.variant}-generated.patch")
    write_native_recipe(target)
    git(target, "diff", "--check")
    print(f"Use {kit / (args.variant + '.env')} with a fresh server.")


if __name__ == "__main__":
    main()
