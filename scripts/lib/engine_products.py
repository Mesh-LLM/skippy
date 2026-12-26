"""Build, test, lint and stage every engine registered for this host."""

import os
from pathlib import Path

from .ci_process import command
from .engine_build import BUILD_TIMEOUT, OUTPUT, build, produce_image
from .engine_recipes import RECIPES
from .engine_release import stage

SDK = "skippy-engine"


def feature_sets(engines, target):
    """The SDK plus each unique `(package, features)` of this host's engines, in registry order."""
    sets = [(SDK, ())]
    for engine in engines.values():
        if target in engine.targets and (engine.package, engine.features) not in sets:
            sets.append((engine.package, engine.features))
    return sets


def cargo_commands(engines, target, environ=os.environ):
    """Serial `cargo test` then warning-denying all-target Clippy argv lists per feature set."""
    offline = ["--offline"] if environ.get("CARGO_NET_OFFLINE") == "true" else []
    tests, lints = [], []
    for package, features in feature_sets(engines, target):
        selection = ["-p", package, "--no-default-features"]
        if features:
            selection += ["--features", ",".join(features)]
        tests.append((package, features,
                      ["cargo", "test", "--locked", *offline, *selection]))
        lints.append((package, features,
                      ["cargo", "clippy", "--locked", *offline, "--all-targets", *selection,
                       "--", "-D", "warnings"]))
    return tests + lints


def refuse_supplied_images(pinned, target, environ):
    """Clean CI must produce every image, and a supplied one must have a user."""
    used = {engine.recipe for engine in pinned}
    for recipe, image in RECIPES.items():
        if image is None or (environ.get(image.path_env) is None
                             and environ.get(image.sha_env) is None):
            continue
        pair = f"{image.path_env}/{image.sha_env}"
        if environ.get("CI") == "true":
            raise ValueError(f"clean CI engine products refuse supplied {pair}; unset both, or "
                             "build a local image with `just engine-build ID`")
        if recipe not in used:
            raise ValueError(f"{pair} is supplied but no engine for {target} embeds that device image")


def images(root, engines, target, environ=os.environ, produce=produce_image):
    """Image overrides per image-embedding host engine, produced once per recipe and pin."""
    pinned = [engine for engine in engines.values()
              if target in engine.targets and engine.image_sha256 is not None]
    refuse_supplied_images(pinned, target, environ)
    produced, result = {}, {}
    for engine in pinned:
        key = (engine.recipe, engine.image_sha256)
        if key not in produced:
            produced[key] = produce(root, engine)[1]
        result[engine.id] = produced[key]
    return result


def products(root, engines, target, output, environ=os.environ, run=command, produce=produce_image,
             build_engine=build, stage_roster=stage):
    """Build each host engine, run its Cargo checks serially and stage the release roster."""
    root = Path(root).resolve()
    overrides = images(root, engines, target, environ, produce)
    for engine in engines.values():
        if target not in engine.targets:
            continue
        image = overrides.get(engine.id, {})
        saved = {name: environ.get(name) for name in image}
        environ.update(image)
        try:
            print(build_engine(root, engine, target))
        finally:
            for name, value in saved.items():
                if value is None:
                    environ.pop(name, None)
                else:
                    environ[name] = value
    # Tests of an image-embedding package see the image its archive embedded.
    by_set = {(engine.package, engine.features): overrides[engine.id]
              for engine in engines.values() if engine.id in overrides}
    for package, features, argv in cargo_commands(engines, target, environ):
        run(argv, timeout=BUILD_TIMEOUT, overrides=by_set.get((package, features), {}), cwd=root)
    return stage_roster(root, engines, root / OUTPUT, Path(output))
