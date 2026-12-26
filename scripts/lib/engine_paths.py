"""Keep engine executables independent of the directories they were built in.

Panic locations carry the source path of every dependency, so an executable
otherwise records the builder's Cargo home and differs between machines.
"""

import os
from pathlib import Path

RUSTFLAGS_ENV = "CARGO_ENCODED_RUSTFLAGS"
SEPARATOR = "\x1f"


def build_directories(root, environ=os.environ):
    """`{local directory: neutral name}` for each directory rustc could embed.

    The standard library already names its sources `/rustc/<commit>`.
    """
    root = Path(root)
    home = Path(environ.get("HOME") or Path.home())
    named = {
        root: "/skippy",
        root / (environ.get("CARGO_HOME") or home / ".cargo"): "/cargo",
        root / (environ.get("CARGO_TARGET_DIR") or "target"): "/skippy-target",
    }
    # Cargo may report either spelling of a path that crosses a symbolic link.
    for path, name in list(named.items()):
        named.setdefault(path.resolve(), name)
    return named


def remap_flags(directories):
    """rustc applies the last matching prefix, so nested directories come last."""
    ordered = sorted(directories.items(), key=lambda item: (len(item[0].parts), str(item[0])))
    return SEPARATOR.join(f"--remap-path-prefix={path}={name}" for path, name in ordered)


def refuse_build_paths(executable, directories):
    """Reject an executable that still names a directory of this build.

    A one-level directory such as `/src` is skipped, because it is an ordinary
    part of unrelated paths.
    """
    for path in directories:
        if len(path.parts) > 2 and os.fsencode(f"{path}{os.sep}") in executable:
            raise ValueError(f"engine executable embeds the build path {path}")
