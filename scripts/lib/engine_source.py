"""Source identity for engine packages: a clean Git commit or a verified Git-free tree."""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import ci_artifacts
from .ci_process import capture, command

GIT_OBJECT = re.compile(r"[0-9a-f]{40}")
# Build outputs at the source root; nothing else is excluded from a tree identity.
TREE_EXCLUDES = ("target", "dist")
REPOSITORY_OVERRIDES = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE",
)


@dataclass(frozen=True)
class Source:
    kind: str
    id: str


def untracked_inputs():
    """Untracked, unignored files other than root-level Markdown notes."""
    listing = capture(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    return sorted(name for name in listing.split("\0")
                  if name and not ("/" not in name and name.endswith(".md")))


def commit_source(root):
    """Clean HEAD of the repository whose top level is exactly `root`."""
    root = Path(root).resolve(strict=True)
    # ci_artifacts.source() and git status operate on the working directory.
    if Path.cwd().resolve() != root:
        raise ValueError("commit mode must run from the source root")
    if any(key in os.environ for key in REPOSITORY_OVERRIDES):
        raise ValueError("commit mode refuses inherited Git repository location overrides")
    try:
        top = Path(capture(["git", "rev-parse", "--show-toplevel"]).strip()).resolve(strict=True)
    except (subprocess.CalledProcessError, OSError):
        raise ValueError("commit mode requires a Git checkout; use --source-tree") from None
    if top != root:
        raise ValueError(f"source root {root} is not the Git top level; use --source-tree")
    sha = ci_artifacts.source()
    extra = untracked_inputs()
    if extra:
        raise ValueError(f"engine packaging refuses untracked source files: {extra[:10]}")
    if not GIT_OBJECT.fullmatch(sha):
        raise ValueError("source commit must be a 40-character SHA-1 object")
    return Source("commit", sha)


def _isolated_git_environment():
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    return env


def tree_id(root):
    """Git SHA-1 tree of `root`, excluding only root target/ and dist/, ignoring .gitignore."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("source tree root must be a real directory")
    root = root.resolve(strict=True)
    marker = root / ".git"
    if marker.exists() or marker.is_symlink():
        raise ValueError("--source-tree requires a Git-free source; found .git at its root")
    env = _isolated_git_environment()
    with tempfile.TemporaryDirectory(prefix="skippy-engine-tree-") as scratch:
        store = Path(scratch).resolve() / "store.git"
        if store.is_relative_to(root):
            raise ValueError("temporary Git store must be outside the source tree")
        command(["git", "init", "-q", "--bare", "--object-format=sha1", str(store)],
                overrides=env, inherit_env=False, capture_stdout=True)
        git = ["git", f"--git-dir={store}", f"--work-tree={root}", "-c", f"core.excludesFile={os.devnull}",
               "-c", "core.autocrlf=false", "-c", "core.filemode=true",
               "-c", "core.symlinks=true", "-c", "core.hooksPath=/dev/null"]
        pathspec = ["--", ".", *(f":(top,exclude){name}" for name in TREE_EXCLUDES)]
        command([*git, "add", "-f", "-A", *pathspec], overrides=env, inherit_env=False,
                cwd=root, capture_stdout=True)
        listing = command([*git, "ls-files", "-s", "-z"], overrides=env, inherit_env=False,
                          cwd=root, capture_stdout=True)
        for record in filter(None, listing.split("\0")):
            if record.startswith("160000 "):
                raise ValueError(f"source tree contains a nested repository: {record.split()[-1]}")
        tree = command([*git, "write-tree"], overrides=env, inherit_env=False, cwd=root,
                       capture_stdout=True).strip()
    if not GIT_OBJECT.fullmatch(tree):
        raise ValueError("git write-tree returned an unexpected object name")
    return tree


def tree_source(root, expected):
    if type(expected) is not str or not GIT_OBJECT.fullmatch(expected):
        raise ValueError("--source-tree must be a 40-character lowercase SHA-1 tree ID")
    try:
        actual = tree_id(root)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"cannot compute the source tree: {error}") from None
    if actual != expected:
        raise ValueError(f"source tree {actual} does not match --source-tree {expected}")
    return Source("tree", expected)


def resolve(root, source_tree=None):
    """The verified source identity; call again after building to confirm it is unchanged."""
    if source_tree is None:
        return commit_source(root)
    return tree_source(root, source_tree)
