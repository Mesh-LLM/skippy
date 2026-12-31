"""Create a private engine crate from the CPU table example and register it."""

import copy
import json
import os
import shutil
import stat
import tempfile
import tomllib
from pathlib import Path

from . import engine_registry as registry
from .engine_descriptor import EngineDataError, engine_id, parse_descriptor, strict_json

REFERENCE_ID = "table-example-cpu"
REFERENCE_PACKAGE = "skippy-engine-table"
REFERENCE_LIB = "skippy_engine_table"
PREFIX = "skippy-engine-"
GUIDE = "docs/design/SKIPPY_ENGINE_AUTHORING.md"
# The reference crate's own modules and model fixture, copied byte for byte.
COPIED = (
    "src/lib.rs", "src/backend.rs", "src/backend/tests.rs", "src/request.rs", "src/table.rs",
    "fixtures/english.sktbl",
)
LOCK = "ci/.engines.lock"

MAIN_RS = """\
use std::process::ExitCode;

use {lib}::TableAdapter;

fn main() -> ExitCode {{
    match TableAdapter::new() {{
        Ok(adapter) => skippy_engine::run(adapter),
        Err(error) => {{
            skippy_engine::log_diagnostic(format_args!("{{}}: {{error}}", env!("CARGO_PKG_NAME")));
            ExitCode::FAILURE
        }}
    }}
}}
"""

DESCRIBE_RS = """\
//! Runs the built engine binary with `--describe`.

use std::process::Command;

const DESCRIPTOR: &[u8] = include_bytes!("../fixtures/descriptor.json");

#[test]
fn describe_prints_the_fixture_descriptor() {
    let output = Command::new(env!(concat!("CARGO_BIN_EXE_", env!("CARGO_PKG_NAME"))))
        .arg("--describe")
        .env_clear()
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, DESCRIPTOR);
    assert!(output.stderr.is_empty());
}
"""

README = """\
# {package}

A private Skippy engine starter registered as `{ident}`. It is a copy of the
CPU table example in `crates/{reference}` and serves the same `table-example`
lookup table. It is not an inference engine and makes no hardware claim. Its
registry entry keeps `release` set to false.

Because the model digest and priority match `{reference_id}`, both engines
rank equally for that model. When both are installed, select one with
`--engine {ident}`.

To support a real model, give the descriptor its own format ID and magic
bytes, then replace the reader in `src/table.rs` and the request handling in
`src/request.rs`. Point the descriptor at your model's weights digest and
hardware. Replace `fixtures/english.sktbl` with your own fixture, and rewrite
the unit tests in `src/` and `tests/describe.rs` around it.

`{guide}` walks through each step in detail.
"""


def starter_names(ident):
    """Validate an engine ID and return its Cargo package and library names."""
    engine_id(ident)
    package = PREFIX + ident
    if not registry.CARGO_NAME.fullmatch(package):
        limit = 64 - len(PREFIX)
        raise EngineDataError(f"engine ID {ident} is too long for {PREFIX}<id>; use at most "
                              f"{limit} characters")
    return package, package.replace("-", "_")


def _plain(root, relative, kind):
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise EngineDataError(f"{relative} must not be a symbolic link")
    try:
        mode = path.lstat().st_mode
    except OSError:
        raise EngineDataError(f"missing input {relative}") from None
    if not kind(mode):
        raise EngineDataError(f"{relative} has the wrong file type")
    return path


def _read(root, relative):
    return _plain(root, relative, stat.S_ISREG).read_bytes()


def _compact(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _descriptor(raw, ident):
    value = parse_descriptor(raw)
    if _compact(value) != raw:
        raise EngineDataError(f"{REFERENCE_ID} descriptor is not compact --describe output")
    value["id"] = ident
    return _compact(value)


def _manifest(raw, ident, package, lib):
    try:
        text = raw.decode("utf-8")
        original = tomllib.loads(text)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise EngineDataError(f"{REFERENCE_PACKAGE} manifest is not valid UTF-8 TOML") from None
    if (original.get("package", {}).get("name") != REFERENCE_PACKAGE
            or original.get("lib") != {"name": REFERENCE_LIB, "path": "src/lib.rs"}
            or original.get("bin") != [{"name": REFERENCE_PACKAGE, "path": "src/main.rs"}]):
        raise EngineDataError(f"{REFERENCE_PACKAGE} manifest targets are not the expected layout")
    edits = {
        ("[package]", "name"): package,
        ("[package]", "description"): f"Private Skippy engine starter {ident}, copied from "
                                      "the CPU table example",
        ("[lib]", "name"): lib,
        ("[[bin]]", "name"): package,
    }
    section, done, lines = None, set(), []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped
        key = stripped.partition("=")[0].strip()
        if "=" in stripped and (section, key) in edits:
            if (section, key) in done:
                raise EngineDataError(f"{REFERENCE_PACKAGE} manifest repeats {section} {key}")
            done.add((section, key))
            line = f"{key} = {json.dumps(edits[section, key])}\n"
        lines.append(line)
    result = "".join(lines)
    expected = copy.deepcopy(original)
    expected["package"].update(name=package, description=edits["[package]", "description"])
    expected["lib"]["name"] = lib
    expected["bin"][0]["name"] = package
    if done != set(edits) or tomllib.loads(result) != expected:
        raise EngineDataError(f"cannot derive a manifest from {REFERENCE_PACKAGE}")
    return result.encode("utf-8")


def _claimed_names(root):
    names = set()
    for crate in sorted((root / "crates").iterdir()):
        manifest = crate / "Cargo.toml"
        if crate.is_symlink() or not crate.is_dir() or not os.path.lexists(manifest):
            continue
        relative = f"crates/{crate.name}/Cargo.toml"
        try:
            if not stat.S_ISREG(manifest.lstat().st_mode):
                raise EngineDataError(f"{relative} is not a regular file")
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            raise EngineDataError(f"cannot read {relative}") from None
        if type(data.get("package")) is not dict:
            continue
        package = data["package"].get("name")
        lib = data.get("lib") if type(data.get("lib")) is dict else {}
        bins = data.get("bin") if type(data.get("bin")) is list else []
        names.add(package)
        names.add(lib.get("name") or str(package or "").replace("-", "_"))
        names.update(entry.get("name") for entry in bins if type(entry) is dict)
    return {name for name in names if type(name) is str and name}


def _check_free(root, engines, ident, package, lib):
    if ident in engines:
        raise EngineDataError(f"engine ID {ident} is already registered")
    if any(package in (engine.package, engine.bin) for engine in engines.values()):
        raise EngineDataError(f"{package} is already registered")
    if os.path.lexists(root / "crates" / package):
        raise EngineDataError(f"crates/{package} already exists")
    taken = _claimed_names(root) & {package, lib}
    if taken:
        raise EngineDataError(f"Cargo names already in use: {sorted(taken)}")


def _starter_files(root, reference, ident, package, lib):
    source = f"crates/{REFERENCE_PACKAGE}"
    _plain(root, source, stat.S_ISDIR)
    files = {relative: _read(root, f"{source}/{relative}") for relative in COPIED}
    files["Cargo.toml"] = _manifest(_read(root, reference.manifest), ident, package, lib)
    files["fixtures/descriptor.json"] = _descriptor(_read(root, reference.descriptor), ident)
    files["src/main.rs"] = MAIN_RS.format(lib=lib).encode("utf-8")
    files["tests/describe.rs"] = DESCRIBE_RS.encode("utf-8")
    files["README.md"] = README.format(package=package, ident=ident, reference=REFERENCE_PACKAGE,
                                       reference_id=REFERENCE_ID, guide=GUIDE).encode("utf-8")
    return files


def _registry_bytes(raw, entry):
    """Append `entry` after the last record, matching the file's own layout."""
    expected = strict_json(raw, registry.MAX_REGISTRY_BYTES)
    text = raw.decode("utf-8")
    body = text.rstrip()
    array = body[:-1].rstrip() if body.endswith("}") else ""
    head = array[:-1].rstrip() if array.endswith("]") else ""
    if not head.endswith("}"):
        raise EngineDataError(f"{registry.REGISTRY} does not end with the engines list")
    newline = "\r\n" if "\r\n" in text else "\n"
    line_start = head.rfind("\n") + 1
    record = head[line_start:-1]
    indent = record[:len(record) - len(record.lstrip(" \t"))]
    if line_start == 0:
        block = "," + json.dumps(entry, separators=(",", ":"))
    elif record.strip():
        block = "," + newline + indent + json.dumps(entry, separators=(", ", ": "))
    else:
        field = indent + "  "
        fields = [f"{field}{json.dumps(key)}: {json.dumps(value)}" for key, value in entry.items()]
        block = ("," + newline + indent + "{" + newline + ("," + newline).join(fields)
                 + newline + indent + "}")
    result = (head + block + text[len(head):]).encode("utf-8")
    expected["engines"].append(entry)
    if strict_json(result, registry.MAX_REGISTRY_BYTES) != expected:
        raise EngineDataError(f"cannot append to {registry.REGISTRY}")
    return result


def _validate(root, engines, registry_raw, staged, package):
    """Load the would-be registry and manifests through the shared validators."""
    with tempfile.TemporaryDirectory(prefix="engine-new-") as scratch:
        scratch = Path(scratch)
        files = {registry.REGISTRY: registry_raw}
        for engine in engines.values():
            for relative in (engine.descriptor, engine.manifest, engine.notice):
                if relative is not None:
                    files[relative] = _read(root, relative)
        for relative in ("Cargo.toml", "fixtures/descriptor.json"):
            files[f"crates/{package}/{relative}"] = (staged / relative).read_bytes()
        for relative, data in files.items():
            (scratch / relative).parent.mkdir(parents=True, exist_ok=True)
            (scratch / relative).write_bytes(data)
        result = registry.load(scratch)
        registry.check_cargo(scratch, result)
        if result[package.removeprefix(PREFIX)].release:
            raise EngineDataError("a new engine starter must not be released")


def _registry_temp(root, data):
    path = root / registry.REGISTRY
    descriptor, name = tempfile.mkstemp(prefix=".engines.json.", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return temp


class _RegistryLock:
    """Exclusive `ci/.engines.lock` held while the registry is rechecked and replaced."""

    def __init__(self, root):
        self.path = root / LOCK
        self.identity = None

    def __enter__(self):
        try:
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(self.path, flags, 0o600)
        except FileExistsError:
            raise EngineDataError(
                f"{LOCK} exists: another engine-new is updating {registry.REGISTRY}. If no "
                f"engine-new is running, the lock is stale; remove {LOCK} and retry") from None
        try:
            info = os.fstat(descriptor)
            self.identity = (info.st_dev, info.st_ino)
        finally:
            os.close(descriptor)
        return self

    def __exit__(self, *_):
        try:
            info = self.path.lstat()
        except OSError:
            return
        if (info.st_dev, info.st_ino) == self.identity:
            self.path.unlink(missing_ok=True)


def _owned(target, identity, files):
    """True when `target` is still exactly the directory this run installed."""
    try:
        info = target.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
            return False
        directories = {parent.as_posix() for relative in files
                       for parent in Path(relative).parents if parent != Path(".")}
        found = set()
        for path in target.rglob("*"):
            relative = path.relative_to(target).as_posix()
            mode = path.lstat().st_mode
            if relative in files and stat.S_ISREG(mode):
                if path.read_bytes() != files[relative]:
                    return False
            elif relative not in directories or not stat.S_ISDIR(mode):
                return False
            found.add(relative)
        return found == set(files) | directories
    except OSError:
        return False


def _install(root, engines, package, files, snapshot, registry_raw):
    staging = Path(tempfile.mkdtemp(prefix=f".{package}.", dir=root / "crates"))
    staged = staging / package
    target = root / "crates" / package
    identity, temp = None, None
    try:
        staged.mkdir()
        for relative, data in files.items():
            (staged / relative).parent.mkdir(parents=True, exist_ok=True)
            (staged / relative).write_bytes(data)
        _validate(root, engines, registry_raw, staged, package)
        if os.path.lexists(target):
            raise EngineDataError(f"crates/{package} already exists")
        info = staged.lstat()
        os.rename(staged, target)
        identity = (info.st_dev, info.st_ino)
        temp = _registry_temp(root, registry_raw)
        with _RegistryLock(root):
            if _read(root, registry.REGISTRY) != snapshot:
                raise EngineDataError(f"{registry.REGISTRY} changed during generation; not replaced")
            os.replace(temp, root / registry.REGISTRY)
        temp = None
    except BaseException as error:
        if identity is not None:
            if _owned(target, identity, files):
                shutil.rmtree(target, ignore_errors=True)
            else:
                error.add_note(f"crates/{package} changed after it was created and was left in "
                               "place; inspect and remove it by hand")
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if temp is not None:
            temp.unlink(missing_ok=True)


def create(root, ident):
    """Create `crates/skippy-engine-<ident>` and register it; return the package name."""
    root = Path(root)
    package, lib = starter_names(ident)
    _plain(root, "crates", stat.S_ISDIR)
    _plain(root, "ci", stat.S_ISDIR)
    snapshot = _read(root, registry.REGISTRY)
    engines = registry.load(root)
    try:
        registry.check_cargo(root, engines)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise EngineDataError("a registered Cargo manifest is not valid UTF-8 TOML") from None
    if _read(root, registry.REGISTRY) != snapshot:
        raise EngineDataError(f"{registry.REGISTRY} changed while it was being read")
    reference = engines.get(REFERENCE_ID)
    if (reference is None or reference.package != REFERENCE_PACKAGE
            or reference.bin != REFERENCE_PACKAGE or reference.recipe != "cargo"
            or reference.features):
        raise EngineDataError(f"registry has no cargo entry {REFERENCE_ID} for {REFERENCE_PACKAGE}")
    _check_free(root, engines, ident, package, lib)
    files = _starter_files(root, reference, ident, package, lib)
    entry = {
        "id": ident, "package": package, "bin": package, "features": [], "recipe": "cargo",
        "descriptor": f"crates/{package}/fixtures/descriptor.json", "image_sha256": None,
        "notice": None, "targets": list(reference.targets), "release": False,
    }
    _install(root, engines, package, files, snapshot, _registry_bytes(snapshot, entry))
    return package


def next_steps(ident, package):
    return f"""\
Created crates/{package} and registered {ident} in {registry.REGISTRY} with release false.
It serves the table-example model with the same digest and priority as
{REFERENCE_ID}, so both rank equally for that model until its fixture and
descriptor change. Pass --engine {ident} to choose it when both are installed.

Next steps:
  just with-lld cargo check -p {package}
      adds the crate to Cargo.lock
  just with-lld cargo fmt -p {package} --check
  just with-lld cargo clippy --locked -p {package} --all-targets -- -D warnings
  just with-lld cargo test --locked -p {package}
  just engine-check
Replace the format, reader, model, fixtures and tests as described in
crates/{package}/README.md. {GUIDE} is the detailed walkthrough.
Qualify and commit the crate, Cargo.lock and {registry.REGISTRY} before packaging
with just engine-build {ident}. Release stays disabled until it is deliberately enabled."""
