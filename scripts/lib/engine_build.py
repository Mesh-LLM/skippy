"""Build, describe and package a registered engine from a verified source."""

import json
import os
import re
import stat
import tempfile
from pathlib import Path

from .ci_process import command
from .engine_archive import (
    MAX_ARCHIVE_BYTES, MAX_EXECUTABLE_BYTES, MAX_LICENSE_BYTES, TARGETS, archive_bytes,
    archive_name, executable_matches, provenance_bytes, read_package, require_identity, sha256,
    validate_provenance,
)
from .engine_descriptor import MAX_DESCRIPTOR_BYTES, EngineDataError
from .engine_paths import RUSTFLAGS_ENV, build_directories, refuse_build_paths, remap_flags
from .engine_recipes import RECIPES
from .engine_registry import recipe_sha256
from .engine_source import resolve
from .release_version import workspace_version

OUTPUT = Path("dist/engines")
LINKER_PROBE_ENV = "SKIPPY_LINKER_PROBE_CACHE_DIR"
MAX_IMAGE_BYTES = 256 * 1024 * 1024
MAX_SIDECAR_BYTES = 512
BUILD_TIMEOUT = 6 * 3600
DESCRIBE_TIMEOUT = 60
# Between the source license and an engine's notice in the archived LICENSE.
NOTICE_SEPARATOR = b"\n" + b"=" * 72 + b"\n\n"
RECEIPT = re.compile(rb"([0-9a-f]{64}) ([0-9a-f]{64})\n")


def supplied_image(engine):
    """An image supplied through the recipe's environment pair, or None."""
    image = RECIPES[engine.recipe]
    path, digest = os.environ.get(image.path_env), os.environ.get(image.sha_env)
    if path is None and digest is None:
        return None
    if not path or not digest or not Path(path).is_absolute():
        raise ValueError(f"{image.path_env} (absolute) and {image.sha_env} must be supplied together")
    if digest != engine.image_sha256:
        raise ValueError(f"{image.sha_env} does not match the registered image for {engine.id}")
    return Path(path)


def read_regular(path, limit, what):
    """Bytes of a regular, non-symlink file no larger than `limit`."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{what} is not a regular file: {path}")
        if info.st_size > limit:
            raise ValueError(f"{what} exceeds {limit} bytes: {path}")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as error:
        raise ValueError(f"cannot read {what} {path}: {error.strerror}") from None
    if len(data) > limit:
        raise ValueError(f"{what} exceeds {limit} bytes: {path}")
    return data


def verified_image(path, engine):
    """Image bytes whose digest and producer receipt match the registry pin."""
    data = read_regular(path, MAX_IMAGE_BYTES, "device image")
    if sha256(data) != engine.image_sha256:
        raise ValueError(f"device image {path} does not match the registered digest")
    receipt = read_regular(path.with_name(path.name + ".receipt"), 130, "device image receipt")
    match = RECEIPT.fullmatch(receipt)
    if not match or match[1].decode() != engine.image_sha256:
        raise ValueError(f"device image receipt for {path} does not name the registered digest")
    return data


def produce_image(root, engine, *, overrides=None):
    """Use a supplied verified image, otherwise run the recipe's offline producer."""
    image = RECIPES[engine.recipe]
    path = supplied_image(engine)
    if path is None:
        image.toolchain.check(command)
        command(list(image.producer), timeout=BUILD_TIMEOUT, overrides=overrides, cwd=root)
        path = root / image.output
    data = verified_image(path, engine)
    return data, {image.path_env: str(path), image.sha_env: engine.image_sha256}


def cargo_args(engine, target):
    # macOS: strip the debug map at the final link so LC_UUID and the ad-hoc
    # signature do not depend on the build directory.
    subcommand = "rustc" if target == "macos-aarch64" else "build"
    args = ["cargo", subcommand, "--locked", "--release", "-p", engine.package, "--bin", engine.bin,
            "--message-format=json-render-diagnostics", "--no-default-features"]
    if engine.features:
        args += ["--features", ",".join(engine.features)]
    if target == "macos-aarch64":
        args += ["--", "-C", "link-arg=-Wl,-S"]
    return args


def cargo_environment(root, source, overrides, environ=os.environ):
    """Cargo overrides; tree builds keep linker probes under the excluded target/."""
    result = dict(overrides)
    if source.kind == "tree" and not environ.get(LINKER_PROBE_ENV):
        result[LINKER_PROBE_ENV] = str(Path(root) / "target" / "engine-linker-probes")
    return result


def select_executable(stdout, root, engine):
    """The single compiler-artifact executable for the exact package and bin."""
    manifest = (root / engine.manifest).resolve()
    found = []
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError("cargo emitted malformed JSON messages") from None
        target = message.get("target") or {}
        if (message.get("reason") == "compiler-artifact" and target.get("name") == engine.bin
                and target.get("kind") == ["bin"]
                and Path(message.get("manifest_path", "")).resolve() == manifest):
            found.append(message.get("executable"))
    if len(found) != 1 or not found[0]:
        raise ValueError(f"cargo reported {len(found)} executables for {engine.package}/{engine.bin}")
    return Path(found[0])


def read_executable(path, operating_system, arch):
    data = read_regular(path, MAX_EXECUTABLE_BYTES, "engine executable")
    if not executable_matches(data, operating_system, arch):
        raise ValueError(f"engine executable is not a {operating_system}-{arch} program: {path}")
    return data


def describe(path):
    """Run `--describe` on the locally built executable with a minimal environment."""
    with tempfile.TemporaryDirectory(prefix="skippy-engine-describe-") as scratch:
        env = {"PATH": "/usr/bin:/bin", "HOME": scratch, "LC_ALL": "C"}
        return command([str(path), "--describe"], timeout=DESCRIBE_TIMEOUT, overrides=env,
                       inherit_env=False, cwd=scratch, capture_stdout=True, raw=True,
                       limit=MAX_DESCRIPTOR_BYTES)


def license_bytes(root, engine):
    """The archived `LICENSE`: the source license, then the engine's third-party notice."""
    parts = []
    for name in ("LICENSE", engine.notice):
        if name is None:
            continue
        data = read_regular(Path(root) / name, MAX_LICENSE_BYTES, name)
        if not data.strip():
            raise ValueError(f"{name} is empty")
        parts.append(data)
    return NOTICE_SEPARATOR.join(parts)


def output_directory(root, output):
    """Create the output directory, refusing symlinks anywhere below the source root."""
    directory = Path(output) if output is not None else root / OUTPUT
    if not directory.is_absolute():
        directory = root / directory
    current = root if directory.is_relative_to(root) else Path(directory.anchor)
    for part in directory.relative_to(current).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"engine output path contains a symlink: {current}")
        current.mkdir(exist_ok=True)
        if not current.is_dir():
            raise ValueError(f"engine output path is not a directory: {current}")
    return directory


def write_atomic(path, data):
    if path.is_symlink():
        raise ValueError(f"refusing to replace symlink {path}")
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def sidecar(path, data):
    """The `write_checksum` sidecar line for archive bytes `data` named `path`."""
    return f"{sha256(data)}  {path.name}\n".encode("utf-8")


def expected_identity(root, engine, source, target):
    operating_system, arch = TARGETS[target]
    return {
        "id": engine.id, "release_version": workspace_version(root), "source_kind": source.kind,
        "source": source.id, "os": operating_system, "arch": arch,
        "recipe_sha256": recipe_sha256(root, engine, target), "image_sha256": engine.image_sha256,
    }


def build(root, engine, target, source_tree=None, output=None):
    """Build `engine` for the host `target` and write its archive and checksum sidecar."""
    root = Path(root).resolve()
    if target not in engine.targets:
        raise EngineDataError(f"{engine.id} is not registered for {target}")
    source = resolve(root, source_tree)
    identity = expected_identity(root, engine, source, target)
    descriptor = engine.descriptor_bytes(root)
    probes = cargo_environment(root, source, {})
    image, overrides = (produce_image(root, engine, overrides=probes) if engine.image_sha256
                        else (None, {}))
    directories = build_directories(root)
    overrides = {**overrides, **probes, RUSTFLAGS_ENV: remap_flags(directories)}
    stdout = command(cargo_args(engine, target), timeout=BUILD_TIMEOUT, overrides=overrides, cwd=root,
                     capture_stdout=True)
    path = select_executable(stdout, root, engine)
    executable = read_executable(path, identity["os"], identity["arch"])
    refuse_build_paths(executable, directories)
    # Cargo may report a fresh artifact built from an earlier image; require the bytes.
    if image is not None and image not in executable:
        raise ValueError(f"{engine.id} executable does not embed the registered device image")
    if describe(path) != descriptor:
        raise EngineDataError(f"{engine.id} --describe output differs from {engine.descriptor}")
    if read_executable(path, identity["os"], identity["arch"]) != executable:
        raise ValueError("engine executable changed while it was described")
    licence = license_bytes(root, engine)
    provenance = validate_provenance({
        "schema_version": 1, **identity, "executable_sha256": sha256(executable),
        "descriptor_sha256": sha256(descriptor), "license_sha256": sha256(licence),
    })
    data = archive_bytes({"engine.json": descriptor, "provenance.json": provenance_bytes(provenance),
                          "engine": executable, "LICENSE": licence})
    read_package(data)
    # The source must still be the one recorded in provenance after the build.
    if resolve(root, source_tree) != source:
        raise ValueError("source changed during the engine build")
    if expected_identity(root, engine, source, target) != identity:
        raise ValueError("engine recipe inputs changed during the build")
    directory = output_directory(root, output)
    destination = directory / archive_name(engine.id, identity["os"], identity["arch"])
    checksum = destination.with_name(destination.name + ".sha256")
    write_atomic(destination, data)
    write_atomic(checksum, sidecar(destination, data))
    verify_file(root, {engine.id: engine}, destination, source_tree)
    return destination


def verify_file(root, engines, path, source_tree=None):
    """Data-only check of an archive and sidecar against the registry and current source."""
    root = Path(root).resolve()
    path = Path(path)
    data = read_regular(path, MAX_ARCHIVE_BYTES, "engine archive")
    checksum = read_regular(path.with_name(path.name + ".sha256"), MAX_SIDECAR_BYTES,
                            "archive checksum")
    if checksum != sidecar(path, data):
        raise EngineDataError(f"checksum sidecar does not match {path.name}")
    package = read_package(data)
    engine = engines.get(package.descriptor["id"])
    if engine is None:
        raise EngineDataError("archive engine is not registered")
    provenance = package.provenance
    target = engine.archive_target(provenance["os"], provenance["arch"])
    if path.name != archive_name(engine.id, provenance["os"], provenance["arch"]):
        raise EngineDataError("archive name does not match its contents")
    if package.members["engine.json"] != engine.descriptor_bytes(root):
        raise EngineDataError("engine.json differs from the registered descriptor")
    if package.members["LICENSE"] != license_bytes(root, engine):
        raise EngineDataError("LICENSE differs from the source license and notice")
    require_identity(package, expected_identity(root, engine, resolve(root, source_tree), target))
    return package
