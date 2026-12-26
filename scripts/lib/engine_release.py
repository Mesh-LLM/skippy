"""Release roster, CI staging and data-only release verification of engine packages.

Release validation never executes a packaged program and never derives the source
from the working tree: GitHub downloads land as untracked files beside the checkout.
"""

import json
import shutil
import stat
from pathlib import Path

from .engine_archive import MAX_ARCHIVE_BYTES, TARGETS, archive_name, read_package, require_identity
from .engine_build import (
    MAX_SIDECAR_BYTES, expected_identity, license_bytes, read_regular, sidecar, verify_file,
)
from .engine_descriptor import EngineDataError, strict_json
from .engine_source import GIT_OBJECT, Source, resolve

CATALOG = "engines.json"
# Staged beside the archives. It keeps the CI artifact nonempty when no engine
# is released, so an empty roster is stated and a missing producer still fails.
STAGED_ROSTER = "roster.json"
MAX_ROSTER_BYTES = 256 * 1024
MAX_CATALOG_BYTES = 4 * 1024 * 1024
# Targets the hosted engine_products job builds. A release entry for any other
# target would have no producer, so the roster rejects it.
CI_TARGETS = ("linux-x86_64",)


def roster(engines):
    """`{archive name: (engine, target)}` for every release entry, in name order."""
    rows = {}
    for engine in engines.values():
        if not engine.release:
            continue
        for target in engine.targets:
            if target not in CI_TARGETS:
                raise EngineDataError(f"{engine.id} is released for {target}, which CI does not build")
            name = archive_name(engine.id, *TARGETS[target])
            if name in rows:
                raise EngineDataError(f"duplicate engine release asset {name}")
            rows[name] = (engine, target)
    return dict(sorted(rows.items()))


def asset_names(engines):
    return set(roster(engines))


def staged_roster_bytes(source, digests):
    """The staged statement of which archives this commit releases, possibly none."""
    value = {"schema_version": 1, "source": source, "archives": dict(sorted(digests.items()))}
    return (json.dumps(value, indent=2) + "\n").encode("ascii")


def _exact_listing(directory, names):
    """Require exactly the roster, `names` and their sidecars, all regular non-symlink files."""
    expected = {STAGED_ROSTER} | set(names) | {name + ".sha256" for name in names}
    try:
        entries = list(Path(directory).iterdir())
    except OSError as error:
        raise EngineDataError(f"cannot list engine release inputs {directory}: {error.strerror}") from None
    for entry in entries:
        if not stat.S_ISREG(entry.lstat().st_mode):
            raise EngineDataError(f"engine release input is not a regular file: {entry.name}")
    actual = {entry.name for entry in entries}
    if actual != expected:
        missing, extra = sorted(expected - actual), sorted(actual - expected)
        raise EngineDataError(f"engine release roster mismatch: missing {missing}, unexpected {extra}")


def verify_package(root, engine, target, name, data, checksum, tag, source):
    """Data-only check of one release archive against the registry and release source."""
    if checksum != sidecar(Path(name), data):
        raise EngineDataError(f"checksum sidecar does not match {name}")
    package = read_package(data)
    if package.descriptor["id"] != engine.id or (
            package.provenance["os"], package.provenance["arch"]) != TARGETS[target]:
        raise EngineDataError(f"{name} does not carry {engine.id} for {target}")
    if package.members["engine.json"] != engine.descriptor_bytes(root):
        raise EngineDataError(f"{name}: engine.json differs from the registered descriptor")
    if package.members["LICENSE"] != license_bytes(root, engine):
        raise EngineDataError(f"{name}: LICENSE differs from the release source")
    identity = expected_identity(root, engine, Source("commit", source), target)
    if identity["release_version"] != tag[1:]:
        raise EngineDataError("workspace version differs from the release tag")
    require_identity(package, identity)
    return package


def read_verified(root, engines, directory, tag, source, *, exact):
    """`{name: (package, bytes)}` for the release roster read from `directory`."""
    if type(source) is not str or not GIT_OBJECT.fullmatch(source):
        raise EngineDataError("release source must be a 40-character commit")
    rows = roster(engines)
    if exact:
        _exact_listing(directory, rows)
    verified = {}
    for name, (engine, target) in rows.items():
        path = Path(directory) / name
        data = read_regular(path, MAX_ARCHIVE_BYTES, "engine archive")
        checksum = read_regular(path.with_name(name + ".sha256"), MAX_SIDECAR_BYTES, "archive checksum")
        package = verify_package(root, engine, target, name, data, checksum, tag, source)
        verified[name] = (package, data)
    if exact:
        digests = {name: package.archive_sha256 for name, (package, _) in verified.items()}
        staged = read_regular(Path(directory) / STAGED_ROSTER, MAX_ROSTER_BYTES, "staged engine roster")
        if staged != staged_roster_bytes(source, digests):
            raise EngineDataError("staged engine roster does not match the release archives and source")
    return verified


def catalog(tag, source, verified, releases_url):
    """The release engine catalog, independent of the native runtime catalog."""
    entries = [{
        "descriptor": package.descriptor, "provenance": package.provenance,
        "url": f"{releases_url}/download/{tag}/{name}", "sha256": package.archive_sha256,
        "size_bytes": len(data),
    } for name, (package, data) in verified.items()]
    entries.sort(key=lambda entry: (entry["provenance"]["id"], entry["provenance"]["os"],
                                    entry["provenance"]["arch"]))
    return {"schema_version": 1, "tag": tag, "source": source, "engines": entries}


def catalog_bytes(value):
    return (json.dumps(value, indent=2) + "\n").encode("ascii")


def verify_catalog(data, tag, source, verified, releases_url):
    """Catalog bytes must equal the canonical catalog of the verified archives."""
    if type(data) is not bytes:
        raise EngineDataError("engine catalog must be bytes")
    strict_json(data, MAX_CATALOG_BYTES)
    if data != catalog_bytes(catalog(tag, source, verified, releases_url)):
        raise EngineDataError("engine catalog does not match the release engine archives")


def verify_release(root, engines, directory, tag, source, releases_url):
    """Re-verify prepared or downloaded engine assets and their catalog without executing them."""
    verified = read_verified(root, engines, directory, tag, source, exact=False)
    data = read_regular(Path(directory) / CATALOG, MAX_CATALOG_BYTES, "engine catalog")
    verify_catalog(data, tag, source, verified, releases_url)
    return verified


def stage(root, engines, built, output):
    """Copy the exact release roster, which may be empty, into an empty upload directory."""
    root = Path(root).resolve()
    output = Path(output)
    if output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise EngineDataError(f"engine release output must be an empty directory: {output}")
    rows = roster(engines)
    source = resolve(root)
    output.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name in rows:
        path = Path(built) / name
        digests[name] = verify_file(root, engines, path).archive_sha256
        for file in (path, path.with_name(name + ".sha256")):
            shutil.copyfile(file, output / file.name, follow_symlinks=False)
    (output / STAGED_ROSTER).write_bytes(staged_roster_bytes(source.id, digests))
    _exact_listing(output, rows)
    for name in rows:
        verify_file(root, engines, output / name)
    return sorted(rows)
