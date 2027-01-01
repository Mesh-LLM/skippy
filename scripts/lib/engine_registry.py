"""Typed, validated engine package registry (`ci/engines.json`)."""

import hashlib
import json
import platform
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .engine_archive import TARGETS
from .engine_descriptor import SHA256, EngineDataError, engine_id, parse_descriptor, strict_json
from .engine_recipes import RECIPES

REGISTRY = "ci/engines.json"
MAX_REGISTRY_BYTES = 256 * 1024
ENTRY_KEYS = (
    "id", "package", "bin", "features", "recipe", "descriptor", "image_sha256", "notice",
    "targets", "release",
)
CARGO_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
FEATURE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Files hashed into every recipe digest, relative to the verified source root.
RECIPE_INPUTS = (
    "Cargo.lock", "Cargo.toml", "Justfile", "rust-toolchain.toml", ".cargo/config.toml",
    "LICENSE", "ci/engines.just", "scripts/cargo-linker", "scripts/cargo-linker-linux-x86_64",
    "scripts/cargo-linker-linux-aarch64", "scripts/lib/lld.sh", "scripts/engine.py",
    "scripts/lib/engine_archive.py", "scripts/lib/engine_build.py",
    "scripts/lib/engine_descriptor.py", "scripts/lib/engine_paths.py",
    "scripts/lib/engine_recipes.py", "scripts/lib/engine_registry.py",
    "scripts/lib/engine_source.py",
)


@dataclass(frozen=True)
class Engine:
    id: str
    package: str
    bin: str
    features: tuple
    recipe: str
    descriptor: str
    image_sha256: str | None
    notice: str | None
    targets: tuple
    release: bool
    registration: dict

    @property
    def manifest(self):
        return f"crates/{self.package}/Cargo.toml"

    def descriptor_bytes(self, root):
        return (Path(root) / self.descriptor).read_bytes()

    def archive_target(self, operating_system, arch):
        for target in self.targets:
            if TARGETS[target] == (operating_system, arch):
                return target
        raise EngineDataError(f"{self.id} is not registered for {operating_system}-{arch}")


def relative_file(value, root):
    if type(value) is not str or not value or "\\" in value or ":" in value:
        raise EngineDataError("invalid registry path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise EngineDataError(f"registry path must be a plain relative path: {value}")
    candidate = Path(root) / path
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        raise EngineDataError(f"registry path does not exist: {value}") from None
    if not resolved.is_relative_to(Path(root).resolve()) or not resolved.is_file():
        raise EngineDataError(f"registry path is not a source file: {value}")
    return value


def _names(value, pattern, what, low):
    if (type(value) is not list or len(value) < low
            or any(type(item) is not str or not pattern.fullmatch(item) for item in value)
            or len(set(value)) != len(value)):
        raise EngineDataError(f"{what} must be a list of unique valid names")
    return tuple(value)


def parse_entry(value, root):
    if type(value) is not dict or set(value) != set(ENTRY_KEYS):
        raise EngineDataError(f"registry entry fields must be exactly {list(ENTRY_KEYS)}")
    ident = engine_id(value["id"])
    for key in ("package", "bin"):
        if type(value[key]) is not str or not CARGO_NAME.fullmatch(value[key]):
            raise EngineDataError(f"{ident}: invalid Cargo {key}")
    features = _names(value["features"], FEATURE, f"{ident}: features", 0)
    recipe = value["recipe"]
    if type(recipe) is not str or recipe not in RECIPES:
        raise EngineDataError(f"{ident}: unknown recipe")
    targets = value["targets"]
    if (type(targets) is not list or not targets
            or any(type(item) is not str or item not in TARGETS for item in targets)
            or len(set(targets)) != len(targets)):
        raise EngineDataError(f"{ident}: targets must be unique known targets")
    if type(value["release"]) is not bool:
        raise EngineDataError(f"{ident}: release must be a boolean")
    descriptor_path = relative_file(value["descriptor"], root)
    descriptor = parse_descriptor((Path(root) / descriptor_path).read_bytes())
    if descriptor["id"] != ident:
        raise EngineDataError(f"{ident}: descriptor declares a different engine ID")
    image = value["image_sha256"]
    if image is not None and (type(image) is not str or not SHA256.fullmatch(image)):
        raise EngineDataError(f"{ident}: image_sha256 must be null or a SHA-256")
    if RECIPES[recipe] is not None and image is None:
        raise EngineDataError(f"{ident}: recipe requires a pinned image_sha256")
    if RECIPES[recipe] is None and image is not None:
        raise EngineDataError(f"{ident}: recipe embeds no device image")
    if descriptor["hardware"]["backend"] == "cpu" and image is not None:
        raise EngineDataError(f"{ident}: a CPU engine cannot declare image_sha256")
    notice = value["notice"]
    if notice is not None:
        relative_file(notice, root)
    return Engine(ident, value["package"], value["bin"], features, recipe, descriptor_path,
                  image, notice, tuple(targets), value["release"], value)


def load(root):
    """Load and validate the registry against descriptors in `root`."""
    root = Path(root)
    try:
        raw = (root / REGISTRY).read_bytes()
    except OSError:
        raise EngineDataError(f"cannot read {REGISTRY}") from None
    data = strict_json(raw, MAX_REGISTRY_BYTES)
    if type(data) is not dict or set(data) != {"schema_version", "engines"}:
        raise EngineDataError("registry must contain exactly schema_version and engines")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise EngineDataError("registry schema_version must be 1")
    if type(data["engines"]) is not list or not data["engines"]:
        raise EngineDataError("registry must list at least one engine")
    engines = [parse_entry(entry, root) for entry in data["engines"]]
    ids = [engine.id for engine in engines]
    if len(set(ids)) != len(ids):
        raise EngineDataError("registry engine IDs must be unique")
    binaries = [(engine.package, engine.bin, engine.features) for engine in engines]
    if len(set(binaries)) != len(binaries):
        raise EngineDataError("registry entries must not share a Cargo package, bin and features")
    return {engine.id: engine for engine in engines}


def check_cargo(root, engines):
    """Statically confirm each package manifest path, bin and features."""
    for engine in engines.values():
        relative_file(engine.manifest, root)
        manifest = tomllib.loads((Path(root) / engine.manifest).read_text(encoding="utf-8"))
        if manifest.get("package", {}).get("name") != engine.package:
            raise EngineDataError(f"{engine.id}: {engine.manifest} is not package {engine.package}")
        bins = [entry.get("name") for entry in manifest.get("bin", [])]
        if engine.bin not in bins:
            raise EngineDataError(f"{engine.id}: {engine.package} declares no bin {engine.bin}")
        missing = set(engine.features) - set(manifest.get("features", {}))
        if missing:
            raise EngineDataError(f"{engine.id}: unknown features {sorted(missing)}")


def host_target():
    system = {"Linux": "linux", "Darwin": "macos"}.get(platform.system())
    arch = {"x86_64": "x86_64", "amd64": "x86_64", "arm64": "aarch64",
            "aarch64": "aarch64"}.get(platform.machine().lower())
    for name, value in TARGETS.items():
        if value == (system, arch):
            return name
    raise EngineDataError(f"no engine target for {platform.system()} {platform.machine()}")


def recipe_sha256(root, engine, target):
    """Digest of the canonical registration, target and fixed build/packaging inputs."""
    root = Path(root)
    registration = json.dumps(engine.registration, sort_keys=True, separators=(",", ":"))
    lines = [f"registration {registration}\n", f"target {target}\n"]
    inputs = set(RECIPE_INPUTS) | {engine.descriptor, engine.manifest}
    if engine.notice is not None:
        inputs.add(engine.notice)
    if RECIPES[engine.recipe] is not None:
        inputs |= set(RECIPES[engine.recipe].inputs)
    for relative in sorted(inputs):
        data = (root / relative_file(relative, root)).read_bytes()
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {relative}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
