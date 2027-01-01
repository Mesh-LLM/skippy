"""The last device qualification of each engine, and what a release says about it.

A CPU runner builds release archives, so a build never implies a device run.
The committed record names the executable that was tested. Release assembly
compares it with the packaged executable and states the result either way.
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .engine_archive import TARGETS
from .engine_descriptor import SHA256, EngineDataError, engine_id, require_id, strict_json

RECORDS = "ci/engine-qualifications.json"
MAX_RECORDS_BYTES = 256 * 1024
KEYS = {"id", "target", "source", "executable_sha256", "image_sha256", "profiles", "hardware", "date"}
COMMIT = re.compile(r"[0-9a-f]{40}")
# Copied into release notes, so it cannot carry markup, links or mentions.
HARDWARE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 .,()+/-]{0,127}")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Qualification:
    source: str
    executable_sha256: str
    image_sha256: str | None
    profiles: tuple
    hardware: str
    date: str

    def summary(self):
        return f"{self.hardware} on {self.date}, profiles {', '.join(self.profiles)}"


def _matches(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _parse(value, engines):
    if type(value) is not dict or set(value) != KEYS:
        raise EngineDataError(f"qualification fields must be exactly {sorted(KEYS)}")
    ident = engine_id(value["id"])
    engine = engines.get(ident)
    if engine is None:
        raise EngineDataError(f"{ident}: qualification names an unregistered engine")
    if type(value["target"]) is not str or value["target"] not in engine.targets:
        raise EngineDataError(f"{ident}: qualification target is not registered")
    if not _matches(COMMIT, value["source"]):
        raise EngineDataError(f"{ident}: qualified source must be a 40-character commit")
    image = value["image_sha256"]
    if not _matches(SHA256, value["executable_sha256"]) or not (image is None or _matches(SHA256, image)):
        raise EngineDataError(f"{ident}: qualification digests must be SHA-256")
    profiles = value["profiles"]
    if type(profiles) is not list or not profiles:
        raise EngineDataError(f"{ident}: qualification must list the tested profiles")
    names = tuple(require_id(name, "profile ID") for name in profiles)
    if len(set(names)) != len(names):
        raise EngineDataError(f"{ident}: qualification repeats a profile")
    if not _matches(HARDWARE, value["hardware"]):
        raise EngineDataError(f"{ident}: qualification hardware must be a plain device name")
    try:
        valid = _matches(DATE, value["date"]) and date.fromisoformat(value["date"])
    except ValueError:
        valid = False
    if not valid:
        raise EngineDataError(f"{ident}: qualification date must be a real YYYY-MM-DD date")
    return (ident, value["target"]), Qualification(
        value["source"], value["executable_sha256"], image, names, value["hardware"], value["date"])


def load(root, engines):
    """`{(engine ID, target): Qualification}`; an absent file records nothing."""
    path = Path(root) / RECORDS
    if not path.exists():
        return {}
    data = strict_json(path.read_bytes(), MAX_RECORDS_BYTES)
    if type(data) is not dict or set(data) != {"schema_version", "qualifications"}:
        raise EngineDataError(f"{RECORDS} must contain exactly schema_version and qualifications")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise EngineDataError(f"{RECORDS} schema_version must be 1")
    if type(data["qualifications"]) is not list:
        raise EngineDataError(f"{RECORDS} qualifications must be a list")
    records = {}
    for value in data["qualifications"]:
        key, record = _parse(value, engines)
        if key in records:
            raise EngineDataError(f"{key[0]}: more than one qualification for {key[1]}")
        records[key] = record
    return records


def _status(provenance, record):
    if record is not None and record.executable_sha256 == provenance["executable_sha256"]:
        return f"device qualified. This executable ran on {record.summary()}, source {record.source}."
    pending = "device qualification pending for this build."
    if record is None:
        return f"{pending} No earlier qualification is recorded."
    if provenance["image_sha256"] is None:
        image = "This build embeds no device image."
    elif provenance["image_sha256"] == record.image_sha256:
        image = "The device image is unchanged since then."
    else:
        image = "The device image has changed since then."
    return f"{pending} Last qualified source {record.source} on {record.summary()}. {image}"


def release_lines(records, packages):
    """One release-notes line per packaged engine, in archive order."""
    lines = []
    for package in packages:
        provenance = package.provenance
        host = (provenance["os"], provenance["arch"])
        target = next(name for name, value in TARGETS.items() if value == host)
        status = _status(provenance, records.get((provenance["id"], target)))
        lines.append(f"Engine `{provenance['id']}` ({target}): {status}")
    return lines
