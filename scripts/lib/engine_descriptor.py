"""Data-only validation of Skippy engine v1 descriptors and strict JSON."""

import json
import re

MAX_DESCRIPTOR_BYTES = 64 * 1024
RESERVED_IDS = frozenset({"auto", "native"})
BACKENDS = frozenset({"cpu", "cuda", "rocm", "metal", "vulkan"})
CAPABILITIES = frozenset({
    "chat", "completion", "count", "stream", "raw_tokens", "greedy", "sampling", "stop",
})
REQUIRED_CAPABILITIES = frozenset({"chat", "completion", "count", "stream", "greedy"})
KEYS = (
    "schema_version", "protocol_version", "id", "format", "models", "hardware", "profiles",
    "default_profile", "max_context", "max_output_tokens", "capabilities", "priority",
)
U16, U32, U64 = 2**16 - 1, 2**32 - 1, 2**64 - 1

ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
MAGIC = re.compile(r"(?:[0-9a-f]{2}){4,64}")
MODEL_ID = re.compile(r"[A-Za-z0-9._:/+-]{1,256}")
WEIGHTS_ID = re.compile(r"sha256:[0-9a-f]{64}")
SHA256 = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")
REPO_WORD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,95}")
FILE_WORD = re.compile(r"[A-Za-z0-9_+][A-Za-z0-9._+-]*")
MAX_SOURCE_FILE = 256


class EngineDataError(ValueError):
    """Untrusted engine metadata failed validation."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise EngineDataError("duplicate JSON key")
        result[key] = value
    return result


MAX_INTEGER_DIGITS = 20
MAX_DEPTH = 16


def _reject_number(_text):
    raise EngineDataError("JSON numbers must be integers")


def _integer(text):
    if text == "-0" or len(text.lstrip("-")) > MAX_INTEGER_DIGITS:
        raise EngineDataError("JSON integer is negative zero or too long")
    return int(text)


def _depth_ok(text):
    depth, quoted, escaped = 0, False, False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > MAX_DEPTH:
                return False
        elif char in "]}":
            depth -= 1
    return True


def strict_json(data, limit):
    """Parse UTF-8 JSON without duplicate keys, fractions, -0 or non-finite numbers."""
    if type(data) is not bytes:
        raise EngineDataError("JSON input must be bytes")
    if len(data) > limit:
        raise EngineDataError(f"JSON document exceeds {limit} bytes")
    if data.startswith(b"\xef\xbb\xbf"):
        raise EngineDataError("JSON document has a byte order mark")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise EngineDataError("JSON document is not UTF-8") from None
    if not _depth_ok(text):
        raise EngineDataError(f"JSON nesting exceeds {MAX_DEPTH} levels")
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_float=_reject_number,
                          parse_int=_integer, parse_constant=_reject_number)
    except (json.JSONDecodeError, RecursionError, ValueError) as error:
        if isinstance(error, EngineDataError):
            raise
        raise EngineDataError("malformed JSON") from None


def require_object(value, keys, what, optional=()):
    if type(value) is not dict:
        raise EngineDataError(f"{what} must be an object")
    missing = set(keys) - set(value)
    unknown = set(value) - set(keys) - set(optional)
    if missing or unknown:
        raise EngineDataError(
            f"{what} fields mismatch: missing {sorted(missing)}, {len(unknown)} unknown")
    return value


def require_int(value, what, low, high):
    if type(value) is not int or not low <= value <= high:
        raise EngineDataError(f"{what} must be an integer in [{low}, {high}]")
    return value


def require_text(value, pattern, what):
    if type(value) is not str or not pattern.fullmatch(value):
        raise EngineDataError(f"invalid {what}")
    return value


def require_id(value, what):
    require_text(value, ID, what)
    if len(value) > 64:
        raise EngineDataError(f"{what} exceeds 64 characters")
    return value


def engine_id(value):
    require_id(value, "engine ID")
    if value in RESERVED_IDS:
        raise EngineDataError(f"engine ID {value} is reserved")
    return value


def require_unique_list(value, what, low, high):
    if type(value) is not list or not low <= len(value) <= high:
        raise EngineDataError(f"{what} must be a list of {low} to {high} entries")
    seen = [json.dumps(item, sort_keys=True) for item in value]
    if len(set(seen)) != len(seen):
        raise EngineDataError(f"{what} contains duplicates")
    return value


def hardware_text(value, what):
    if (type(value) is not str or not 1 <= len(value) <= 128
            or any(not " " <= char <= "~" for char in value) or not value.strip()):
        raise EngineDataError(f"invalid hardware {what}")
    return value


def validate_hardware(value):
    if (type(value) is not dict or type(value.get("backend")) is not str
            or value["backend"] not in BACKENDS):
        raise EngineDataError("hardware backend is missing or unknown")
    if value["backend"] == "cpu":
        require_object(value, ("backend", "min_memory_bytes"), "CPU hardware")
        if type(value["min_memory_bytes"]) is not int or value["min_memory_bytes"] != 0:
            raise EngineDataError("CPU hardware min_memory_bytes must be 0")
        return value
    required = ["backend", "device_name", "architecture", "min_memory_bytes"]
    optional = ["min_driver_api"]
    if value["backend"] == "cuda":
        required, optional = required + optional, []
    require_object(value, required, "accelerator hardware", optional)
    hardware_text(value["device_name"], "device_name")
    hardware_text(value["architecture"], "architecture")
    require_int(value["min_memory_bytes"], "min_memory_bytes", 1, U64)
    if "min_driver_api" in value:
        require_int(value["min_driver_api"], "min_driver_api", 1, U32)
    return value


def _words(value, count, pattern, forbidden, what):
    """Require `/`-separated words that mean the same in a URL and in a file path."""
    words = value.split("/") if type(value) is str else []
    if not words or (count is not None and len(words) != count) or any(
            not pattern.fullmatch(word) or word.endswith(".")
            or any(text in word for text in forbidden) for word in words):
        raise EngineDataError(f"invalid model source {what}")


def validate_source(value):
    """One file at one commit of a Hugging Face model repository."""
    require_object(value, ("repo", "revision", "file", "size_bytes"), "model source")
    _words(value["repo"], 2, REPO_WORD, ("..", "--"), "repo")
    require_text(value["revision"], COMMIT, "model source revision")
    _words(value["file"], None, FILE_WORD, ("..",), "file")
    if len(value["file"]) > MAX_SOURCE_FILE:
        raise EngineDataError("invalid model source file")
    require_int(value["size_bytes"], "model source size_bytes", 1, U64)


def validate_models(value):
    require_unique_list(value, "models", 1, 256)
    digests = set()
    for model in value:
        require_object(model, ("model_id", "weights_id"), "model", ("source",))
        require_text(model["model_id"], MODEL_ID, "model_id")
        require_text(model["weights_id"], WEIGHTS_ID, "weights_id")
        if model["weights_id"] in digests:
            raise EngineDataError(f"duplicate weights_id: {model['weights_id']}")
        digests.add(model["weights_id"])
        if "source" in model:
            validate_source(model["source"])


def validate_descriptor(value):
    """Validate a parsed descriptor object and return it unchanged."""
    require_object(value, KEYS, "descriptor")
    for key in ("schema_version", "protocol_version"):
        require_int(value[key], key, 1, 1)
    engine_id(value["id"])
    fmt = require_object(value["format"], ("id", "magic_hex"), "format")
    require_id(fmt["id"], "format ID")
    require_text(fmt["magic_hex"], MAGIC, "magic_hex")
    validate_models(value["models"])
    validate_hardware(value["hardware"])
    require_unique_list(value["profiles"], "profiles", 1, 32)
    for profile in value["profiles"]:
        require_id(profile, "profile ID")
    if value["default_profile"] not in value["profiles"]:
        raise EngineDataError("default_profile is not an offered profile")
    context = require_int(value["max_context"], "max_context", 1, U32)
    require_int(value["max_output_tokens"], "max_output_tokens", 1, context)
    capabilities = require_unique_list(value["capabilities"], "capabilities", 1, len(CAPABILITIES))
    if any(type(item) is not str or item not in CAPABILITIES for item in capabilities):
        raise EngineDataError("unknown capability")
    if not REQUIRED_CAPABILITIES <= set(capabilities):
        raise EngineDataError("descriptor lacks a required v1 capability")
    require_int(value["priority"], "priority", 0, U16)
    return value


def parse_descriptor(data):
    """Parse and validate descriptor bytes as stored in engine.json."""
    return validate_descriptor(strict_json(data, MAX_DESCRIPTOR_BYTES))
