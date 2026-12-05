"""Admit pinned tokenizer assets using a writable Hugging Face cache."""

import os
from pathlib import Path
import re
import tempfile

from .ci_process import command
from .inference_inputs import downloaded_path, safe_relative


def writable_cache():
    default_home = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "huggingface"
    home = os.environ.get("HF_HOME", str(default_home))
    paths = {
        "HF_HOME": home,
        "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home + "/hub")),
        "HF_XET_CACHE": os.environ.get("HF_XET_CACHE", home + "/xet"),
    }
    try:
        for value in paths.values():
            path = Path(os.path.expandvars(os.path.expanduser(value)))
            path.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=path) as stream:
                stream.write(b"cache probe")
                stream.flush()
    except OSError as error:
        # Model weights already have a verified local cache. The Python Hub
        # client also needs writable metadata, tokenizer and Xet locations.
        local = Path.home() / ".cache/skippy/inference-tokenizers"
        print(f"Hugging Face tokenizer cache unavailable ({type(error).__name__}); using {local}", flush=True)
        return {"HF_HOME": str(local), "HF_HUB_CACHE": str(local / "hub"),
                "HF_XET_CACHE": str(local / "xet")}
    return {}


def tokenizer(fixture):
    revision = fixture["tokenizer_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("unpinned tokenizer revision")
    files = fixture["tokenizer_files"]
    names = [safe_relative(name) for name in files]
    path = downloaded_path(command([
        "hf", "download", fixture["tokenizer_repo"], "--revision", revision, "--quiet", *files,
    ], timeout=600, capture_stdout=True, overrides=writable_cache()))
    if any((path / name).stat().st_size == 0 for name in names):
        raise ValueError("empty pinned tokenizer asset")
    return path
