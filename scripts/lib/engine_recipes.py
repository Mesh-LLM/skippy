"""Build recipes a registry entry selects by name.

A recipe is reviewed code, never registry data. Everything that is specific to
one accelerator toolchain lives in its entry here; the build, products and
release modules read the entry and name no device format themselves.
"""

import subprocess
from dataclasses import dataclass

INSTALL_ADVICE = "run: just engine-toolchains"


@dataclass(frozen=True)
class RustToolchain:
    """A pinned rustup toolchain and the components a device image producer needs."""

    channel: str
    components: tuple

    def install_command(self):
        selected = [value for name in self.components for value in ("--component", name)]
        return ["rustup", "toolchain", "install", self.channel, "--profile", "minimal", *selected]

    def check(self, run):
        """Name a missing toolchain or component before the producer starts."""
        try:
            listing = run(["rustup", "component", "list", "--installed", "--toolchain", self.channel],
                          overrides={"RUSTUP_AUTO_INSTALL": "0"}, capture_stdout=True)
        except (subprocess.CalledProcessError, OSError):
            raise ValueError(f"{self.channel} is not installed; {INSTALL_ADVICE}") from None
        # rustup appends the host triple to components that have one per host.
        installed = listing.split()
        missing = [name for name in self.components
                   if not any(line == name or line.startswith(name + "-") for line in installed)]
        if missing:
            raise ValueError(f"{self.channel} lacks {', '.join(missing)}; {INSTALL_ADVICE}")


@dataclass(frozen=True)
class DeviceImage:
    """How one recipe obtains the device image an engine embeds.

    `producer` runs offline from the source root and writes `output` plus the
    receipt `output + ".receipt"`, one line `<image sha256> <source sha256>`.
    `inputs` are the source files that define the production and join the recipe
    digest. The engine's build script receives the image through `path_env`
    and `sha_env`. `toolchain` offers `install_command()` and `check(run)`.
    `prepare` lists the online commands that fill the producer's caches.
    """

    producer: tuple
    output: str
    inputs: tuple
    path_env: str
    sha_env: str
    toolchain: object
    prepare: tuple = ()


# NVPTX links through llvm-bitcode-linker, which runs the tools in llvm-tools.
# scripts/specialize-ptx.sh names the same channel.
NVPTX_TOOLCHAIN = RustToolchain(
    "nightly-2026-09-25", ("rust-src", "llvm-bitcode-linker", "llvm-tools"))

# A recipe without a device image maps to None.
RECIPES = {
    "cargo": None,
    "ninfer-ptx": DeviceImage(
        producer=("just", "specialize-ptx"),
        output="target/specialize/kernels.ptx",
        inputs=("ci/specialize.just", "scripts/specialize-ptx.sh"),
        path_env="SKIPPY_NINFER_PTX",
        sha_env="SKIPPY_NINFER_PTX_SHA256",
        toolchain=NVPTX_TOOLCHAIN,
        prepare=(
            ("rustup", "run", NVPTX_TOOLCHAIN.channel, "cargo", "fetch", "--locked",
             "--manifest-path", "crates/skippy-specialize/kernels/nvptx/Cargo.toml",
             "--target", "nvptx64-nvidia-cuda", "-Zbuild-std=core"),
        ),
    ),
}


def registered_images(engines):
    """`{recipe name: DeviceImage}` for the recipes `engines` select, in registry order."""
    return {engine.recipe: RECIPES[engine.recipe] for engine in engines.values()
            if RECIPES[engine.recipe] is not None}


def install_toolchains(engines, run):
    """Install the toolchain of every registered device image recipe."""
    commands = [image.toolchain.install_command() for image in registered_images(engines).values()]
    for argv in dict.fromkeys(map(tuple, commands)):
        run(list(argv))


def prepare(engines, run):
    """Fill the caches every registered device image producer reads offline."""
    for image in registered_images(engines).values():
        for argv in image.prepare:
            run(list(argv))
