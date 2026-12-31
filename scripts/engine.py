#!/usr/bin/env python3
"""List, check, build and verify registered Skippy engine packages."""

import argparse
import subprocess
import sys
from functools import partial
from pathlib import Path

from lib import engine_qualification, engine_recipes
from lib.ci_process import cancel_on_signal, command
from lib.engine_build import OUTPUT, build, verify_file
from lib.engine_products import products
from lib.engine_registry import check_cargo, host_target, load
from lib.engine_release import roster, stage

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_TIMEOUT = 3600


def command_list(engines, _args):
    for engine in engines.values():
        print(f"{engine.id}\t{engine.recipe}\t{','.join(engine.targets)}\t"
              f"release={str(engine.release).lower()}")


def command_check(engines, _args):
    check_cargo(ROOT, engines)
    roster(engines)
    records = engine_qualification.load(ROOT, engines)
    print(f"engine registry valid: {len(engines)} engines, {len(records)} device qualifications")


def command_host(engines, args):
    target = host_target()
    for engine in engines.values():
        if target in engine.targets and (engine.release or not args.release):
            print(engine.id)


def command_build(engines, args):
    target = host_target()
    if args.command == "build-host":
        selected = [engine for engine in engines.values() if target in engine.targets]
    elif args.id in engines:
        selected = [engines[args.id]]
    else:
        raise ValueError(f"unknown engine {args.id!r}; see `just engine-list`")
    for engine in selected:
        print(build(ROOT, engine, target, args.source_tree))


def command_toolchains(engines, _args):
    engine_recipes.install_toolchains(engines, partial(command, timeout=DOWNLOAD_TIMEOUT, cwd=ROOT))


def command_prepare(engines, _args):
    engine_recipes.prepare(engines, partial(command, timeout=DOWNLOAD_TIMEOUT, cwd=ROOT))


def command_verify(engines, args):
    for path in args.archives:
        package = verify_file(ROOT, engines, Path(path), args.source_tree)
        print(f"verified {path} sha256={package.archive_sha256}")


def command_products(engines, args):
    for name in products(ROOT, engines, host_target(), args.output):
        print(f"staged {name}")


def command_stage(engines, args):
    for name in stage(ROOT, engines, ROOT / OUTPUT, Path(args.output)):
        print(f"staged {name}")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    commands.add_parser("check")
    commands.add_parser("toolchains", help="install the toolchains device image recipes pin")
    commands.add_parser("prepare", help="fetch what device image producers read offline")
    host = commands.add_parser("host", help="engines registered for this host")
    host.add_argument("--release", action="store_true")
    for name in ("build", "build-host", "verify"):
        sub = commands.add_parser(name)
        if name == "build":
            sub.add_argument("id")
        elif name == "verify":
            sub.add_argument("archives", nargs="+")
        sub.add_argument("--source-tree", metavar="SHA1",
                         help="Git-free source verified to have this Git tree ID")
    producing = commands.add_parser("products", help="build, test, lint and stage host engines")
    producing.add_argument("output")
    staging = commands.add_parser("stage", help="copy the release roster from dist/engines")
    staging.add_argument("output")
    args = parser.parse_args(argv)
    engines = load(ROOT)
    {"list": command_list, "check": command_check, "host": command_host,
     "toolchains": command_toolchains, "prepare": command_prepare,
     "build": command_build, "build-host": command_build, "verify": command_verify,
     "products": command_products, "stage": command_stage}[args.command](engines, args)


if __name__ == "__main__":
    with cancel_on_signal():
        try:
            main(sys.argv[1:])
        except subprocess.CalledProcessError as error:
            sys.exit(f"engine: {Path(str(error.cmd[0])).name} failed with status {error.returncode}")
        except subprocess.TimeoutExpired as error:
            sys.exit(f"engine: {Path(str(error.cmd[0])).name} timed out")
        except (ValueError, OSError) as error:
            sys.exit(f"engine: {error}")
