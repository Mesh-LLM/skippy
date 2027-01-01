"""Offline regressions for native recipe identity and bounded upgrade repair."""

import os
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from lib.ci_artifacts import read_json
from lib.upgrade_source import git
from lib.upgrade_repair import repair, repair_argv
from lib.upgrade_preimages import seed_patch_preimages
from lib.upgrade_replay import normalize_core, verify_replay

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40


class Repair(unittest.TestCase):
    def test_repair_keeps_explicit_turn_limits_and_other_agents(self):
        for argv in (["goose", "run", "--max-turns", "20", "--text"],
                     ["goose", "run", "--max-turns=20", "--text"],
                     ["other-agent", "run", "--text"]):
            with self.subTest(argv=argv), patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND=json.dumps(argv)):
                self.assertEqual(repair_argv(), argv)

    def test_gateway_retries_resume_only_the_named_session(self):
        for status, attempts in ((500, 2), (503, 3), (403, 1), (None, 1)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.checkout(root)
                session = {"name": "upgrade-test", "started": False}
                error = (
                    f"Error: Ran into this error: Server error: Server error ({status} Internal Server Error) "
                    "at https://pilot.jianyang.cloud/v1/gateway/providers/llama-upgrade/v1/chat/completions: "
                    "unexpected error.\n\nPlease retry if you think this is a transient or recoverable error."
                )
                if status is None:
                    error = "tool output: HTTP 500"
                calls = []

                def agent(argv, *, stdout, **kwargs):
                    calls.append(argv)
                    if status == 500 and len(calls) == 2:
                        (root / "llama_cpp/patches").mkdir()
                        (root / "llama_cpp/patches/0001-fix.patch").write_text("repair fixture")
                        return
                    os.write(stdout, error.encode())
                    raise subprocess.CalledProcessError(1, argv)

                with patch.dict(os.environ, {
                    "GOOSE_PROVIDER": "custom_llama-upgrade", "GOOSE_THINKING_EFFORT": "",
                    "SKIPPY_UPGRADE_REPAIR_COMMAND": '["goose","run","--text"]',
                }), patch("lib.upgrade_repair.command", side_effect=agent), \
                        self.retry_sleep() as sleep:
                    if status == 500:
                        repair(root, root, session=session)
                    else:
                        failure = RuntimeError if status == 503 else subprocess.CalledProcessError
                        with self.assertRaises(failure):
                            repair(root, root, session=session)
                    self.assertEqual(len(calls), attempts)
                    self.assertEqual(sleep.call_count, attempts - 1)
                    self.assertNotIn("--resume", calls[0])
                    for argv in calls[1:]:
                        self.assertEqual(argv.count("--resume"), 1)
                        self.assertEqual(argv[argv.index("--name") + 1], session["name"])
                        self.assertEqual(argv[-1], calls[0][-1])

    def test_gateway_retry_respects_remaining_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.checkout(root)
            with patch.dict(os.environ, {
                "GOOSE_PROVIDER": "custom_llama-upgrade", "GOOSE_THINKING_EFFORT": "",
                "SKIPPY_UPGRADE_REPAIR_COMMAND": '["goose","run","--text"]',
            }), patch("lib.upgrade_repair._run_goose", return_value=False) as run, \
                    self.retry_sleep() as sleep:
                with self.assertRaises(TimeoutError):
                    repair(root, root, session={"name": "upgrade-test", "started": True}, timeout=4)
                run.assert_called_once()
                self.assertIn("--resume", run.call_args.args[0])
                sleep.assert_not_called()

    def test_repair_inherits_job_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            checkout = sandbox / "candidate"
            checkout.mkdir()
            self.checkout(checkout)
            agent = sandbox / "agent.py"
            expected = {
                "JIANYANG_GATEWAY_TOKEN": "fixture-model-access",
                "JIANYANG_API_KEY": "fixture-control-plane-key",
                "GOOSE_PROVIDER": "fixture-provider", "GOOSE_MODEL": "fixture-model",
                "GOOSE_PATH_ROOT": str(sandbox / "goose-config"),
                "ACTIONS_RUNTIME_TOKEN": "fixture-cache-access",
                "GITHUB_TOKEN": "fixture-github-access", "GH_TOKEN": "fixture-gh-access",
                "GITHUB_OUTPUT": str(sandbox / "github-output"),
            }
            agent.write_text(
                "import os\nfrom pathlib import Path\n"
                f"expected = {expected!r}\n"
                "assert {key: os.environ.get(key) for key in expected} == expected\n"
                "Path('llama_cpp/patches').mkdir()\n"
                "Path('llama_cpp/patches/0001-fix.patch').write_text('repair fixture')\n")
            with patch.dict(os.environ, {
                "SKIPPY_UPGRADE_REPAIR_COMMAND": json.dumps([sys.executable, str(agent)]),
                **expected,
            }):
                repair(checkout, sandbox / "diagnostics")
            self.assertEqual((checkout / "llama_cpp/patches/0001-fix.patch").read_text(), "repair fixture")

    def test_jy_goose_sends_high_effort_on_the_granted_glm_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkout = root / "candidate"
            checkout.mkdir()
            self.checkout(checkout)
            # JY names Goose provider files after the selected provider.
            profile = root / "config/custom_providers/custom_llama-upgrade.json"
            profile.parent.mkdir(parents=True)
            flash = {"name": "z-ai/glm-5.3-flash"}
            profile.write_text(json.dumps({"name": "custom_llama-upgrade", "engine": "openai", "models": [flash]}))

            def agent(*_args, **_kwargs):
                self.assertEqual(read_json(profile)["models"], [
                    flash, {"name": "z-ai/glm-5.3", "request_params": {"reasoning": {"effort": "high"}}},
                ])
                (checkout / "llama_cpp/patches").mkdir()
                (checkout / "llama_cpp/patches/0001-fix.patch").write_text("repair fixture")

            with patch.dict(os.environ, {
                "GOOSE_PATH_ROOT": str(root), "GOOSE_PROVIDER": "custom_llama-upgrade",
                "GOOSE_MODEL": "z-ai/glm-5.3", "GOOSE_THINKING_EFFORT": "high",
                "SKIPPY_UPGRADE_REPAIR_COMMAND": '["goose","run","--text"]',
            }), patch("lib.upgrade_repair.command", side_effect=agent) as launch:
                with self.assertRaisesRegex(ValueError, "profile must include z-ai/glm-5.3"):
                    repair(checkout, root)
                launch.assert_not_called()
                profile.write_text(json.dumps({**read_json(profile), "models": [flash, {"name": "z-ai/glm-5.3"}]}))
                repair(checkout, root)
                launch.assert_called_once()

    def test_dynamic_jy_profile_adds_only_the_selected_model_effort(self):
        from lib.upgrade_repair import _configure_jy_glm_effort
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "config/custom_providers/custom_llama-upgrade.json"
            profile.parent.mkdir(parents=True)
            other = {"name": "other-model", "request_params": {"temperature": 0.5}}
            original = {"name": "custom_llama-upgrade", "engine": "openai",
                        "base_url": "https://gateway.invalid/providers/llama-upgrade/v1/chat/completions",
                        "api_key_env": "JIANYANG_GATEWAY_TOKEN", "dynamic_models": True,
                        "models": [other]}
            profile.write_text(json.dumps(original))
            with patch.dict(os.environ, {
                "GOOSE_PATH_ROOT": str(root), "GOOSE_PROVIDER": "custom_llama-upgrade",
                "GOOSE_MODEL": "z-ai/glm-5.3", "GOOSE_THINKING_EFFORT": "high",
            }):
                _configure_jy_glm_effort()
                _configure_jy_glm_effort()
            self.assertEqual(read_json(profile), {**original, "models": [other, {
                "name": "z-ai/glm-5.3", "request_params": {"reasoning": {"effort": "high"}},
            }]})

    def test_packaged_recipe_has_source_identity_without_an_architecture_roster(self):
        from lib.native_recipe import write_native_recipe
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {"llama_cpp/upstream.txt": SHA,
                     "llama_cpp/patches/0001.patch": "fixture patch",
                     "llama_cpp/patches/model_support/series": "0001.patch\n",
                     "llama_cpp/patches/model_support/0001.patch": "model patch",
                     "llama_cpp/patches/generated/series": "0001.patch\n",
                     "llama_cpp/patches/generated/0001.patch": "generated patch"}
            for name, text in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            (root / "crates/skippy-api/src").mkdir(parents=True)
            write_native_recipe(root)
            recipe = read_json(root / "crates/skippy-api/src/native-recipe.json")
            self.assertEqual(set(recipe), {"llama_upstream_sha", "patch_queue_sha256"})
            self.assertEqual(recipe["llama_upstream_sha"], SHA)
            before = recipe["patch_queue_sha256"]
            (root / "llama_cpp/patches/0001.patch").write_text("changed patch")
            write_native_recipe(root)
            self.assertNotEqual(read_json(root / "crates/skippy-api/src/native-recipe.json")["patch_queue_sha256"], before)

    def test_agent_recipe_update_is_discarded_before_controller_recomputes_identity(self):
        from lib.native_recipe import write_native_recipe
        for existing in (False, True):
            with self.subTest(existing=existing), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.checkout(root)
                for kind in ("model_support", "generated"):
                    directory = root / "llama_cpp/patches" / kind
                    directory.mkdir(parents=True)
                    (directory / "series").write_text("")
                recipe = root / "crates/skippy-api/src/native-recipe.json"
                recipe.parent.mkdir(parents=True)
                if existing:
                    write_native_recipe(root)
                before = recipe.read_bytes() if existing else None
                git(root, "add", ".")
                git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@skippy.local",
                    "-c", "commit.gpgsign=false", "commit", "-m", "recipe fixture")
                def agent(*_args, **_kwargs):
                    (root / "llama_cpp/patches/0001.patch").write_text("repaired native queue\n")
                    recipe.write_text('{"patch_queue_sha256": "agent-supplied-value"}')
                    git(root, "add", ".")
                with patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND='["agent"]'), \
                     patch("lib.upgrade_repair.command", side_effect=agent):
                    repair(root, root)
                self.assertEqual(recipe.read_bytes() if recipe.exists() else None, before)
                write_native_recipe(root)
                result = read_json(recipe)
                self.assertEqual(result["llama_upstream_sha"], SHA)
                self.assertRegex(result["patch_queue_sha256"], r"^[0-9a-f]{64}$")
                self.assertNotEqual(recipe.read_bytes(), before)

    @contextmanager
    def retry_sleep(self):
        """Mock the sleep of the retry loop alone. Waiting for a Git child sleeps too."""
        with patch("lib.upgrade_repair.time", wraps=time) as clock:
            clock.sleep.return_value = None
            yield clock.sleep

    def checkout(self, root):
        git(root, "init", "--initial-branch=main")
        (root / "llama_cpp").mkdir()
        (root / "llama_cpp/upstream.txt").write_text(SHA + "\n")
        git(root, "add", ".")
        git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@skippy.local",
            "-c", "commit.gpgsign=false", "commit", "-m", "base")

    def test_agent_cannot_change_qualification_or_selected_upstream(self):
        for path in ("scripts/upgrade-publish.py", "llama_cpp/upstream.txt", ".github/workflows/ci.yml",
                     "ci/llama-canary/model-fixtures.json",
                     "crates/skippy-ffi/build.rs"):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.checkout(root)
                def agent(*_args, **_kwargs):
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("changed\n")
                with patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND='["agent"]'), \
                     patch("lib.upgrade_repair.command", side_effect=agent):
                    with self.assertRaisesRegex(ValueError, "allowlist|upstream pin"):
                        repair(root, root)

    def test_missing_agent_command_is_an_explicit_failure(self):
        with patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND="[]"):
            with self.assertRaisesRegex(ValueError, "installed agent"):
                repair(ROOT, ROOT)


class RunnerTools(unittest.TestCase):
    def module(self):
        spec = importlib.util.spec_from_file_location("upgrade_runner", ROOT / "scripts/upgrade-runner-check.py")
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result

    def test_missing_repair_executable_fails_before_any_session(self):
        runner = self.module()
        with patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND='["goose","run","--text"]'), \
             patch.object(runner.shutil, "which", return_value=None), patch.object(runner, "command") as command:
            with self.assertRaisesRegex(ValueError, "repair executable is not installed"):
                runner.check()
            command.assert_not_called()

    def test_preflight_checks_local_tools_and_version_without_starting_agent(self):
        runner = self.module()
        with tempfile.TemporaryDirectory() as tmp:
            llvm = Path(tmp)
            (llvm / "bin").mkdir()
            (llvm / "bin/clang").touch()
            (llvm / "lib").mkdir()
            with patch.dict(os.environ, SKIPPY_UPGRADE_REPAIR_COMMAND='["goose","run","--text"]',
                            SKIPPY_REWRITER_LLVM_PREFIX=str(llvm), LIBCLANG_PATH=str(llvm / "lib")), \
                 patch.object(runner.shutil, "which", side_effect=lambda name: "/usr/bin/" + name), \
                 patch.object(runner, "command") as command:
                runner.check()
                command.assert_called_once_with(["/usr/bin/goose", "--version"], timeout=30)
                (llvm / "bin/clang").unlink()
                with self.assertRaisesRegex(ValueError, "LLVM/Clang"):
                    runner.check()


class PatchDates(unittest.TestCase):
    def prepare(self, date_line, newline="\n"):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            upstream = sandbox / "upstream"
            upstream.mkdir()
            git(upstream, "init", "--initial-branch=main")
            (upstream / "native.cpp").write_text("base\n")
            base = PatchPreimages.commit(self, upstream, "upstream base")
            (upstream / "native.cpp").write_text("patched\n")
            mail = git(upstream, "format-patch", "-1", PatchPreimages.commit(self, upstream, "patch"), "--stdout")
            lines = [date_line if line.startswith("Date: ") else line for line in mail.splitlines()]
            patches = sandbox / "patches"
            patches.mkdir()
            (patches / "0001-fixture.patch").write_text(
                newline.join(line for line in lines if line is not None) + newline, newline="")
            pin = sandbox / "upstream.txt"
            pin.write_text(base + "\n")
            return subprocess.run(
                ["bash", str(ROOT / "scripts/prepare-llama.sh"), "pinned"], capture_output=True, text=True,
                env={**os.environ, "LLAMA_UPSTREAM_URL": str(upstream), "LLAMA_WORKDIR": str(sandbox / "native"),
                     "LLAMA_PIN_FILE": str(pin), "LLAMA_PATCH_DIR": str(patches), "LLAMA_GIT_MAX_ATTEMPTS": "1"})

    def test_patch_without_a_date_is_refused(self):
        for date_line in (None, "Date: "):
            with self.subTest(date_line=date_line):
                result = self.prepare(date_line)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("llama patch has no Date header: ", result.stderr)

    def test_date_headers_git_accepts_are_accepted(self):
        stamp = "Tue, 29 Dec 2026 09:39:48 +1000"
        for date_line, newline in ((f"Date: {stamp}", "\n"), (f"date: {stamp}", "\n"),
                                   (f"Date:\t{stamp}", "\n"), (f"Date: {stamp}", "\r\n")):
            with self.subTest(date_line=date_line, newline=newline):
                result = self.prepare(date_line, newline)
                self.assertEqual(result.returncode, 0, result.stderr)


class PatchPreimages(unittest.TestCase):
    def commit(self, root, message):
        git(root, "add", ".")
        git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@skippy.local",
            "-c", "commit.gpgsign=false", "commit", "-m", message)
        return git(root, "rev-parse", "HEAD")

    def test_cold_queue_needs_old_patch_results_and_seed_preserves_selected_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            upstream = sandbox / "upstream"
            upstream.mkdir()
            git(upstream, "init", "--initial-branch=main")
            original = [f"line {index}\n" for index in range(40)]
            (upstream / "native.cpp").write_text("".join(original))
            base = self.commit(upstream, "upstream base")
            git(upstream, "checkout", "-b", "patches")
            first = original.copy()
            first[2] = "first patch\n"
            (upstream / "native.cpp").write_text("".join(first))
            patch1 = self.commit(upstream, "first patch")
            preimage = git(upstream, "rev-parse", patch1 + ":native.cpp")
            second = first.copy()
            second[20] = "second patch\n"
            (upstream / "native.cpp").write_text("".join(second))
            patch2 = self.commit(upstream, "second patch")
            git(upstream, "checkout", "main")
            updated = original.copy()
            updated[23] = "new upstream context\n"
            (upstream / "native.cpp").write_text("".join(updated))
            target = self.commit(upstream, "upstream changed patch context")

            checkout = sandbox / "checkout"
            patches = checkout / "llama_cpp/patches"
            patches.mkdir(parents=True)
            for index, commit in enumerate((patch1, patch2), 1):
                (patches / f"{index:04d}-fixture.patch").write_text(
                    git(upstream, "format-patch", "-1", commit, "--stdout") + "\n")
            pin = checkout / "llama_cpp/upstream.txt"
            pin.write_text(target + "\n")
            (checkout / "Justfile").write_text(
                "llama-prepare:\n    @bash " + shlex.quote(str(ROOT / "scripts/prepare-llama.sh")) + "\n")
            native = checkout / ".deps/llama.cpp"
            native.mkdir(parents=True)
            git(native, "init", "--initial-branch=main")
            git(native, "remote", "add", "origin", str(upstream))
            git(native, "fetch", "--no-tags", "origin", base, target)
            git(native, "checkout", "--detach", target)
            git(native, "config", "user.name", "Fixture")
            git(native, "config", "user.email", "fixture@skippy.local")
            self.assertNotEqual(subprocess.run(
                ["git", "-C", str(native), "cat-file", "-e", preimage], capture_output=True).returncode, 0)
            mail = [str(path) for path in sorted(patches.glob("*.patch"))]
            cold = subprocess.run(["git", "-C", str(native), "am", "--3way", *mail],
                                  capture_output=True, text=True)
            self.assertNotEqual(cold.returncode, 0)
            self.assertIn("could not build fake ancestor", cold.stderr)
            with patch.dict(os.environ, LLAMA_UPSTREAM_URL=str(upstream)):
                seed_patch_preimages(checkout, base, patches)
            self.assertEqual(pin.read_text().strip(), target)
            git(native, "cat-file", "-e", preimage)
            git(native, "checkout", "--detach", target)
            git(native, "am", "--3way", *mail)
            expected = second.copy()
            expected[23] = updated[23]
            self.assertEqual((native / "native.cpp").read_text(), "".join(expected))
            # Recreate the real deterministic preparation, then prove the
            # cache-dependent queue fails in an independent upstream-only repo.
            from lib.ci_process import command
            command(["just", "--justfile", str(checkout / "Justfile"), "llama-prepare"], overrides={
                "LLAMA_UPSTREAM_URL": str(upstream), "LLAMA_WORKDIR": str(native),
                "LLAMA_PIN_FILE": str(pin), "LLAMA_PATCH_DIR": str(patches),
            })
            prepared = git(native, "rev-parse", "HEAD")
            with self.assertRaises(subprocess.CalledProcessError):
                verify_replay(checkout, native)
            cold = checkout / "target/llama-regeneration/cold-replay"
            self.assertNotEqual(subprocess.run(
                ["git", "-C", str(cold), "cat-file", "-e", preimage], capture_output=True).returncode, 0)
            normalize_core(checkout, native)
            verify_replay(checkout, native)
            self.assertEqual(git(cold, "rev-parse", "HEAD"), prepared)
            self.assertEqual((cold / "native.cpp").read_text(), "".join(expected))
            # A stale success report cannot survive a later mismatched history.
            git(native, "-c", "user.name=Fixture", "-c", "user.email=fixture@skippy.local",
                "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "unexpected extra native commit")
            with self.assertRaisesRegex(ValueError, "ordered patch queue"):
                normalize_core(checkout, native)
            with self.assertRaisesRegex(ValueError, "source identity"):
                verify_replay(checkout, native)
            self.assertFalse((cold.parent / "cold-replay.json").exists())

    def test_unchanged_pin_needs_no_seed_or_native_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkout = Path(tmp)
            (checkout / "llama_cpp").mkdir()
            (checkout / "llama_cpp/upstream.txt").write_text(SHA + "\n")
            with patch("lib.upgrade_preimages.command") as command:
                seed_patch_preimages(checkout, SHA, checkout / "llama_cpp/patches")
            command.assert_not_called()


class PatchQueueApplication(unittest.TestCase):
    def test_long_queue_stays_under_the_command_line_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            upstream = sandbox / "upstream"
            upstream.mkdir()
            git(upstream, "init", "--initial-branch=main")
            lines = [f"line {index}\n" for index in range(80)]
            (upstream / "native.cpp").write_text("".join(lines))
            base = PatchPreimages.commit(self, upstream, "upstream base")
            patches = sandbox / "patches"
            patches.mkdir()
            for index in range(70):
                lines[index] = f"patch {index}\n"
                (upstream / "native.cpp").write_text("".join(lines))
                patched = PatchPreimages.commit(self, upstream, f"patch {index}")
                (patches / f"{index + 1:04d}-fixture.patch").write_text(
                    git(upstream, "format-patch", "-1", patched, "--stdout") + "\n")
            pin = sandbox / "upstream.txt"
            pin.write_text(base + "\n")
            # Stand-in for Windows, which refuses a command line longer than
            # 32,767 characters: refuse an `am` with more than 40 mails, above
            # the script's batch of 32 and below this 70-patch queue.
            fake = sandbox / "bin"
            fake.mkdir()
            (fake / "git").write_text(
                "#!/usr/bin/env bash\n"
                "mails=0\n"
                "for arg; do [[ $arg == *.patch ]] && mails=$((mails + 1)); done\n"
                "if (( mails > 40 )); then echo 'git: Argument list too long' >&2; exit 126; fi\n"
                f"exec {shlex.quote(shutil.which('git'))} \"$@\"\n")
            (fake / "git").chmod(0o755)
            native = sandbox / "native"
            environment = {
                **os.environ, "PATH": f"{fake}{os.pathsep}{os.environ['PATH']}",
                "LLAMA_UPSTREAM_URL": str(upstream), "LLAMA_WORKDIR": str(native),
                "LLAMA_PIN_FILE": str(pin), "LLAMA_PATCH_DIR": str(patches),
                "LLAMA_GIT_MAX_ATTEMPTS": "1",
            }
            subprocess.run(["bash", str(ROOT / "scripts/prepare-llama.sh"), "pinned"],
                           env=environment, check=True, capture_output=True, text=True)
            self.assertEqual((native / "native.cpp").read_text(), "".join(lines))
            self.assertEqual(git(native, "rev-list", "--count", f"{base}..HEAD"), "70")


if __name__ == "__main__":
    unittest.main()
