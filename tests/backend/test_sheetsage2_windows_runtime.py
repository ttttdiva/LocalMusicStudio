"""Isolated Windows SheetSage2 setup and runtime-selection contracts."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.composition import runtime
from backend.composition.runtime_paths import sheetsage2_windows_paths, yue2_windows_paths
from backend.engine_contracts import RuntimeProfile
from backend.worker_supervisor import WorkerUnavailableError


_setup_spec = importlib.util.spec_from_file_location("setup_yue2_under_test", ROOT / "scripts" / "setup_yue2.py")
assert _setup_spec and _setup_spec.loader
setup = importlib.util.module_from_spec(_setup_spec)
_setup_spec.loader.exec_module(setup)


def profile(*, profile_id: str = "sheetsage2.cuda", environment: Path, python_executable: Path | None = None) -> RuntimeProfile:
    return RuntimeProfile(
        id=profile_id,
        engine_id="sheetsage2",
        adapter_id="sheetsage2.native",
        device_family="cuda",
        device="cuda:0",
        dtype="float32",
        memory_mode="full",
        execution_mode="subprocess",
        runtime_kind="sheetsage2",
        environment=str(environment),
        python_executable=str(python_executable) if python_executable else None,
        resource_class="gpu",
        max_concurrency=1,
        exclusive_device=True,
    )


class Sheetsage2RuntimeTests(unittest.TestCase):
    def make_managed_runtime(self, root: Path) -> tuple[Path, Path, Path, Path]:
        base, environment, lock = sheetsage2_windows_paths(root)
        base.mkdir(parents=True)
        (base / "BUILD").write_text("20261021\n", encoding="ascii")
        environment_python = environment / "Scripts" / "python.exe"
        environment_python.parent.mkdir(parents=True)
        environment_python.write_bytes(b"mock executable")
        return base, environment, lock, environment_python

    @staticmethod
    def identity_result(base: Path, version: str = "3.11.17", implementation: str = "cpython") -> SimpleNamespace:
        return SimpleNamespace(
            stdout=json.dumps({
                "version": version,
                "implementation": implementation,
                "base_prefix": str(base),
                "build": "Oct 21 2026 17:46:24",
            }),
            stderr="",
        )

    def test_canonical_legacy_profile_maps_in_memory_for_both_allowed_interpreter_values(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Sheet Sage space ") as directory:
            root = Path(directory)
            base, managed, _, managed_python = self.make_managed_runtime(root)
            legacy = root / ".venv-sheetsage2"
            legacy_python = legacy / "Scripts" / "python.exe"
            for old_python in (None, legacy_python):
                with self.subTest(old_python=old_python):
                    selected = profile(environment=legacy, python_executable=old_python)
                    original_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
                    original_bytecode = os.environ.get("PYTHONDONTWRITEBYTECODE")

                    def verify(command: list[str], **kwargs: object) -> SimpleNamespace:
                        self.assertEqual(Path(command[0]), managed_python)
                        self.assertIn("-I", command)
                        self.assertIn("-B", command)
                        child_env = kwargs["env"]
                        self.assertEqual(child_env["CUDA_VISIBLE_DEVICES"], "")
                        self.assertEqual(child_env["PYTHONDONTWRITEBYTECODE"], "1")
                        self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), original_devices)
                        self.assertEqual(os.environ.get("PYTHONDONTWRITEBYTECODE"), original_bytecode)
                        return self.identity_result(base)

                    with patch.object(runtime, "repo_root", return_value=root), \
                         patch.object(runtime.subprocess, "run", side_effect=verify), \
                         patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                        result = runtime.yue_worker_factory(selected)

                    self.assertEqual(Path(result.environment), managed)
                    self.assertEqual(Path(result.python_executable), managed_python)

    def test_explicit_override_and_custom_profile_are_not_migrated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Sheet Sage custom ") as directory:
            root = Path(directory)
            custom = root / "custom worker env"
            custom_python = custom / "Scripts" / "python.exe"
            custom_python.parent.mkdir(parents=True)
            custom_python.write_bytes(b"mock executable")
            selected = profile(environment=custom)
            with patch.dict(os.environ, {"SHEETSAGE2_WORKER_ENV": str(custom)}), \
                 patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime.subprocess, "run", side_effect=AssertionError("custom runtime identity is unchanged")), \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                result = runtime.yue_worker_factory(selected)
            self.assertEqual(Path(result.environment), custom)
            self.assertEqual(Path(result.python_executable), custom_python)

            canonical_looking_custom_profile = profile(profile_id="sheetsage2.custom", environment=root / ".venv-sheetsage2")
            canonical_profile_with_unmatched_python = profile(
                environment=root / ".venv-sheetsage2",
                python_executable=root / "external-python.exe",
            )
            with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "repo_root", return_value=root):
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(canonical_looking_custom_profile)
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(canonical_profile_with_unmatched_python)

    def test_managed_default_uses_pinned_runtime_and_only_changes_child_environment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Sheet Sage default ") as directory:
            root = Path(directory)
            base, managed, _, managed_python = self.make_managed_runtime(root)
            selected = profile(environment=managed)
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "PYTHONDONTWRITEBYTECODE": "0"}), \
                 patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime.subprocess, "run", return_value=self.identity_result(base)) as run, \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                result = runtime.yue_worker_factory(selected)

                child_env = run.call_args.kwargs["env"]
                self.assertEqual(child_env["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(child_env["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(os.environ["PYTHONDONTWRITEBYTECODE"], "0")
            self.assertEqual(Path(result.environment), managed)
            self.assertEqual(Path(result.python_executable), managed_python)

    def test_managed_default_fails_closed_for_missing_or_wrong_runtime(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Sheet Sage fail closed ") as directory:
            root = Path(directory)
            base, managed, _, managed_python = self.make_managed_runtime(root)
            selected = profile(environment=managed)
            with patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                managed_python.unlink()
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(selected)
                managed_python.write_bytes(b"mock executable")

                for identity in (
                    self.identity_result(root / "different base"),
                    self.identity_result(base, "3.11.14"),
                    self.identity_result(base, implementation="pypy"),
                ):
                    with self.subTest(identity=identity.stdout), \
                         patch.object(runtime.subprocess, "run", return_value=identity):
                        with self.assertRaises(WorkerUnavailableError):
                            runtime.yue_worker_factory(selected)

            self.assertTrue(managed_python.is_file())

    def test_windows_registration_selects_managed_paths_for_both_engines(self) -> None:
        from backend.engines.yue2 import build_yue_registrations

        with tempfile.TemporaryDirectory(prefix="Sheet Sage registration ") as directory:
            root = Path(directory)
            base, environment, _ = sheetsage2_windows_paths(root)
            _, yue_environment, _ = yue2_windows_paths(root)
            del base
            with patch.dict(os.environ, {"SHEETSAGE2_WORKER_ENV": "", "YUE2_WORKER_ENV": ""}), \
                 patch("backend.engines.yue2.repo_root", return_value=root):
                registrations = {entry.definition.id: entry for entry in build_yue_registrations()}
            if os.name == "nt":
                self.assertEqual(Path(registrations["yue2"].runtime_profile.environment), yue_environment)
                self.assertEqual(Path(registrations["sheetsage2"].runtime_profile.environment), environment)
            else:
                self.assertEqual(Path(registrations["yue2"].runtime_profile.environment), root / ".venv-yue2")

    def test_setup_requires_one_engine_and_restores_uv_cache_on_success_and_failure(self) -> None:
        with self.assertRaises(SystemExit):
            setup.build_parser().parse_args([])
        root = Path(tempfile.gettempdir()) / "a path with spaces"
        for original_cache in (None, "", "preserved-cache"):
            for fail in (False, True):
                with self.subTest(original_cache=original_cache, fail=fail):
                    initial = {} if original_cache is None else {"UV_CACHE_DIR": original_cache}
                    with patch.dict(os.environ, initial, clear=True):
                        def install_yue2(*_: object, **__: object) -> None:
                            expected = str(root / ".cache/uv") if original_cache is None else original_cache
                            self.assertEqual(os.environ.get("UV_CACHE_DIR"), expected)
                            if fail:
                                raise RuntimeError("mock installer failure")

                        with patch.object(setup, "ROOT", root), \
                             patch.object(setup, "_select_uv", return_value="uv"), \
                             patch.object(setup, "install_yue2", side_effect=install_yue2) as yue_install, \
                             patch.object(setup, "install_windows_sheetsage2") as sheetsage_install:
                            if fail:
                                with self.assertRaisesRegex(RuntimeError, "mock installer failure"):
                                    setup.main(["--engine", "yue2", "--uv", "uv"])
                            else:
                                setup.main(["--engine", "yue2", "--uv", "uv"])
                            yue_install.assert_called_once()
                            sheetsage_install.assert_not_called()
                        self.assertEqual("UV_CACHE_DIR" in os.environ, original_cache is not None)
                        if original_cache is not None:
                            self.assertEqual(os.environ["UV_CACHE_DIR"], original_cache)

    def test_non_windows_sheetsage2_keeps_legacy_runtime_and_torch_index(self) -> None:
        with tempfile.TemporaryDirectory(prefix="Sheet Sage legacy ") as directory:
            root = Path(directory)
            calls: list[list[str]] = []

            def run(command: list[str], **_: object) -> SimpleNamespace:
                calls.append(command)
                return SimpleNamespace(stdout="", stderr="")

            with patch.object(setup.sys, "platform", "linux"), patch.object(setup.subprocess, "run", side_effect=run):
                setup.install_legacy_sheetsage2("uv", root=root, torch_index="https://torch.example/cu128")

            self.assertEqual(calls[0][1], "venv")
            self.assertEqual(calls[0][2], str(root / ".venv-sheetsage2"))
            self.assertEqual(calls[0][4], "3.11")
            self.assertEqual(calls[1][1], "pip")
            self.assertEqual(calls[1][2], "install")
            self.assertIn("soundfile==0.13.1", calls[1])
            self.assertIn("--extra-index-url", calls[1])
            self.assertIn("https://torch.example/cu128", calls[1])

    def test_managed_windows_setup_requires_supported_uv_and_uses_hashed_copy_sync(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "uv 0.13.5"):
            with patch.object(setup, "_uv_version", return_value=(0, 13, 4)):
                setup._select_uv("old-uv", require_managed_minimum=True)
        with patch.object(setup, "_uv_version", return_value=(0, 13, 5)):
            self.assertEqual(setup._select_uv("new-uv", require_managed_minimum=True), "new-uv")

        with tempfile.TemporaryDirectory(prefix="Sheet Sage setup ") as directory:
            root = Path(directory)
            base, environment, lock = sheetsage2_windows_paths(root)
            base_python = base / "python.exe"
            environment_python = environment / "Scripts" / "python.exe"
            lock.parent.mkdir(parents=True)
            lock.write_text((ROOT / "requirements" / lock.name).read_text(encoding="utf-8"), encoding="utf-8")
            commands: list[list[str]] = []

            def run(command: list[str], **kwargs: object) -> SimpleNamespace:
                commands.append(command)
                if command[1:3] == ["python", "install"]:
                    self.assertEqual(kwargs["env"]["UV_PYTHON_CPYTHON_BUILD"], "20261021")
                    base_python.parent.mkdir(parents=True)
                    (base_python.parent / "BUILD").write_text("20261021\n", encoding="ascii")
                    base_python.write_bytes(b"mock base")
                    return SimpleNamespace(stdout="", stderr="")
                if command[0] == str(base_python):
                    return self.identity_result(base)
                if command[1:2] == ["venv"]:
                    environment_python.parent.mkdir(parents=True)
                    environment_python.write_bytes(b"mock env")
                    return SimpleNamespace(stdout="", stderr="")
                if command[0] == str(environment_python):
                    return self.identity_result(base)
                return SimpleNamespace(stdout="", stderr="")

            with patch.dict(os.environ, {"UV_PYTHON_CPYTHON_BUILD": "parent-pin"}), \
                 patch.object(setup, "SHEETSAGE2_BASE_PYTHON_SHA256", setup.hashlib.sha256(b"mock base").hexdigest()), \
                 patch.object(setup.subprocess, "run", side_effect=run):
                setup.install_windows_sheetsage2("uv with spaces", root=root)
                self.assertEqual(os.environ["UV_PYTHON_CPYTHON_BUILD"], "parent-pin")

            python_install = next(command for command in commands if command[1:3] == ["python", "install"])
            self.assertIn(str(base.parent), python_install)
            self.assertIn("--no-registry", python_install)
            self.assertIn("--no-config", python_install)
            create_venv = next(command for command in commands if "venv" in command)
            self.assertEqual(create_venv[0], "uv with spaces")
            self.assertIn(str(base_python), create_venv)
            sync = next(command for command in commands if "sync" in command)
            self.assertIn("--require-hashes", sync)
            self.assertIn("--require-build-hashes", sync)
            self.assertIn("copy", sync)
            self.assertIn("cu128", sync)
            self.assertIn("unsafe-best-match", sync)
            self.assertEqual(sync[0], "uv with spaces")
            self.assertIn(str(lock), sync)
            binary_only = [sync[index + 1] for index, value in enumerate(sync[:-1]) if value == "--only-binary"]
            lock_packages = {
                re.sub(r"[-_.]+", "-", match.group(1)).lower()
                for line in lock.read_text(encoding="utf-8").splitlines()
                if (match := re.match(r"^([A-Za-z0-9_.-]+)==", line))
            }
            self.assertEqual(len(lock_packages), 39)
            self.assertEqual(len(binary_only), 38)
            self.assertEqual(set(binary_only), lock_packages - {"pretty-midi"})
            self.assertEqual(setup.SHEETSAGE2_SOURCE_BUILD_ALLOWLIST, {"pretty-midi": "0.2.10"})

    @unittest.skipUnless(os.name == "nt", "Windows SheetSage2 command validation")
    def test_uv_accepts_exact_wheel_only_sync_policy_without_changes(self) -> None:
        uv = os.getenv("SHEETSAGE2_TEST_UV")
        if not uv:
            self.skipTest("set SHEETSAGE2_TEST_UV to the selected supported uv executable")
        self.assertGreaterEqual(setup._uv_version(uv), setup.MIN_MANAGED_UV_VERSION)
        _, environment, lock = sheetsage2_windows_paths(ROOT)
        python = environment / "Scripts" / "python.exe"
        self.assertTrue(python.is_file())
        command = setup.windows_sheetsage2_sync_command(uv, python, lock)
        command.extend(("--check", "--no-progress"))
        child_env = os.environ.copy()
        child_env.setdefault("UV_CACHE_DIR", str(ROOT / ".cache/uv"))
        child_env.update({"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""})
        result = subprocess.run(command, capture_output=True, text=True, env=child_env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
