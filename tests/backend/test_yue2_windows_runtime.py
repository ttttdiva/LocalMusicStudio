"""Isolated Windows YuE2 setup and runtime-selection contracts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.composition import runtime
from backend.composition.runtime_paths import yue2_windows_paths
from backend.engine_contracts import RuntimeProfile
from backend.worker_supervisor import WorkerUnavailableError


_setup_spec = importlib.util.spec_from_file_location("setup_yue2_windows_under_test", ROOT / "scripts" / "setup_yue2.py")
assert _setup_spec and _setup_spec.loader
setup = importlib.util.module_from_spec(_setup_spec)
_setup_spec.loader.exec_module(setup)


def profile(*, profile_id: str = "yue2.cuda", environment: Path, python_executable: Path | None = None) -> RuntimeProfile:
    return RuntimeProfile(
        id=profile_id,
        engine_id="yue2",
        adapter_id="yue2.native",
        device_family="cuda",
        device="cuda:0",
        dtype="bfloat16",
        memory_mode="full",
        execution_mode="subprocess",
        runtime_kind="yue2",
        environment=str(environment),
        python_executable=str(python_executable) if python_executable else None,
        resource_class="gpu",
        max_concurrency=1,
        exclusive_device=True,
    )


class Yue2WindowsRuntimeTests(unittest.TestCase):
    def make_runtime(self, root: Path) -> tuple[Path, Path, Path, Path, Path]:
        base, environment, lock = yue2_windows_paths(root)
        base.mkdir(parents=True)
        (base / "BUILD").write_text("20261021\n", encoding="ascii")
        base_python = base / "python.exe"
        base_python.write_bytes(b"mock pinned base")
        managed_python = environment / "Scripts" / "python.exe"
        managed_python.parent.mkdir(parents=True)
        managed_python.write_bytes(b"mock managed interpreter")
        return base, environment, lock, base_python, managed_python

    @staticmethod
    def identity(
        base: Path,
        version: str = "3.11.17",
        implementation: str = "cpython",
        build: str | None = "Oct 21 2026 17:46:24",
    ) -> SimpleNamespace:
        payload = {"version": version, "implementation": implementation, "base_prefix": str(base)}
        if build is not None:
            payload["build"] = build
        return SimpleNamespace(
            stdout=json.dumps(payload),
            stderr="",
        )

    def test_registration_selects_managed_yue2_and_keeps_sheetsage2_default(self) -> None:
        from backend.engines.yue2 import build_yue_registrations

        with tempfile.TemporaryDirectory(prefix="YuE2 registration with spaces ") as directory:
            root = Path(directory)
            _, environment, _ = yue2_windows_paths(root)
            with patch.dict(os.environ, {"YUE2_WORKER_ENV": "", "SHEETSAGE2_WORKER_ENV": ""}), \
                 patch("backend.engines.yue2.repo_root", return_value=root):
                registrations = {item.definition.id: item for item in build_yue_registrations()}
            if os.name == "nt":
                self.assertEqual(Path(registrations["yue2"].runtime_profile.environment), environment)
                self.assertNotEqual(
                    Path(registrations["yue2"].runtime_profile.environment),
                    Path(registrations["sheetsage2"].runtime_profile.environment),
                )
            else:
                self.assertEqual(Path(registrations["yue2"].runtime_profile.environment), root / ".venv-yue2")

    def test_canonical_legacy_profile_translates_only_exact_default_pair(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 canonical legacy ") as directory:
            root = Path(directory)
            base, managed, _, base_python, managed_python = self.make_runtime(root)
            old_environment = root / ".venv-yue2"
            old_python = old_environment / "Scripts" / "python.exe"
            parent_values = {
                key: os.environ.get(key)
                for key in ("CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE", "HF_HUB_OFFLINE")
            }

            def verify(command: list[str], **kwargs: object) -> SimpleNamespace:
                self.assertEqual(Path(command[0]), managed_python)
                self.assertIn("-I", command)
                self.assertIn("-B", command)
                child_env = kwargs["env"]
                self.assertEqual(child_env["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(child_env["PYTHONDONTWRITEBYTECODE"], "1")
                self.assertEqual(child_env["HF_HUB_OFFLINE"], "1")
                for key, value in parent_values.items():
                    self.assertEqual(os.environ.get(key), value)
                return self.identity(base)

            with patch.dict(os.environ, {"YUE2_WORKER_ENV": ""}), \
                 patch.object(runtime, "MANAGED_WINDOWS_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                 patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime.subprocess, "run", side_effect=verify), \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda selected, **_: selected):
                for old_executable in (None, old_python):
                    with self.subTest(old_executable=old_executable):
                        selected = profile(environment=old_environment, python_executable=old_executable)
                        result = runtime.yue_worker_factory(selected)
                        self.assertEqual(Path(result.environment), managed)
                        self.assertEqual(Path(result.python_executable), managed_python)

            self.assertTrue(base_python.is_file())

    def test_custom_override_is_kept_and_mismatches_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 custom environment ") as directory:
            root = Path(directory)
            custom = root / "custom worker env"
            custom_python = custom / "Scripts" / "python.exe"
            custom_python.parent.mkdir(parents=True)
            custom_python.write_bytes(b"mock custom interpreter")
            selected = profile(environment=custom)
            with patch.dict(os.environ, {"YUE2_WORKER_ENV": str(custom)}), \
                 patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime.subprocess, "run", side_effect=AssertionError("custom path must be unchanged")), \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                result = runtime.yue_worker_factory(selected)
            self.assertEqual(Path(result.environment), custom)
            self.assertEqual(Path(result.python_executable), custom_python)

            legacy = root / ".venv-yue2"
            unrelated_profile = profile(profile_id="yue2.custom", environment=legacy)
            wrong_interpreter_profile = profile(environment=legacy, python_executable=root / "external-python.exe")
            with patch.dict(os.environ, {}, clear=True), patch.object(runtime, "repo_root", return_value=root):
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(unrelated_profile)
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(wrong_interpreter_profile)
                with patch.dict(os.environ, {"YUE2_WORKER_ENV": str(custom)}):
                    with self.assertRaises(WorkerUnavailableError):
                        runtime.yue_worker_factory(profile(environment=legacy))

    def test_missing_wrong_version_wrong_base_or_wrong_base_hash_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 fail closed ") as directory:
            root = Path(directory)
            base, managed, _, base_python, managed_python = self.make_runtime(root)
            selected = profile(environment=managed)
            with patch.object(runtime, "repo_root", return_value=root), \
                 patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                managed_python.unlink()
                with self.assertRaises(WorkerUnavailableError):
                    runtime.yue_worker_factory(selected)
                managed_python.write_bytes(b"mock managed interpreter")
                with patch.object(runtime, "MANAGED_WINDOWS_PYTHON_SHA256", "0" * 64):
                    with self.assertRaises(WorkerUnavailableError):
                        runtime.yue_worker_factory(selected)

                expected_digest = hashlib.sha256(b"mock pinned base").hexdigest()
                for result in (
                    self.identity(base, version="3.11.14"),
                    self.identity(root / "wrong-base"),
                    self.identity(base, implementation="pypy"),
                    self.identity(base, build="Oct 20 2026 17:46:24"),
                    self.identity(base, build=None),
                ):
                    with self.subTest(identity=result.stdout), \
                         patch.object(runtime, "MANAGED_WINDOWS_PYTHON_SHA256", expected_digest), \
                         patch.object(runtime.subprocess, "run", return_value=result):
                        with self.assertRaises(WorkerUnavailableError):
                            runtime.yue_worker_factory(selected)
            self.assertTrue(base_python.is_file())

    def test_factory_requires_exact_readable_base_build_marker(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 factory BUILD marker ") as directory:
            root = Path(directory)
            base, managed, _, base_python, _ = self.make_runtime(root)
            selected = profile(environment=managed)
            expected_digest = hashlib.sha256(b"mock pinned base").hexdigest()
            marker_path = base / "BUILD"
            for marker_state in ("missing", "wrong", "unreadable"):
                with self.subTest(marker_state=marker_state):
                    if marker_path.is_dir():
                        marker_path.rmdir()
                    elif marker_path.exists():
                        marker_path.unlink()
                    if marker_state == "wrong":
                        marker_path.write_text("20261020\n", encoding="ascii")
                    elif marker_state == "unreadable":
                        marker_path.mkdir()
                    with patch.object(runtime, "repo_root", return_value=root), \
                         patch.object(runtime, "MANAGED_WINDOWS_PYTHON_SHA256", expected_digest), \
                         patch.object(runtime, "subprocess") as subprocess_mock, \
                         patch.object(runtime, "WorkerSupervisor", side_effect=lambda value, **_: value):
                        with self.assertRaises(WorkerUnavailableError):
                            runtime.yue_worker_factory(selected)
                        subprocess_mock.run.assert_not_called()
            self.assertTrue(base_python.is_file())

    def test_installer_reuses_existing_base_without_calling_installer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 setup with spaces ") as directory:
            root = Path(directory)
            base, environment, lock, base_python, managed_python = self.make_runtime(root)
            lock.parent.mkdir(parents=True)
            lock.write_bytes((ROOT / "requirements" / "yue2-win-py31117-wheels.lock").read_bytes())
            calls: list[list[str]] = []

            def run(command: list[str], **_: object) -> SimpleNamespace:
                calls.append(command)
                if command[0] == str(base_python):
                    return self.identity(base)
                if command[0] == str(managed_python):
                    return self.identity(base)
                return SimpleNamespace(stdout="", stderr="")

            with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                 patch.object(setup.subprocess, "run", side_effect=run):
                setup.install_windows_yue2("uv selected", root=root)

            self.assertEqual(len(calls), 3)
            self.assertFalse(any(command[1:3] == ["python", "install"] for command in calls))
            self.assertEqual(calls[-1], setup.windows_yue2_sync_command("uv selected", managed_python, lock))
            self.assertEqual(calls[0][0], str(base_python))
            self.assertIn("--require-hashes", calls[-1])
            self.assertIn("--only-binary", calls[-1])
            self.assertIn(":all:", calls[-1])
            self.assertIn("--link-mode", calls[-1])
            self.assertIn("copy", calls[-1])
            self.assertIn("cu128", calls[-1])
            self.assertIn("unsafe-best-match", calls[-1])
            self.assertNotIn("--no-build", calls[-1])
            self.assertEqual(base, yue2_windows_paths(root)[0])

    def test_installer_fails_closed_for_incomplete_or_wrong_existing_base(self) -> None:
        for existing_python in (None, b"wrong existing base"):
            with self.subTest(existing_python=existing_python), tempfile.TemporaryDirectory(prefix="YuE2 invalid base ") as directory:
                root = Path(directory)
                base, _, _ = yue2_windows_paths(root)
                base.mkdir(parents=True)
                (base / "BUILD").write_text("20261021\n", encoding="ascii")
                if existing_python is not None:
                    (base / "python.exe").write_bytes(existing_python)
                with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                     patch.object(setup.subprocess, "run") as run:
                    expected = "incomplete" if existing_python is None else "checksum"
                    with self.assertRaisesRegex(RuntimeError, expected):
                        setup.install_windows_yue2("uv selected", root=root)
                run.assert_not_called()

    def test_installer_fails_closed_for_missing_wrong_or_unreadable_existing_build_marker(self) -> None:
        for marker_state in ("missing", "wrong", "unreadable"):
            with self.subTest(marker_state=marker_state), tempfile.TemporaryDirectory(prefix="YuE2 invalid BUILD ") as directory:
                root = Path(directory)
                base, _, _ = yue2_windows_paths(root)
                base.mkdir(parents=True)
                (base / "python.exe").write_bytes(b"mock pinned base")
                marker_path = base / "BUILD"
                if marker_state == "wrong":
                    marker_path.write_text("20261020\n", encoding="ascii")
                elif marker_state == "unreadable":
                    marker_path.mkdir()
                with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                     patch.object(setup.subprocess, "run") as run:
                    with self.assertRaisesRegex(RuntimeError, "BUILD marker"):
                        setup.install_windows_yue2("uv selected", root=root)
                run.assert_not_called()

    def test_cold_setup_rejects_missing_wrong_or_unreadable_build_marker(self) -> None:
        for marker_state in ("missing", "wrong", "unreadable"):
            with self.subTest(marker_state=marker_state), tempfile.TemporaryDirectory(prefix="YuE2 cold invalid BUILD ") as directory:
                root = Path(directory)
                base, _, _ = yue2_windows_paths(root)
                base_python = base / "python.exe"
                commands: list[list[str]] = []

                def run(command: list[str], **_: object) -> SimpleNamespace:
                    commands.append(command)
                    if command[1:3] != ["python", "install"]:
                        self.fail("base BUILD validation must finish before identity or venv commands")
                    base.mkdir(parents=True)
                    base_python.write_bytes(b"mock pinned base")
                    marker_path = base / "BUILD"
                    if marker_state == "wrong":
                        marker_path.write_text("20261020\n", encoding="ascii")
                    elif marker_state == "unreadable":
                        marker_path.mkdir()
                    return SimpleNamespace(stdout="", stderr="")

                with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                     patch.object(setup.subprocess, "run", side_effect=run):
                    with self.assertRaisesRegex(RuntimeError, "BUILD marker"):
                        setup.install_windows_yue2("uv selected", root=root)
                self.assertEqual(len(commands), 1)
                self.assertEqual(commands[0][1:3], ["python", "install"])

    def test_cold_setup_installs_only_missing_base_before_validating_then_creating_venv(self) -> None:
        expected_hash = hashlib.sha256(b"mock pinned base").hexdigest()
        for parent_marker in (None, "parent-build-marker"):
            for fail_install in (False, True):
                with self.subTest(parent_marker=parent_marker, fail_install=fail_install), tempfile.TemporaryDirectory(prefix="YuE2 cold setup ") as directory:
                    root = Path(directory)
                    base, environment, lock = yue2_windows_paths(root)
                    base_python = base / "python.exe"
                    managed_python = environment / "Scripts" / "python.exe"
                    lock.parent.mkdir(parents=True)
                    lock.write_bytes((ROOT / "requirements" / "yue2-win-py31117-wheels.lock").read_bytes())
                    events: list[str] = []

                    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
                        if command[1:3] == ["python", "install"]:
                            events.append("installer")
                            self.assertEqual(
                                command,
                                ["uv selected", "python", "install", "3.11.17", "--install-dir", str(base.parent),
                                 "--no-bin", "--no-registry", "--no-config"],
                            )
                            self.assertEqual(kwargs["env"]["UV_PYTHON_CPYTHON_BUILD"], "20261021")
                            self.assertEqual(os.environ.get("UV_PYTHON_CPYTHON_BUILD"), parent_marker)
                            if fail_install:
                                events.append("installer_failure")
                                raise RuntimeError("mock uv installer failure")
                            base.mkdir(parents=True)
                            (base / "BUILD").write_text("20261021\n", encoding="ascii")
                            base_python.write_bytes(b"mock pinned base")
                            return SimpleNamespace(stdout="", stderr="")
                        if command[0] == str(base_python):
                            events.append("base_identity")
                            return self.identity(base)
                        if command[1:2] == ["venv"]:
                            events.append("venv")
                            managed_python.parent.mkdir(parents=True)
                            managed_python.write_bytes(b"mock managed interpreter")
                            return SimpleNamespace(stdout="", stderr="")
                        if command[0] == str(managed_python):
                            events.append("environment_identity")
                            return self.identity(base)
                        events.append("sync")
                        return SimpleNamespace(stdout="", stderr="")

                    initial = {} if parent_marker is None else {"UV_PYTHON_CPYTHON_BUILD": parent_marker}
                    with patch.dict(os.environ, initial, clear=True), \
                         patch.object(setup, "YUE2_BASE_PYTHON_SHA256", expected_hash), \
                         patch.object(setup.subprocess, "run", side_effect=run):
                        if fail_install:
                            with self.assertRaisesRegex(RuntimeError, "mock uv installer failure"):
                                setup.install_windows_yue2("uv selected", root=root)
                        else:
                            setup.install_windows_yue2("uv selected", root=root)
                        self.assertEqual(os.environ.get("UV_PYTHON_CPYTHON_BUILD"), parent_marker)
                        self.assertEqual("UV_PYTHON_CPYTHON_BUILD" in os.environ, parent_marker is not None)

                    expected_events = ["installer", "installer_failure"] if fail_install else [
                        "installer", "base_identity", "venv", "environment_identity", "sync"
                    ]
                    self.assertEqual(events, expected_events)

    def test_cold_setup_rejects_bad_or_missing_build_before_creating_venv(self) -> None:
        for build in ("Oct 20 2026 17:46:24", None):
            with self.subTest(build=build), tempfile.TemporaryDirectory(prefix="YuE2 bad cold build ") as directory:
                root = Path(directory)
                base, environment, lock = yue2_windows_paths(root)
                base_python = base / "python.exe"
                managed_python = environment / "Scripts" / "python.exe"
                lock.parent.mkdir(parents=True)
                lock.write_bytes((ROOT / "requirements" / "yue2-win-py31117-wheels.lock").read_bytes())
                commands: list[list[str]] = []

                def run(command: list[str], **_: object) -> SimpleNamespace:
                    commands.append(command)
                    if command[1:3] == ["python", "install"]:
                        base.mkdir(parents=True)
                        (base / "BUILD").write_text("20261021\n", encoding="ascii")
                        base_python.write_bytes(b"mock pinned base")
                        return SimpleNamespace(stdout="", stderr="")
                    if command[0] == str(base_python):
                        return self.identity(base, build=build)
                    if command[1:2] == ["venv"]:
                        self.fail("venv creation must wait until base BUILD validation succeeds")
                    return SimpleNamespace(stdout="", stderr="")

                with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                     patch.object(setup.subprocess, "run", side_effect=run):
                    with self.assertRaisesRegex(RuntimeError, "build 20261021"):
                        setup.install_windows_yue2("uv selected", root=root)
                self.assertFalse(any(command[1:2] == ["venv"] for command in commands))

    def test_cold_setup_rejects_bad_download_hash_before_identity_or_venv(self) -> None:
        with tempfile.TemporaryDirectory(prefix="YuE2 cold bad hash ") as directory:
            root = Path(directory)
            base, _, _ = yue2_windows_paths(root)
            base_python = base / "python.exe"
            commands: list[list[str]] = []

            def run(command: list[str], **_: object) -> SimpleNamespace:
                commands.append(command)
                if command[1:3] == ["python", "install"]:
                    base.mkdir(parents=True)
                    (base / "BUILD").write_text("20261021\n", encoding="ascii")
                    base_python.write_bytes(b"wrong installer output")
                    return SimpleNamespace(stdout="", stderr="")
                self.fail("bad base hash must be rejected before identity or venv commands")

            with patch.object(setup, "YUE2_BASE_PYTHON_SHA256", hashlib.sha256(b"mock pinned base").hexdigest()), \
                 patch.object(setup.subprocess, "run", side_effect=run):
                with self.assertRaisesRegex(RuntimeError, "checksum"):
                    setup.install_windows_yue2("uv selected", root=root)
            self.assertEqual(len(commands), 1)
            self.assertEqual(commands[0][1:3], ["python", "install"])

    def test_setup_main_selects_managed_windows_route_and_restores_cache(self) -> None:
        with self.assertRaises(SystemExit):
            setup.build_parser().parse_args([])
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(setup, "_select_uv", return_value="uv selected"), \
             patch.object(setup, "install_windows_yue2") as managed, \
             patch.object(setup, "install_legacy_yue2") as legacy:
            setup.main(["--engine", "yue2", "--uv", "uv selected"])
            if os.name == "nt":
                managed.assert_called_once_with("uv selected", root=setup.ROOT)
                legacy.assert_not_called()
            else:
                legacy.assert_called_once_with("uv selected", root=setup.ROOT, torch_index=setup.DEFAULT_TORCH_INDEX)
                managed.assert_not_called()
            self.assertNotIn("UV_CACHE_DIR", os.environ)

    def test_non_windows_setup_keeps_legacy_venv_with_mocked_wheel_download(self) -> None:
        fixture_bytes = b"unit-test YuE2 wheel payload; installer subprocess is mocked"
        fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()
        self.assertEqual(setup.YUE2_WHEEL_SHA256, "8801e2c0d969db02df78d2994150b4ccd86077d87c24fdb8509b1f6f31462641")
        self.assertEqual(setup.REVISION, "29b3558dd46954a0cd9021dc76d5c91864a0f1c7")
        with tempfile.TemporaryDirectory(prefix="YuE2 legacy Linux contract ") as directory:
            root = Path(directory)
            calls: list[list[str]] = []

            def mock_download(url: str, filename: str) -> tuple[str, object]:
                self.assertEqual(
                    url,
                    "https://huggingface.co/m-a-p/YuE2-3B/resolve/"
                    "29b3558dd46954a0cd9021dc76d5c91864a0f1c7/yue2_infer-0.1.5-py3-none-any.whl",
                )
                Path(filename).write_bytes(fixture_bytes)
                return filename, None

            def run(command: list[str], **_: object) -> SimpleNamespace:
                calls.append(command)
                return SimpleNamespace(stdout="", stderr="")

            with patch.object(setup.sys, "platform", "linux"), \
                 patch.object(setup.urllib.request, "urlretrieve", side_effect=mock_download), \
                 patch.object(setup, "YUE2_WHEEL_SHA256", fixture_sha256), \
                 patch.object(setup.subprocess, "run", side_effect=run):
                setup.install_legacy_yue2("uv", root=root, torch_index="https://torch.example/cu128")
            self.assertEqual(calls[0][1], "venv")
            self.assertEqual(calls[0][2], str(root / ".venv-yue2"))
            self.assertEqual(calls[0][4], "3.11")
            self.assertEqual(calls[1][1:3], ["pip", "install"])
            self.assertEqual(Path(calls[1][5]).read_bytes(), fixture_bytes)
            self.assertIn("--extra-index-url", calls[1])
            self.assertIn("https://torch.example/cu128", calls[1])

    @unittest.skipUnless(os.name == "nt", "Windows YuE2 command validation")
    def test_uv_accepts_hashed_wheel_only_sync_without_changes(self) -> None:
        uv = os.getenv("YUE2_TEST_UV")
        if not uv:
            self.skipTest("set YUE2_TEST_UV to the selected supported uv executable")
        self.assertGreaterEqual(setup._uv_version(uv), setup.MIN_MANAGED_UV_VERSION)
        _, environment, lock = yue2_windows_paths(ROOT)
        python = environment / "Scripts" / "python.exe"
        self.assertTrue(python.is_file())
        command = setup.windows_yue2_sync_command(uv, python, lock)
        command.extend(("--check", "--no-progress"))
        child_env = os.environ.copy()
        child_env.setdefault("UV_CACHE_DIR", str(ROOT / ".cache/uv"))
        child_env.update({"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"})
        result = subprocess.run(command, capture_output=True, text=True, env=child_env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
