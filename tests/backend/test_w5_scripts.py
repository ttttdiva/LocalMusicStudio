"""Static safety checks for the ACE-Step worker setup surface.

These tests intentionally do not create a virtualenv, clone upstream source,
install packages, or download model weights.  The production CUDA worker is
covered by its own runtime tests; this file protects the reproducibility and
operator-safety contract of the setup helpers.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "requirements-acestep-worker.txt"
POWERSHELL = ROOT / "scripts" / "setup_acestep_env.ps1"
CMD = ROOT / "scripts" / "setup_acestep_env.bat"
DOC = ROOT / "docs" / "w5-ace-step.md"
NOTICES = ROOT / "THIRD_PARTY_NOTICES.md"

SOURCE_REVISION = "dce621408bee8c31b4fcf4811682eb9359e1bc94"
XL_REVISION = "d06de46b4622f781cf07f4a013a67d591ca52819"
LM_REVISION = "0a3ec94b557aea7d508da38b31cfe7341f6ff737"


def _non_comment_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_manifest_contains_immutable_source_and_model_pins() -> None:
    text = REQUIREMENTS.read_text(encoding="utf-8")
    assert "https://github.com/ACE-Step/ACE-Step-1.5.git" in text
    assert SOURCE_REVISION in text
    assert "ACE-Step/acestep-v15-xl-sft" in text
    assert XL_REVISION in text
    assert "ACE-Step/acestep-5Hz-lm-4B" in text
    assert LM_REVISION in text


def test_manifest_has_no_optional_server_dependency_or_implicit_torch_wheel() -> None:
    lines = _non_comment_lines(REQUIREMENTS)
    # The ACE source has optional server implementations, but this worker is
    # deliberately native-PyTorch only.  Keep the check on requirement names,
    # not prose comments, so the manifest can explain its safety policy.
    assert not any(re.match(r"^(?:vllm|nano[-_]vllm)(?:\s|[<>=@;]|$)", line, re.I) for line in lines)
    assert not any(re.match(r"^torch(?:\s|[<>=@;]|$)", line, re.I) for line in lines)


def test_powershell_setup_is_relative_pinned_and_non_downloading() -> None:
    text = POWERSHELL.read_text(encoding="utf-8")
    assert "$SourceRevision = \"" + SOURCE_REVISION + "\"" in text
    assert "$XlModelRevision = \"" + XL_REVISION + "\"" in text
    assert "$LmModelRevision = \"" + LM_REVISION + "\"" in text
    assert "$WorkerEnv = \".venv-acestep\"" in text
    assert "ACESTEP_LM_BACKEND = \"pt\"" in text
    assert "--no-deps" in text
    assert "IsPathRooted" in text
    assert "Where-Object { $_ -eq \"\" -or $_ -eq \".\" -or $_ -eq \"..\" }" in text
    # No command in this helper is allowed to fetch model weights.  Source
    # checkout and package installation remain explicit and reviewable.
    assert "snapshot_download" not in text
    assert "acestep-download" not in text
    assert "download_model" not in text


def test_cmd_wrapper_translates_dry_run_and_help_without_machine_paths() -> None:
    text = CMD.read_text(encoding="utf-8")
    assert "setup_acestep_env.ps1" in text
    assert "-DryRun %*" in text
    assert "-Help %*" in text
    assert "%~dp0" in text
    assert "D:\\" not in text


def test_w5_docs_and_notices_expose_identity_and_manual_download_boundary() -> None:
    docs = DOC.read_text(encoding="utf-8")
    notices = NOTICES.read_text(encoding="utf-8")
    for value in (SOURCE_REVISION, XL_REVISION, LM_REVISION, ".venv-acestep", "ACESTEP_LM_BACKEND"):
        assert value in docs
    assert "does **not** download model weights" in docs.lower()
    assert "-CheckModels" in docs
    assert SOURCE_REVISION in notices
    assert XL_REVISION in notices
    assert LM_REVISION in notices
    assert "MIT" in notices


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell is not installed")
def test_powershell_dry_run_has_no_side_effects(tmp_path: Path) -> None:
    """The dry-run path must exit before Python, Git, or filesystem writes."""

    relative_env = f".runtime-test-w5-{tmp_path.name}"
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-File",
            str(POWERSHELL),
            "-DryRun",
            "-WorkerEnv",
            relative_env,
            "-SourceDir",
            f".cache/{relative_env}",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "Dry run" in output
    assert SOURCE_REVISION in output
    assert "Model download: never performed" in output
    assert not (ROOT / relative_env).exists()
    assert not (ROOT / ".cache" / relative_env).exists()
