# W5 ACE-Step 1.5 worker

W5 adds ACE-Step 1.5 as the first materially different local music engine
alongside MiniMax Music 3.  ACE runs behind the existing process boundary; the
control plane does not import ACE or its machine-learning packages.  A broken
ACE process can therefore be restarted without taking down the API or the
MiniMax worker.

## Immutable identities

The catalog stores these identities separately.  A model installation may be
replaced only by registering a new revision; an observed revision is recorded
from the worker and never overwrites the selected pin.

| Item | Value |
| --- | --- |
| Engine | `ace-step-1.5` |
| Runtime profile | `ace-step-1.5.cuda-bfloat16` |
| Runtime adapter | `ace-step-1.5.native` |
| Runtime kind | `ace-step-1.5` |
| Worker environment | `.venv-acestep` (repository-relative) |
| Upstream source | `https://github.com/ACE-Step/ACE-Step-1.5.git` |
| Source revision | `dce621408bee8c31b4fcf4811682eb9359e1bc94` |
| XL DiT model | `ACE-Step/acestep-v15-xl-sft` |
| XL model revision | `d06de46b4622f781cf07f4a013a67d591ca52819` |
| 4B LM model | `ACE-Step/acestep-5Hz-lm-4B` |
| LM model revision | `0a3ec94b557aea7d508da38b31cfe7341f6ff737` |
| LM backend | `pt` (native PyTorch) |

The ACE source is MIT licensed.  Model terms remain those published with the
two Hugging Face model repositories; this project does not redistribute model
weights.  See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Prerequisites

* Windows PowerShell 5+ or PowerShell 7, Git, and Python **3.11 or 3.12**.
  The upstream project currently declares that Python range.
* A CUDA-enabled PyTorch wheel selected for the local NVIDIA driver.  The
  setup helper deliberately omits PyTorch and never replaces or downgrades an
  existing installation.  Install the wheel explicitly in `.venv-acestep`
  using the command from the [official PyTorch selector](https://pytorch.org/get-started/locally/).
* Local copies of the XL DiT and 4B LM model directories.  XL generally needs
  at least 12 GB VRAM with offload (20 GB is a comfortable full-GPU target).

## Reproducible setup (Windows)

Preview every action first; dry run does not create directories, clone source,
install packages, or contact a model host:

```powershell
pwsh -NoProfile -File scripts/setup_acestep_env.ps1 -DryRun
# or
scripts\setup_acestep_env.bat --dry-run
```

Run the setup after reviewing the output:

```powershell
pwsh -NoProfile -File scripts/setup_acestep_env.ps1
# cmd.exe wrapper:
scripts\setup_acestep_env.bat
```

The helper performs only the following deterministic actions:

1. Create `.venv-acestep` (or the validated relative `-WorkerEnv` path).
2. Install the explicit, no-dependency worker manifest from
   [`requirements-acestep-worker.txt`](../requirements-acestep-worker.txt).
3. Clone/fetch the ACE-Step source into `.cache/acestep-source` (or the
   validated relative `-SourceDir` path), check out the exact source revision,
   and install it editable with `--no-deps`.
4. Check whether the requested local model directories exist and print an
   actionable warning when they do not.

It does **not** download model weights.  To make a missing-model failure
explicit, use `-CheckModels`; this validates the paths and exits non-zero but
still never downloads anything:

```powershell
pwsh -NoProfile -File scripts/setup_acestep_env.ps1 -CheckModels
```

The source and worker paths must remain below the repository.  Absolute paths,
UNC paths, `.`/`..` traversal, and empty path segments are rejected so a
durable runtime profile cannot capture an unsafe location.  Model weights are
allowed outside the checkout and are configured independently:

```powershell
$env:ACESTEP_XL_MODEL_PATH = 'models\ACE-Step1.5\acestep-v15-xl-sft'
$env:ACESTEP_LM_MODEL_PATH = 'models\ACE-Step1.5\acestep-5Hz-lm-4B'
```

If unset, those two paths are the defaults shown above.  `ACESTEP_WORKER_ENV`
(`.venv-acestep` by default) and `ACESTEP_SOURCE_DIR`
(`.cache/acestep-source` by default) are repository-relative overrides.

The worker process sets `ACESTEP_LM_BACKEND=pt` (native PyTorch).  Keep that
value when launching an ACE process manually; the setup helper also sets it
temporarily while installing the editable source and never writes a global
machine environment variable.

## Obtaining model files manually

Use a separately reviewed download command and preserve the revisions in the
catalog.  For example, with the Hugging Face CLI installed in the worker
environment:

```powershell
.venv-acestep\Scripts\hf.exe download ACE-Step/acestep-v15-xl-sft `
  --revision d06de46b4622f781cf07f4a013a67d591ca52819 `
  --local-dir "$env:ACESTEP_XL_MODEL_PATH"
.venv-acestep\Scripts\hf.exe download ACE-Step/acestep-5Hz-lm-4B `
  --revision 0a3ec94b557aea7d508da38b31cfe7341f6ff737 `
  --local-dir "$env:ACESTEP_LM_MODEL_PATH"
```

Do not point either variable at a mutable `main` checkout.  If a model is
updated, register a new installation/revision and run a fresh smoke test; do
not mutate an existing Run's provenance.

## Verification

After installing the explicit CUDA wheel and local model files:

```powershell
.venv-acestep\Scripts\python.exe -c "import sys, torch, acestep; print(sys.executable); print(torch.__version__, torch.cuda.is_available()); print(acestep.__file__)"
pwsh -NoProfile -File scripts/setup_acestep_env.ps1 -CheckModels
```

The W5 worker handshake records the child `sys.executable`, Python/Torch/CUDA
identity, selected model pins, worker-observed revisions, and effective
compute settings.  A real generation smoke should then exercise load, a
10-second text-to-music request, unload/reload with the same worker identity,
and a second artifact before W5 is considered closed.

## Supported task boundary

The ACE task contract is typed and capability-driven.  Text-to-music is the
baseline W5 path; reference audio, cover, repaint, continuation, extraction,
and other ACE-specific operations are enabled only when the selected profile
advertises the corresponding capability.  Unsupported fields fail validation
instead of being silently ignored.  Input audio is staged and hash-recorded by
the control plane; the worker never receives an arbitrary path from a client.
