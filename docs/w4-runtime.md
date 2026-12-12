# W4 MiniMax worker runtime

W4 moves the production MiniMax Music 3 Diffusers pipeline behind the W3
process boundary.  The FastAPI control plane remains in the repository's
`.venv`; the worker has its own virtual environment and dependency pins.  A
worker crash therefore does not tear down the API process or corrupt the
durable catalog.

## Stable catalog promotion

The code-owned compatibility profile remains
`minimax-music3.cuda-default` with adapter ID `minimax-music3.diffusers`.
Opening a W1/W2 database records additive migration marker **4** and performs
an idempotent promotion for that stable row:

* `execution_mode` becomes `subprocess` and `runtime_kind` becomes
  `minimax-music3` (the worker factory may accept its
  `minimax-music3.diffusers` alias).
* `environment` is a repository-relative path, `.venv-minimax` by default.
* The stable ID, adapter, enabled/default flags, device, dtype, memory mode,
  concurrency/resource limits, and all other user-owned values are retained.
* A disabled row stays disabled.  A deleted row is never recreated; its
  existing catalog tombstone and the promotion marker make that decision
  durable across restarts.
* If a user changed the stable row's adapter ID, promotion is a safe no-op and
  does not silently rewrite the conflict.

The legacy `DomainStore.migration_version` remains `2`, and the public run
wire schema remains version `1`.  Consumers that need the additive level can
read `runtime_migration_version`/`catalog_schema_version` (`4` for W4).

## Repository-relative worker environment

Set `MINIMAX_WORKER_ENV` (or `MINIMAX_WORKER_ENV_PATH`) to a relative
directory below the checkout, for example `envs/minimax`.  Absolute paths,
drive/UNC roots, and `..` traversal are rejected so a durable profile never
captures a machine-specific path.  The worker factory resolves this value
against its repository root when constructing `python.exe`.

On Windows PowerShell:

```powershell
pwsh -NoProfile -File scripts/setup_worker_env.ps1
# or from cmd.exe:
scripts\setup_worker_env.bat
```

Preview actions without creating a virtual environment:

```powershell
pwsh -NoProfile -File scripts/setup_worker_env.ps1 -DryRun
```

The helper creates `.venv-minimax`, installs the shared non-torch dependencies,
and then installs `requirements-worker.txt` with `--no-deps`.  It intentionally
never chooses, replaces, or downgrades PyTorch.  Install a CUDA-enabled torch
wheel selected for the local NVIDIA driver using the command from
[pytorch.org](https://pytorch.org/get-started/locally/) before starting a real
generation worker.  If torch is absent the helper emits an actionable warning
and leaves the environment otherwise reproducible.

## Reproducibility pins

The worker lock manifest keeps the exact integration commit used by MiniMax:

* Model snapshot: `bd348f9c49ea3c1b39f33ace3436f8fad435f24e`
* Diffusers commit:
  `2da7040be1a2e5f2fcbc8b985083342a308f5a86`
* Transformers: `5.9.0`
* Accelerate: `1.14.0`
* Tokenizers: `0.22.1` (the compatible Transformers 5.x wheel)

The model snapshot itself is selected by the stable installation identity and
is never downloaded into the Git checkout.  Keep observed revisions separate
from these pinned values in catalog/provenance records.

The worker handshake and durable runtime-instance identity also record the
actual child `sys.executable` and Python version; the profile's relative
environment remains the control-plane launch selection.

## Runtime ownership

Only the code-owned MiniMax worker factory may launch a subprocess profile.
`runtime_kind=reference` remains test-only and is never activated implicitly by
the control plane.  The factory passes the selected installation location and
runtime profile snapshot to the child, which reports protocol/runtime identity
and staged artifacts back through the W3 JSON-lines protocol.
