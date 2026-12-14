# Third-party notices

This project combines the MiniMax Music 3 model with open-source inference,
audio, web, and frontend packages. These notices are attribution and guidance,
not a relicensing of any model weights or dependency. The original license
text for MiniMax Music 3 is preserved unchanged in [`LICENSE`](LICENSE).

## ACE Music v1 Flash

The ACE Music v1 Flash engine runs the official
[`acemusic` program](https://github.com/ACE-Music/ACE-Music-V1-Flash) (v0.1.0,
Apache License 2.0), installed locally by `scripts/setup_acemusic.py`, with the
official [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
weights under the **ACE Music v1 Flash Community License Agreement** (its
language model is derived from Qwen3.5-2B-Base, Apache License 2.0, Exhibit B).
Neither the program, its Python environment nor the weights are distributed in
this repository. As the license's attribution section requires, the Studio
shows "ACE Music" linked to <https://acemusic.ai> wherever Flash is used.
See [integration details](docs/ACE_MUSIC_FLASH.md).

## YuE2 / SheetSage2

The optional YuE2 composition runtime loads the official
[YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B),
[YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae),
[SheetSage2](https://huggingface.co/m-a-p/SheetSage2), and
[MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) weights,
distributed under CC BY-NC 4.0. Their official LICENSE and third-party notices
are downloaded alongside the pinned files; weights are not distributed in this
repository. The official `yue2-infer` wheel retains its bundled code notices.
See [integration details](docs/YUE2_COMPOSITION.md).

## MiniMax Music 3 model

- Model: [MiniMaxAI/MiniMax-Music3 on Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-Music3)
- Official license file: [MiniMax-Music3 COMMUNITY LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-Music3/raw/main/LICENSE)
- Copyright notice in the original license: **Copyright (c) 2026 MiniMax**

The MiniMax-Music3 COMMUNITY LICENSE grants permission to use, copy, modify,
merge, publish, distribute, sublicense, and provide copies of the Software,
subject to the license conditions. The Software includes the model weights,
parameters, configuration files, inference code, and associated documentation.
The copyright and permission notices must remain in copies or substantial
portions of the Software. Use must comply with applicable law, trade-compliance
requirements, the Acceptable Use Policy in Exhibit A, and third-party
intellectual-property and other rights.

### Commercial and hosted-service requirements

1. A commercial product or service using the Software must prominently display
   **MiniMax-Music3** in its user interface.
2. If the aggregate yearly revenue generated from such products and services by
   the operator and its affiliates exceeds **US$20,000,000**, obtain separate,
   prior written authorization from MiniMax by contacting `api@minimax.io` with
   the exact subject **`MiniMax-Music3 licensing - authorization request`**.
3. Anyone providing a product, service, or hosted service that lets third
   parties generate outputs with the Software must, before availability and
   throughout operation, implement, maintain, test, and periodically review
   reasonable and proportionate technical and organizational safeguards. The
   safeguards must prevent and mitigate access, uses, and outputs that violate
   the license, including infringement, misappropriation, or other violation of
   third-party rights. Safeguards must not knowingly be disabled, materially
   weakened, or circumvented.

The license is provided as-is without warranty. The operator is responsible for
determining whether use, reproduction, modification, performance, display,
distribution, and generated outputs are appropriate and lawful. Review the
complete [Exhibit A Acceptable Use Policy](LICENSE) before operating a hosted
service. The policy includes restrictions on unlawful or rights-infringing use,
harm, safety-guardrail circumvention, exploitation of minors, harmful
misinformation, false engagement, harassment, malware, harmful personal data,
undisclosed machine-generated public content, impersonation, high-risk
decisions, discrimination, violent extremism or terrorism, military use, and
unauthorized professional activity. The policy also requires clear disclosure
when machine-generated content is disseminated in a public environment.

## Model-derived components

The MiniMax license identifies these upstream components. Their licenses remain
with their respective authors and are not replaced by this notice.

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) — Apache License 2.0
- [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) — MIT License
- [descript-audio-codec (DAC)](https://github.com/descriptinc/descript-audio-codec) — MIT License

## ACE-Step 1.5

W5 optionally runs the ACE-Step 1.5 open-weight music engine in its own
process-isolated environment.  The source checkout is fetched from
[ACE-Step/ACE-Step-1.5](https://github.com/ACE-Step/ACE-Step-1.5) at the
immutable revision
`dce621408bee8c31b4fcf4811682eb9359e1bc94` and is licensed under the upstream
MIT license (`Copyright (c) 2026 ACEStep`).  The setup helper installs the
source editable with `--no-deps`; it does not copy source code or model weights
into this repository.

The supported W5 catalog installations reference these public model
repositories and retain their selected revisions in Run provenance:

- [ACE-Step/acestep-v15-xl-sft](https://huggingface.co/ACE-Step/acestep-v15-xl-sft)
  — XL DiT, revision
  `d06de46b4622f781cf07f4a013a67d591ca52819`.
- [ACE-Step/acestep-5Hz-lm-4B](https://huggingface.co/ACE-Step/acestep-5Hz-lm-4B)
  — 4B language model, revision
  `0a3ec94b557aea7d508da38b31cfe7341f6ff737`.

The model repositories publish their own terms and notices; review those
terms before downloading or redistributing weights.  LocalMusicStudio does
not bundle these weights and does not relicense upstream code or artifacts.

## Inference and runtime dependencies

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers) — Apache License 2.0.
  MiniMax Music 3 support is from PR [#14456](https://github.com/huggingface/diffusers/pull/14456),
  pinned here to merge commit `2da7040be1a2e5f2fcbc8b985083342a308f5a86`.
- [PyTorch](https://github.com/pytorch/pytorch) — BSD-style license. The setup scripts do not
  choose or replace a PyTorch CUDA wheel. Install a wheel compatible with the local NVIDIA driver
  from the [official PyTorch selector](https://pytorch.org/get-started/locally/).
- [Hugging Face Transformers](https://github.com/huggingface/transformers) — Apache License 2.0
- [Hugging Face Accelerate](https://github.com/huggingface/accelerate) — Apache License 2.0
- [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) — Apache License 2.0
- [FastAPI](https://github.com/fastapi/fastapi) — MIT License
- [Uvicorn](https://github.com/encode/uvicorn) — BSD 3-Clause License
- [Pydantic](https://github.com/pydantic/pydantic) — MIT License
- [NumPy](https://github.com/numpy/numpy) — BSD 3-Clause License
- [SoundFile](https://github.com/bastibe/python-soundfile) — BSD 3-Clause License
- [React](https://github.com/facebook/react) — MIT License
- [React DOM](https://github.com/facebook/react) — MIT License
- [Vite](https://github.com/vitejs/vite) — MIT License
- [TypeScript](https://github.com/microsoft/TypeScript) — Apache License 2.0
- [Lucide](https://github.com/lucide-icons/lucide) — ISC License

The exact dependency versions installed in a working environment can be
audited with:

```text
python -m pip list --format=freeze
npm --prefix frontend list --all
```

## Application and generated audio

This repository does not relicense MiniMax model weights, upstream code, or
generated audio. Users are responsible for input lyrics and captions, consent
and intellectual-property rights, applicable law, the MiniMax Acceptable Use
Policy, and any disclosure required when publishing machine-generated content.


## AuK audio editor (optional, process-isolated)

- Upstream: https://github.com/Tencent-Hunyuan/AuK
- Integrated source revision: `fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e`.
- Copyright (C) 2026 Tencent. All rights reserved.
- Tencent's AuK source and weights are distributed under its MIT notice:
  https://github.com/Tencent-Hunyuan/AuK/blob/fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e/LICENSE
- The application invokes a separately installed `auk` package; it does not
  vendor model weights. The downloader retains LICENSE/NOTICE files and writes
  immutable model revision / file hash receipts. Preserve the complete upstream
  notices when redistributing any of those materials.

### Qwen2.5-Omni-3B encoder is not covered by AuK's MIT license

This integration also requires `Qwen/Qwen2.5-Omni-3B`, distributed separately under
its **Qwen Research License Agreement**. The published agreement limits its
ordinary grant to non-commercial research/evaluation and requires a separate
license for commercial use. Do not infer unconditional commercial permission
for the combined stack from AuK's MIT license. Review the actual license at the
revision you download; this repository grants no additional rights to it.

Source: https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE

Redistribution of Qwen materials requires its complete agreement and attribution
notice; the model download helper retains those upstream files. Model weights
are not bundled with this application. See [Audio Edit](docs/AUDIO_EDITOR.md)
for the relevant original wording and Japanese translation.

NumPy, SciPy, SoundFile/libsndfile, PyTorch/TorchAudio/TorchVision, Transformers,
Hugging Face Hub, and AuK's other installed dependencies retain their own
licenses. Runtime environment isolation does not replace license compliance.

## ACE Music v1 Flash external audio (optional, experimental)

- [HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer), revision `d189e3634208cdcb0cee6cdfbb458543e5130f43`.
- [HoppouAI/ACE-Music-v1-Flash-Latent-Encoder](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Latent-Encoder), revision `d6ff8ebf313ae48f291c309cd18816bc4b58fd89`.
- Both are independent community model derivatives of ACE Music, under the ACE Music v1 Flash Community License (research, learning and personal projects only; no commercial use). Preserve the downloaded LICENSE and NOTICE files. Based on ACE Music v1 Flash, [acemusic.ai](https://acemusic.ai).
- The optional installer retrieves the separately distributed [ManyOtherFunctions/Yue2-WannabeTokenizer](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer) inference files at revision `093dc3d008601abc2c3ae51eceebf61329805a40`. See its upstream documentation and terms; the source and weights are not vendored.
- The continuation mode reuses the existing `m-a-p/YuE2-Vae` asset, CC BY-NC 4.0. No additional rights are granted by LocalMusicStudio.

See [external-audio documentation](docs/ACE_MUSIC_FLASH_EXTERNAL.md) for installation and limitations.
