# LocalMusicStudio

Local, GPU-powered music generation and editing studio for Windows, with a browser-based interface. No hosted generation service or account is required.

- **ACE Music v1 Flash** — official HTTP runtime integration, live preview, ABC-score covers and retakes.
- **MiniMax Music 3** and **ACE-Step 1.5** — additional generation engines.
- **YuE2 / SheetSage2** — melody-guided generation and audio transcription.
- **AuK** — optional audio-editing engine; project, take and history management.

## Quick start (Windows)

1. Install Python 3.10+, Node.js 20+, Git and a compatible NVIDIA GPU driver.
2. Run `setup.bat` to install the local UI and base dependencies.
3. For ACE Music v1 Flash, run the official-runtime setup and model download commands below from the repository root.
4. Run `start.bat` and open http://127.0.0.1:8000. Select an installed engine and create a project.

```powershell
.venv\Scripts\python.exe scripts\setup_acemusic.py
.venv\Scripts\python.exe -m pip install huggingface_hub
.venv\Scripts\hf.exe download ACE-Music/ACE-Music-V1-Flash --local-dir models/ACE-Music-V1-Flash --include 'config.json' --include 'lm/*' --include 'dit/*' --include 'decoder/*' --include 'drafter/*' --include 'README.md' --include 'LICENSE*'
.venv\Scripts\python.exe scripts\setup_acemusic.py --verify-models
```

See [ACE Music v1 Flash setup and usage](docs/ACE_MUSIC_FLASH.md) for details. Other engines have their own setup and model requirements described below. Model weights, private configurations, generated audio and runtime binaries are not distributed in this repository. ACE Music is available at [acemusic.ai](https://acemusic.ai). Upstream weights and software retain their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE).

**Local use only by default.** The standalone edition has no remote-user authentication; keep the listener on loopback and do not expose it to the public Internet. ACE Flash has been tested on Windows 11 / RTX 5090; other GPUs and platforms are not guaranteed.

---


## ACE Music v1 Flash — 新規作成時の既定エンジン

**Studio → Engine → ACE Music v1 Flash** で、公式 `acemusic` サービス（ローカル HTTP API）を使って
説明文・歌詞・BPM/調/拍子・ABC譜（カバー）から曲を生成し、生成中のライブ試聴、キャンセル、
冒頭を残した再生成（retake）、Take/履歴への保存ができます。公式 Web UI も同じサービス・同じ重みで開けます。
公式ランタイムと BF16 重みが揃っている環境では、エンジンを明示選択していないユーザーの初期選択になります
（既存の選択・履歴はそのまま）。導入は `scripts\setup_acemusic.py`。
[導入・操作・ライフサイクル・制約](docs/ACE_MUSIC_FLASH.md) · Powered by [ACE Music](https://acemusic.ai)

通常の公式生成を維持しながら、外部音源の音響参照カバー・続きの生成を試せる [任意CLI（実験的）](docs/ACE_MUSIC_FLASH_EXTERNAL.md) も利用できます。

## YuE2 — 既存Studioで音楽参照とメロディーから作曲

**Studio → Engine → YuE2** に、ローカル音楽の取込・試聴・参照範囲指定、
SheetSage2による採譜、ピアノロール編集、歌詞からの実生成、比較・保存・再利用を追加しました。
参照は編集可能なメロディーのABC譜としてYuE2へ渡します。声質・音色のコピーではありません。
必要な4モデルを取得・検証するスクリプトと、既存エンジンを変更しない専用環境を提供します。
[操作・導入・制約](docs/YUE2_COMPOSITION.md) · [実機検証](docs/YUE2_VERIFICATION.md)

## MiniMax Music 3

MiniMaxAI/MiniMax-Music3 を **自分の CUDA GPU で直接推論する**ためのローカル WebUI です。
Caption、歌詞、section tag、seed、メモリーモード、10 秒 preview、WAV と生成履歴を一つの
画面で扱えます。外部 API や ComfyUI は必要ありません。Primary backend は Diffusers の
`ModularPipeline` です。

> **重要:** 公式の open-weight 推論は CUDA 専用です。CPU フォールバックを実装していません。
> PyTorch/CUDA wheel はマシンの NVIDIA driver に合わせて利用者が明示的に導入してください。
> このリポジトリの setup は、既存の torch を置換・ダウングレードしません。

## Audio Edit — 生成した音楽も、取り込んだ音声も編集

**Audio Edit** に、原本を残した音声素材の編集ワークスペースを追加しました。
波形での範囲選択、名前付き範囲、A/B試聴、編集テイクの比較・採用・再利用、原本ダウンロード、
素材メモ・お気に入り、サーバー側の作業状態保存を備えます。HistoryやProjectsの生成テイクからも直接開けます。

AuK専用workerでノイズ・残響除去、音声強調、歌声・話者抽出、歌詞・発言編集、声質・感情・囁きの編集、
ピッチ・話速・TTS等を扱います。ゲイン、ピーク正規化、フェード、切り出し、逆再生、無音化、区間削除は
**AuK/GPUなしでも実行できるCPU編集**です。合計32操作です。

AuKは既存のMiniMax/ACE環境と分離した `.venv-auk` に導入します。AI編集はモノラルで、
長尺分割にはタスク別の制限があります。伴奏を保持する自動再ミックスや任意楽器の多ステム分離ではありません。
**Qwen2.5-Omni-3BエンコーダーのライセンスはAuKのMITとは別**です。
[導入・操作・制約・実機検証](docs/AUDIO_EDITOR.md) と [設計・API](docs/AUDIO_EDITOR_DESIGN.md) を参照してください。

## 対応環境

- Python 3.10 以上（3.11/3.12 推奨）、Node.js 20 以上（frontend build 用）
- NVIDIA GPU、動作する CUDA 対応 PyTorch（24 GB 以上は Full GPU の目安）
- モデル重み用に数十 GB の空きディスク。既定のローカルパスは
  `models\MiniMax-Music3` です（存在しない場合は `MINIMAX_MODEL_PATH` で変更）。
- Diffusers merge commit `2da7040be1a2e5f2fcbc8b985083342a308f5a86`。
  PR #14456 は upstream の main へ merge 済みですが、安定版 PyPI に収録されたことを確認する
  までは再現性のためこの SHA を使います。`diffusers` の正式リリース版へ勝手に置換しないでください。

## 最短セットアップ（Windows）

1. NVIDIA driver を更新し、[PyTorch 公式 selector](https://pytorch.org/get-started/locally/) で
   **この GPU/driver に合う CUDA wheel** を確認します（まだ入れずに次へ進んでも構いません）。
2. まず `setup.bat` を一度実行します。`.venv` と Hub のダウンローダーを用意します（torch が無い旨の
   警告は正常です）。
3. モデルを配置します。公開モデルなので通常は token 不要です。Direct Diffusers で必要な
   **7 component directories と root metadata だけ（約 28.5 GB）**を、既定 revision
   `bd348f9c49ea3c1b39f33ace3436f8fad435f24e` から取得します。ダウンローダーは既定で
   `.cache\huggingface` を HF cache に使い、途中で止まっても同じコマンドを再実行すれば
   キャッシュ済みファイルを再利用・resume できます。空き容量は少なくとも 35 GB（full を選ぶ
   場合は 55 GB 以上）を確保し、途中の `local_dir` や cache を削除しないでください。

   ```powershell
   # 例: models\MiniMax-Music3 に Direct Diffusers subset を保存
   .venv\Scripts\python.exe scripts\download_model.py
   # 別の D: cache / 配置先を明示する場合
   .venv\Scripts\python.exe scripts\download_model.py --local-dir models\MiniMax-Music3 --cache-dir .cache\huggingface
   # 既存ファイルだけを検証（Hubへ接続しない）
   .venv\Scripts\python.exe scripts\download_model.py --check
   ```

   SGLang/ComfyUI 用の追加 artifact も必要な場合だけ `--full` を指定します（Direct Diffusers
   の起動には不要で、ダウンロード量が大幅に増えます）。別の場所を使う場合は、以後同じシェルで
   ` $env:MINIMAX_MODEL_PATH='D:\path\to\MiniMax-Music3' ` を設定してください。
4. PyTorch がまだ無い、または CPU-only と診断された場合は、上記 selector から選んだ wheel を
   `.venv\Scripts\python.exe` に明示的にインストールし、`setup.bat` をもう一度実行します。診断だけなら:

   ```powershell
   .venv\Scripts\python.exe scripts\check_environment.py
   ```

5. `start.bat` を実行すると API を起動し、既定のブラウザで <http://127.0.0.1:8000> を開きます。

## Linux/macOS のセットアップ

公式モデル推論は CUDA が必要です（macOS/CPU では生成できません）。Linux の場合は次の通りです。

```bash
./setup.sh
# CUDA 対応 torch を .venv に明示導入（PyTorch selector のコマンドを使用）
./.venv/bin/python scripts/download_model.py  # 約28.5 GB、必要なら --local-dir/--cache-dir
./setup.sh
./start.sh
```

`MINIMAX_MODEL_PATH`, `MINIMAX_HOST`, `MINIMAX_PORT`, `MINIMAX_OUTPUT_DIR`, `HF_HOME` などの
環境変数で設定を上書きできます。既定 host は `127.0.0.1` です。LAN 公開が必要なときだけ
`MINIMAX_HOST=0.0.0.0` とし、ファイアウォールと認証を利用者側で設定してください。

## 画面の使い方

### Caption

- **Simple**: 自然文をそのまま入力します。例: `A bright modern J-pop track with energetic female vocals, punchy drums, electric guitar, piano, and a wide uplifting chorus.`
- **Structured**: `Global Metadata`、`Vocal Details`、`Arrangement` の欄を組み立て、送信前に
  **Final caption**（実際にモデルへ渡す最終文字列）を確認します。外部 LLM は不要です。
- Preset は入力欄に挿入するだけで、ユーザーの既存文字列を黙って書き換えません。

### Lyrics と section tag

タグは必ず単独行に置きます。タグと歌詞を同じ行に書くと、公式実装ではタグ以降が失われます。

```text
[Intro]
(instrumental)

[Verse]
Walking down the street

[Chorus]
Sing it out tonight
```

UI のタグボタンから `[Intro]`, `[Verse]`, `[Pre-Chorus]`, `[Chorus]`, `[Post-Chorus]`,
`[Bridge]`, `[Instrumental]`, `[Solo]`, `[Outro]` を挿入できます。validator が
`[Verse] Walking ...` のような inline tag を警告しますが、入力を自動修正して送信はしません。

### Instrumental、duration、seed

- Instrumental は Caption に `instrumental, no vocals` を明示し、Lyrics は例えば
  `[Intro]\n(instrumental)\n\n[Outro]\n(instrumental)` のように **空でない**値を送ります。
- Duration は 10〜300 秒。**10 sec Preview** は同じ Caption/Lyrics を固定 10 秒で試し、
  履歴には `type: preview` として保存します。モデルは end-of-audio token で早く終了することが
  あるため、`requested_duration` は上限であり、`actual_duration` と分けて表示します。
- Seed は JSON で正確に扱える整数（0〜2^53-1、最大 `9,007,199,254,740,991`）。Randomize、直前 seed、履歴からの同じ seed 再利用、別 seed variation を使えます。この範囲なら frontend の JavaScript `Number` と履歴 JSON で seed を丸めず再現できます。
  が利用できます。Caption/Lyrics の空白・改行は再現性に影響するため、履歴保存時も変更しません。

### Memory mode とモデル状態

`Auto`、`Full GPU`、`CPU Offload`、`Aggressive Low VRAM` を選択できます。Auto は VRAM を診断して
候補を選ぶだけで、保証値ではありません。モデルは singleton として一度だけ load し、Unload
時に `gc.collect()` と `torch.cuda.empty_cache()` を実行します。画面の status には CUDA、torch、
CUDA runtime、GPU 名/count、VRAM、bf16、選択 device、モデル状態を表示します。

### 生成・再生・履歴

生成中は queue の phase（queued/loading/generating/decoding/saving）を表示します。Diffusers の
長い autoregressive 部分には安全な interrupt API がないため、**実行中 Cancel は提供しません**。
キュー待ちのジョブだけを取り消せます。出力は `outputs/YYYY-MM-DD/<generation-id>/song.wav` と
`metadata.json` に保存し、画面から再生・seek・volume・WAV download・metadata 確認・履歴再利用・
削除ができます。

Studioでエンジンを切り替えても、開いているページ内では各エンジンの入力とタスクを保持します。
ACE-Stepで生成するにはプロジェクトを選択してください。履歴に表示されるエンジンから対応するRunを開けます。
プロジェクトのMiniMax・ACE-StepのRunは、Projectsの「Render again with saved settings」から送信時の条件で再実行できます。

## サンプルレートと backend の違い

この WebUI（Direct Diffusers）は `pipe.sampling_rate` を source of truth とし、実ファイルを読み直して
metadata を作ります。現行 Diffusers integration の native output は **44.1 kHz stereo** です。
SGLang-Omni の公式サーバー経路は **32 kHz stereo**（44.1 kHz から resample）で、別 backend の
仕様です。このアプリは SGLang や ComfyUI を起動せず、32 kHz をハードコードしません。

## API と smoke test

主な endpoint は `GET /api/health`, `GET /api/system`, `GET/POST /api/model/status|load|unload`,
`POST /api/jobs`, `POST /api/jobs/preview`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events`,
`GET /api/history`, `GET /api/history/{id}`, `GET /api/history/{id}/audio` です。

実 GPU と実モデルを使う統合 smoke（server 起動後、通常は 10 秒 preview）:

```powershell
.venv\Scripts\python.exe scripts\smoke_test.py --duration 10
# memory mode を明示する場合（別 mode の ready model があれば先に unload）
.venv/Scripts/python.exe scripts/smoke_test.py --duration 10 --memory-mode cpu_offload
# 保存された履歴からもう一度実生成する場合だけ --repeat を付ける
```

このスクリプトは mock を使わず、CUDA preflight、model load、Caption/Lyrics、seed、実 WAV の
stereo/sample rate、metadata の hash、history GET と再利用 payload を検証します。モデル未配置、
CUDA 無効、OOM の場合は原因を表示して失敗します。`--memory-mode` は `auto`（既定）、`full`,
`cpu_offload`, `aggressive` から選べます。既に別 mode で model が ready の場合は、GPU queue を
壊さないため自動 reload せず、`POST /api/model/unload` または API 再起動を促して終了します。

## トラブルシューティング

| 症状 | 対処 |
| --- | --- |
| `CUDA unavailable` / CPU-only torch | `scripts/check_environment.py` を実行。PyTorch selector で driver に合う CUDA wheel を **明示導入**し、`setup` を再実行。CPU fallback はありません。 |
| CUDA OOM | `Memory Mode=CPU Offload` または `Aggressive Low VRAM`、短い preview、他の GPU プロセス停止を試す。 |
| model path not found / download failure | `MINIMAX_MODEL_PATH`、`HF_HOME`、空き容量、Hub 接続を確認。既定 path は `models\MiniMax-Music3`。途中ファイルを削除して再取得。 |
| `ModularPipeline` が無い | `.venv` の `diffusers` が requirements の SHA か確認。未検証の PyPI 最新版へ変更せず、`setup` を再実行。 |
| 歌詞が欠ける | `[Verse]` と本文を別行にする。`[Verse] text` は validator の警告対象で、入力は自動修正されません。 |
| 生成が長い／止まったように見える | 非ストリーミング・単一 GPU queue です。AR 部分に安全な cancel はありません。ログ `logs/app_YYYYMMDD.log` と job status を確認。 |
| frontend が表示されない | `npm --prefix frontend run build` を再実行し、`frontend/dist` が生成されたことを確認。API port と `MINIMAX_HOST` を確認。 |
| WAV と表示時間が違う | 実ファイル metadata が正です。要求値ではなく `actual_duration`、sample rate、channels を確認。 |

## 既知の制限

- CUDA-only、非ストリーミング、Diffusers direct の concurrency は 1 です。
- 実行中の安全な中断 API が upstream にないため Cancel ボタンで GPU process を kill しません。
- 10〜300 秒は requested max。end-of-audio token で早く終わることがあります。
- `temperature`、`top_p`、`top_k`、`voice`、`ref_audio`、`language`、`stream=true` など、open-weight
  契約にないパラメータは UI/API に追加していません。
- MP3 export、reference audio、SGLang/ComfyUI backend は対象外です。ComfyUI は不要です。
- 音源保存時は WAV 原本に加えて、FFmpeg/libopus（PATH に ffmpeg が必要）で同名の軽量 .opus（64 kbps VBR）を自動出力します。エージェント用 render.py も同じ変換を行います。管理キューでは変換に失敗しても WAV を保持し、ログ・履歴に警告を残します。Opus はファイル保存用の試聴コピーで、編集用の WAV や既存の API 形式は変更しません。
- モデルのダウンロードと最初の load は大きく、VRAM/RAM/ディスク容量と driver 互換性に依存します。
- Diffusers PR #14456 は upstream に merge 済みですが、安定版リリースへの収録状況は変わり得ます。
  実装開始時点で確認した merge SHA を requirements に pin し、移行時は実 GPU smoke を再実行してください。

## License と安全な利用

モデルの原文 [`MiniMax-Music3 COMMUNITY LICENSE`](LICENSE) を改変せず同梱しています。商用 UI には
`MiniMax-Music3` を目立つ場所に表示し、関連製品・サービスの年間 aggregate revenue が 2,000 万
USD を超える場合は、`api@minimax.io`（件名 **`MiniMax-Music3 licensing - authorization request`**）へ
事前の書面 authorization が必要です。第三者へ
生成サービスを提供する場合は、第三者の権利侵害を防ぐ proportionate technical/organizational
safeguards を実装・検証・定期レビューし、原文 Exhibit A — Acceptable Use Policy と適用法を守って
ください。詳細な由来コンポーネントと依存ライセンスは [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
を参照してください。

生成物の権利、入力した歌詞の許諾、公開時の machine-generated disclosure などを利用者自身が確認する
責任があります。本 WebUI は MiniMax のオンラインサービスではなく、モデル重みやコードを再ライセンス
するものではありません。

## エージェントへの音楽制作依頼

曲の生成・アレンジ・カバーをエージェントに依頼する場合は [music-production Skill](.agents/skills/music-production/SKILL.md) を使用できます。音源と希望するアレンジから、曲名・歌手の特定、許可された歌詞の取得またはローカル文字起こし、採譜、試聴版・最終生成、成果物と検証結果の保存を行う手順です。WebUIの手動操作は不要です。補助CLIは `scripts/music_production/` にあります。

[歌のフックからイントロを作る](docs/MUSIC_INTRO.md) では、本編を残して冒頭の引きを強める方法を、三つの試作と拍ごとの編集例で紹介しています。過去の分析や評価を引くには [曲別研究の保存・参照方法](docs/MUSIC_LIBRARY.md) を参照してください。
