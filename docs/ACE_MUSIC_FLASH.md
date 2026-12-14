# ACE Music v1 Flash（公式HTTPサービス統合）

LocalMusicStudio は ACE Music v1 Flash を **公式推論ランタイム `acemusic`（Rust サービス + 公式 uv 管理 Python 環境）の HTTP API 経由**で
新規生成エンジン `ace-music-v1-flash` として扱います。推論・サンプリング・音声デコードは公式実装のままで、LocalMusicStudio 側では
再実装していません。LocalMusicStudio は「起動・準備完了待ち・曲の作成・進捗追跡・停止・成果物の取り込み・アンロード」だけを担います。

- 公式コード: <https://github.com/ACE-Music/ACE-Music-V1-Flash>（リリース **v0.1.0**、2026-12-11）
- 公式重み: <https://huggingface.co/ACE-Music/ACE-Music-V1-Flash>（revision `5d871e92f030e22ff9f2f8b1c61c78ffc7de6549`）
- API 仕様: 公式 `docs/API.md`・`skills/acemusic/references/http-api.md`・`service.md`（v0.1.0）を一次情報として実装

通常の採譜カバー・Retakeとは別に、音響参照カバーや外部音源の続きの生成を試すための任意CLIがあります。公式サービスや既存のStudio動作は変更しません。詳細は [外部音源モード（実験的）](ACE_MUSIC_FLASH_EXTERNAL.md) を参照してください。

## ライセンス

- コード（公式 `acemusic` プログラム・Python パッケージ）: Apache License 2.0
- 重み: **ACE Music v1 Flash Community License Agreement**（モデルフォルダの `LICENSE`）。言語モデルは Qwen3.5-2B-Base
  由来で Apache-2.0（`LICENSE-APACHE-2.0.txt`、同ライセンス Exhibit B）。利用条件は重みの `LICENSE` を確認してください。
- LocalMusicStudio リポジトリには公式プログラム・Python 環境・重みを一切含めません（`.runtime/`・`data/`・モデルフォルダは Git 管理外）。
- 重みライセンスの帰属表示条項に従い、Flash 選択時の Studio（ACE Music service パネル）と README に
  「ACE Music」→ <https://acemusic.ai> のリンクを常時表示しています。出力音声へのクレジット付与は不要です。
  モデル出力を他モデルの学習・蒸留に使うことは禁止されています（ライセンス 5.3）。

## 配置

| 用途 | 場所 | 備考 |
| --- | --- | --- |
| 重み（BF16 一式） | `models\ACE-Music-V1-Flash`（`ACEMUSIC_FLASH_MODELS_DIR` で変更可） | `lm/`（BF16）`dit/` `decoder/` `drafter/` `config.json`。量子化版は取得しない |
| 公式プログラム | `.runtime\acemusic\bin\acemusic.exe` | `acemusic-windows-amd64.zip` v0.1.0、SHA-256 `630d4604…cd76b` を固定検証 |
| 公式 Python 環境 | `.runtime\acemusic\runtime\`（`ACEMUSIC_RUNTIME_DIR`） | 公式 `acemusic setup` が uv 0.13.12・CPython 3.13・CUDA/vLLM 一式を導入（約 4.4 GB） |
| 公式設定・サービス状態 | `.runtime\acemusic\config\acemusic\`（`XDG_CONFIG_HOME`） | `settings.json` `service.json`（実ポート告知）`service.log` |
| LocalMusicStudio が起動したサービスのログ | `.runtime\acemusic\logs\serve-*.log`（直近3件） | セットアップログ `setup.log` |
| 曲ライブラリ（公式 `--out`） | `data\acemusic\songs\` | 公式UIの履歴・retake 元。ワーカー診断は `logs\lm.log` `logs\audio.log` |

ユーザーの `~/.config/acemusic`・`%LOCALAPPDATA%\acemusic`・PATH・既存 Python 環境・既存 uv は変更しません。uv のパッケージ
キャッシュは既存の `%LOCALAPPDATA%\uv\cache` を通常利用します。管理者権限は不要です。

## 導入

```powershell
# 1. 公式プログラムと公式 Python 環境（初回は数 GB をダウンロード）
.venv\Scripts\python.exe scripts\setup_acemusic.py
# 2. 重みの検証（サイズ＋小ファイルの git blob hash。--sha256 で全重みの SHA-256 も照合）
.venv\Scripts\python.exe scripts\setup_acemusic.py --verify-models --sha256
```

重みは Hugging Face から `hf download ACE-Music/ACE-Music-V1-Flash --local-dir models\ACE-Music-V1-Flash
--include config.json --include "lm/*" --include "dit/*" --include "decoder/*" --include "drafter/*" --include README.md --include "LICENSE*"` で取得した一式を使います
（期待ファイルとハッシュは `backend/acemusic_flash/models.py` に固定）。`drafter/` は NVIDIA の既定構成では任意です。

## 使い方（LocalMusicStudio）

1. Studio で Project を選択し、Engine に **ACE Music v1 Flash** を選びます（新規ユーザーは Flash が初期選択）。
2. Task **Flash · 曲を生成**: Caption（スタイル・楽器・ムード・声・テンポ）、Lyrics（`[Verse]` 等のタグ、空またはInstrumentalで器楽）、
   Duration（10–600 秒、または「Let the model choose the length」）、Seed（32bit）。オプション:
   - Write an ABC score first（公式既定 ON。メロディー＋和音の ABC 譜を先に書き、`score.abc` として保存）
   - BPM / Key / Time signature（計画の値を上書き）
   - Follow an ABC score（cover）: ABC 譜（`K:` ヘッダー必須）に沿って生成。Flash の Take の `score.abc` は Projects の
     「Use score for Flash cover」で読み込めます
   - Advanced: DiT steps（公式既定 15）、DiT guidance（1）、music stage の temperature/top-k/top-p/penalty、ストリーミング
3. **10 sec Preview** は 10 秒の短い通常生成として記録されます。
4. Task **Flash · 冒頭を残して再生成**（公式 retake）: Projects の Flash Take で「Flash retake from here」→ 残す秒数と seed を指定。
   切れ目は 80 ms のトークン単位に切り下げ。元の Take は不変で、系譜（derivation `retake`）が記録されます。
5. 生成中は Projects の Run 詳細に段階・トークン数・生成済み秒数・進捗率が表示され、**Listen while generating** で公式 PCM
   エンドポイントから生成途中の音声を再生できます。**Cancel run** は公式 `/stop` を呼び、Take は保存しません。
6. 完了すると Take に `song.wav`（48 kHz stereo、公式 `−16 LUFS` 正規化 WAV を PCM24 で保存）、`score.abc`、`flash.json`
   （計画 BPM/調/拍子/言語、解決済み seed、公式オプション、初音までの秒数、実時間比、GPU メモリ使用量のピーク等）が保存され、
   History・再生・ダウンロード・Audio Edit・「Render again with saved settings」が使えます。

### 公式機能のうち LocalMusicStudio で未対応のもの

| 公式機能 | 状態 |
| --- | --- |
| `music: false`（楽譜だけ書く） | 未対応（LocalMusicStudio の Run は音声 Take を前提） |
| `batch` / `concurrency`（複数曲同時） | 未対応。LocalMusicStudio は 1 Run = 1 曲で、Take 数の指定はない |
| pause / resume | 未対応（キャンセルは公式 stop） |
| ABC 接頭辞での retake（`abc_prefix`） | 未対応（秒数指定の retake のみ） |
| 音源から SheetSage2 で楽譜化して cover（`/score`） | 未対応（SheetSage2 は LocalMusicStudio 側に別エンジンとして存在） |
| ライブラリ / ワークスペース / プロンプト保存 / 性能プロファイル | LocalMusicStudio からは操作しない（公式 UI で利用可） |
| LoRA 等のアダプター | 公式 API に無いため非対応 |

## サービスのライフサイクル

- **起動**: 最初の Flash Run（または Models & Runtimes の Load）で LocalMusicStudio のワーカー `backend.workers.acemusic_worker` が
  `acemusic serve --models <重み> --out data\acemusic\songs` をコンソール非表示で起動し、`/api/info` の `readiness` が
  `ready` になるまで待ちます。既に同じ runtime フォルダのサービス（`service.json`）があり、`/api/identity` が
  `acemusic`、`/api/service/config` の models/out が一致すれば再利用（重みの二重ロードなし）。不一致なら起動を拒否します。
- **起動時間とプリフェッチ**: 公式ローダーは safetensors をメモリマップで読むため、HDD（F: は SATA HDD）ではランダム読み込みが
  約 20 MB/s に落ち、LM だけで 504 秒かかりました。LocalMusicStudio はサービス起動前に LM・DiT・decoder（約 10.5 GB）を一度だけ順次読み込み、
  OS キャッシュに載せます（HDD で約 150〜190 MB/s、キャッシュ済みなら数秒。`ACEMUSIC_FLASH_PREFETCH=0` で無効）。
  実測: 初回コールドスタート 1420 秒（重みの初回読み込み＋vLLM/Triton のカーネル生成を含む）、
  キャッシュ有りの再起動は約 3 分。ロード中は Run のイベントに「Reading ACE Music weights…」「ACE Music service warming · N s」が表示されます。
- **コンパイルキャッシュ**: vLLM / Triton / TorchInductor のキャッシュは `.runtime\acemusic\cache\` に固定しています
  （`VLLM_CACHE_ROOT` `TRITON_CACHE_DIR` `TORCHINDUCTOR_CACHE_DIR`）。2 回目以降は torch.compile 52 秒 → 7 秒、LM 初期化 645 秒 → 199 秒。
- **GPU 排他**: 既存の resource scheduler / resident 排他に従い、別エンジン（MiniMax・ACE-Step・YuE2 等）をロードすると
  Flash は Unload され、サービスは `POST /api/shutdown` で停止して GPU メモリを解放します。実行中の別エンジンの Run は止めません。
- **アンロード / 停止**: Models & Runtimes の Unload / Stop、LocalMusicStudio の終了時にも `POST /api/shutdown` → ポートが閉じるまで最大 60 秒待機。
  応答しない場合だけ LocalMusicStudio が起動したプロセスツリー（Windows Job Object）を終了します。LocalMusicStudio のワーカーが異常終了した場合も
  Job Object（kill-on-close）でサービスが残留しません。
- **再起動**: サービスが落ちていた場合、次の Run で同じ設定のまま自動的に再起動します（モデルフォルダは再利用）。
- **タイムアウト**: 起動 45 秒（ワーカー）、ロード最大 1800 秒（`ACEMUSIC_FLASH_LOAD_TIMEOUT`）、1 曲最大 7200 秒、
  停止 60 秒（`ACEMUSIC_FLASH_SHUTDOWN_TIMEOUT`）。HTTP エラーは `acemusic_bad_request`（400）・`acemusic_not_ready`（503）・
  `acemusic_model_process_failed`（502）・`acemusic_unreachable` などのコードで Run のエラーに記録されます。

### ポート

公式既定どおり **127.0.0.1 のみ**で待ち受け、`--port` を指定しない場合は 23765、使用中なら 23784 までの次の空きポートを
公式サービス自身が選び、`service.json` に告知します。LocalMusicStudio はその告知と `/api/identity` で接続先を確認するため、固定ポートを
新たに割り当てていません。固定する場合は他サービスと重複しないローカルポート番号を
`ACEMUSIC_FLASH_PORT` に設定してください（使用中なら起動は失敗し、別ポートへ繰り上げません）。

## 公式 Web UI を使う

- LocalMusicStudio で Flash をロード中は、Studio の「ACE Music service」パネルの **Open official ACE Music UI ↗** から同じサービスの公式ページを開けます。
- 74 を使わずに公式 UI だけ使う場合:

```powershell
.venv\Scripts\python.exe scripts\acemusic_service.py start --open   # 公式 service start（非表示・常駐）
.venv\Scripts\python.exe scripts\acemusic_service.py status
.venv\Scripts\python.exe scripts\acemusic_service.py stop            # 公式 /api/shutdown
```

  このサービスは 74 と同じ runtime・重み・曲ライブラリを使うため、後から LocalMusicStudio で Flash を使うとそのまま再利用されます
  （LocalMusicStudio の Unload で停止します）。

## 74 本体の起動・停止

既存の手順どおり `start.bat`（または `.venv\Scripts\python.exe scripts\launch_server.py`）で起動し、終了時は通常どおり停止します。
LocalMusicStudio の終了時に、LocalMusicStudio が起動または再利用した Flash サービスは停止されます。

## 実機検証（2026-12-12、RTX 5090 32 GB / Windows 11 / 重みは SATA HDD の F:）

| 項目 | 結果 |
| --- | --- |
| 重み | BF16 一式 23 ファイル 13.67 GB、revision `5d871e9…` の SHA-256（LFS）/ git blob hash 全一致 |
| 公式構成（自動選択） | vLLM BF16 LM（loop depth 2、KV 4 GiB、gpu_memory_utilization 0.6）、PyTorch DiT/decoder on CUDA、streamed |
| 起動 | 初回コールド 1420 秒。プリフェッチ＋キャッシュ有りの再起動 約 3 分（ready まで） |
| 30 秒曲（74 API） | 実長 29.48 s、所要 16.6 s（実時間比 1.77×）、初音 12.3 s、48 kHz stereo PCM24、ABC 譜・計画（120 BPM / D major / 4/4 / en） |
| 60 秒曲（74 UI、ライブ試聴） | 実長 59.92 s、実時間比 1.53×、初音 25.1 s、生成中 41 s 時点で PCM 再生を確認 |
| retake（冒頭 10 s 保持） | 29.68 s、実時間比 3.10×、系譜 `retake` と fork（cut 10.0 s）を記録 |
| キャンセル | 生成中（音声 8 s 時点）に Cancel → 約 4 s で `cancelled`、公式側の曲は `stopped` |
| 再現性 | 同一 seed（20261212）・同一入力で、サービス再起動をまたいで同一の WAV（サイズ・peak・RMS 一致） |
| VRAM | GPU 全体のピーク約 20.1 GB（他アプリ約 4.3 GB を含む。サービス分は約 15.8 GB） |
| 解放 | Unload で 11.5 s 後にポート閉鎖・VRAM が基準値へ。74 プロセスを強制終了した場合も 5 s 以内にサービスツリーが終了 |

初音までの時間は公式公表値（RTX 5090 で 4.4 s）より長くなっています。Windows の公式 NVIDIA 環境では DiT 用の
`flash-linear-attention` / `causal_conv1d` が入らず参照実装にフォールバックしていること（サービスログに警告）、DSpark ドラフター
（`acemusic setup --with-drafter`、公式推奨）を未適用であることが要因と考えられます。LocalMusicStudio は公式環境を改変していません。

## トラブルシューティング

| 症状 | 確認 |
| --- | --- |
| `acemusic_runtime_missing` | `scripts\setup_acemusic.py` を実行 |
| `acemusic_models_incomplete` | `setup_acemusic.py --verify-models` の `missing`/`wrong_size` を補完 |
| `acemusic_service_mismatch` | 別フォルダで起動中の公式サービスを `acemusic_service.py stop` で停止 |
| `acemusic_load_failed` | `.runtime\acemusic\logs\serve-*.log`、`data\acemusic\songs\logs\lm.log`・`audio.log` |
| 503 が続く | 初回ロードは vLLM のカーネル準備で数分かかります（2 回目以降は短縮） |

## 実装の対応表

| LocalMusicStudio の規約 | Flash での実装 |
| --- | --- |
| EngineRegistry / EngineRegistration | `backend/engines/ace_music_flash.py`（2 タスク、BF16 インストール 1 件、subprocess プロファイル） |
| typed task | `backend/acemusic_flash/contracts.py`（公式バリデーションと同じ上限） |
| runtime worker / supervisor | `backend/workers/acemusic_worker.py`、`backend/acemusic_flash/runtime.py` |
| サービス制御・HTTP クライアント | `backend/acemusic_flash/service.py` |
| 読み取り専用ブリッジ API | `GET /api/acemusic/status`、`/api/acemusic/sessions/{id}/events`、`/pcm`（ライブ再生用） |
| Studio 既定 | Discovery の `studio_default_engine_id`（Flash の runtime と重みが揃っている時だけ Flash。従来の `default_engine_id` は互換用に MiniMax のまま） |
