# ACE Music v1 Flash 外部音源モード（実験的・任意導入）

既存の公式HTTPサービス、ABC楽譜カバー、Retake、Studioの既定エンジンは変更しない。外部音源の音響情報を参照したい時だけ、別のCLIで次の2モードを利用する。公式ランタイムや既存venvへの書き込み・パッチ適用は行わない。

| モード | 入力 | 出力 |
| --- | --- | --- |
| reference | 既存音源の最も音量の大きい最大40秒 + 任意のABC譜、歌詞、caption | FlashのReferenceスロットを使った新規曲（参照カバー） |
| continue | 原音の先頭または全体（80 ms境界） + caption、歌詞 | 入力のPCMを保持した曲＋新しく生成した続き |

従来のカバーはSheetSage2の採譜と公式HTTP生成を使う。大幅なジャンル変更や歌声変更では引き続きそちらを優先する。外部音源モデルは研究用の近似であり、既存音源の完全な音色再現・歌声クローン・任意位置のインペイントを保証しない。

## 導入・確認

PowerShell、リポジトリルートから実行。既存のYuE2管理環境（Windows: `.runtime/venvs/yue2-py31117`）、FFmpeg、公式Flash v0.1.0とBF16重みが必要。continueには既存の管理対象YuE2-Vae（固定revisionとlms-receipt.json）も必要。新しいvenvは作成しない。

```powershell
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py install
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py status --verify-hashes
```

referenceだけならinstallに `--reference-only` を付ける。追加の重みは合計約1.87 GB。取得物はGit非追跡の `.runtime/acemusic-external/` 内、既存VAEは再利用。コミュニティ配布物のrevisionを固定し、公開LFS SHA-256を検証する。実行時の自動ダウンロードは行わない。

- [Audio Tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer) — `d189e3634208cdcb0cee6cdfbb458543e5130f43`
- [Latent Encoder](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Latent-Encoder) — `d6ff8ebf313ae48f291c309cd18816bc4b58fd89`
- [WannabeTokenizer inference](https://huggingface.co/ManyOtherFunctions/Yue2-WannabeTokenizer) — `093dc3d008601abc2c3ae51eceebf61329805a40`

Powered by [ACE Music](https://acemusic.ai)。コミュニティモデルはACE Music v1 Flash Community License（研究、学習、個人用途・非商用）、YuE2 VAEはCC BY-NC 4.0。各配布元のLICENSE・NOTICEを確認する。公式サポート機能ではない。コミュニティモデルの重み、ソース、音源はGitへ含めない。

## 実行

**通常の74 WebUI/backendと公式Flashサービスを終了し、他のGPU推論も終了した状態で実行する。** このCLIは既存の管理キューの外にあるため、プロセス内GPUリースを共有しない。起動時に通常のサービスのポート、空きVRAM（22 GiB以上）を確認し、CLI同士は排他ファイルで制御する。実行中に通常のサービスを起動しない。他プロセスを自動停止しない。公式LMとDiTはstagedモードで順次ロードする。

### 音響参照つきカバー

```powershell
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py generate `
  --mode reference --audio "path/to/source.mp3" --seconds 40 `
  --score "path/to/melody.abc" --lyrics-file "path/to/lyrics.txt" `
  --caption "Bright electronic pop with a new vocal style" --duration 60 `
  --seed 1001 --out outputs/reference-cover-001
```

ABCと歌詞は任意。元の旋律を維持したい場合は従来通りSheetSage2でABCを生成し、scoreへ渡す。外部トークンは参考情報なので、原曲を正確に再構築するわけではない。40秒は実験の入力上限。

### 外部音源の続きを生成

```powershell
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py generate `
  --mode continue --audio "path/to/source.wav" --seconds 30 `
  --caption "Continue the warm instrumental arrangement and finish gently" `
  --duration 60 --seed 1002 --out outputs/continuation-001
```

`--seconds` を省略すると音源全体を保持する。音楽トークン25Hzに合わせて0.08秒単位に切り下げる。durationは**入力の保持区間を含む全体の秒数**（最大600秒、少なくとも5秒分の追加余地が必要）。指定秒数は生成の目標・上限であり、EOSにより短くなる可能性がある。元PCMを維持するため全体への音量正規化を行わない。音量が大きい原曲の潜在変換には `--gain-db -6` を試せる（保持PCMは変化しない）。

### 準備とレンダリングの分離

```powershell
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py prepare `
  --mode continue --audio "path/to/source.wav" --seconds 30 --out outputs/prep-001
.venv/Scripts/python.exe -B scripts/music_production/flash_external.py render `
  --prepared outputs/prep-001/prepared --caption "Instrumental continuation" `
  --duration 60 --seed 1003 --out outputs/render-001
```

準備済みディレクトリを変更しない。新しいoutへ出力する。失敗した生成を再試行する際も、準備データを再利用し、別のoutを指定する。

## 成果物と技術仕様

`prepared/codes.npy`（生の整数コード0..32767、25Hz）、`reference.txt`、`prepared.json`。continueの場合はさらに `latent.npy`（float32、[frames,128]）、`pcm.npy`（48kHz stereo float32）。入力音源は読取専用。

`generated/song.wav`、`song.opus`、`result.json`、公式Pipelineのplan/renderセッションとログ。continueは `extension.wav` / `extension.opus` も出力する。Opus変換失敗は原本WAVを保持して警告する。出力先はリポジトリの新しいoutputsディレクトリに限定し、既存ファイルを上書きしない。StudioのRun/Takeには自動登録されない。

公式Flashの通常Reference値はnone。referenceモードは固定した公開トークナイザーの出力をReferenceへ設定し、公式のプラン生成後に音楽段階のprefixを構築する。continueはYuE2のVAE→コミュニティ変換器で潜在表現を得て、公式Session.fork相当の音楽カーソルとTimelineを構成する。生コードとLMの語彙IDを区別し、PCM・トークン・潜在フレームの一致を検証する。公式Pipeline/DiT/デコーダー自体は変更しない。

既存カバーや公式サービスの性能・結果に影響させないことを優先する。モデル生成物を評価する場合は、元音源との比較試聴と、生成した区間の継ぎ目、音量、音色、歌詞、クリッピング、実長を確認する。

## 注意

現段階ではWebUIとキューへの統合を行っていない独立CLI。公式 v0.1.0 の内部カーソル仕様を使うので、公式ランタイム更新時は再検証が必要。実験モデルの学習データはFlash生成曲中心であり実録音への汎化は未確立。Latent Encoderの開発者自身が音質上の制約を記載している。

クラッシュ後に `.runtime/acemusic-external/operation.lock` が残った場合は、記録されたPIDと関連子プロセス、GPU使用状況を確認し、当該操作が完全に終了していると確認した後のみ削除する。既存のモデル・サービス・他Jobのプロセスは削除・停止しない。

## 実機検証（2026-12-14）

Windows 11 / RTX 5090、既存の公式Flash v0.1.0・YuE2管理環境を使用。権利上の問題のない合成8秒ステレオ音源を入力し、continueの全工程を実行した。

- コミュニティの両重みの公開SHA-256とソースファイルreceiptを照合。
- 入力200フレーム、音楽コード200個、Flash潜在表現 [200,128]。
- 公式LMで175個の追加音楽トークンを生成。DiT・デコーダーで48kHz stereoの15.0秒WAV（元8.0秒＋追加7.0秒）を作成。
- 出力WAV先頭8秒のPCMは入力の準備済みPCMとサンプル単位で完全一致。追加区間は有限値・非無音、peak 0.9473。続きだけのWAVと全体・続きのOpusも保存。
- 生成終了後は専用プロセス・排他ロックが終了し、GPUメモリは開始前水準に復帰。
- 標準ローカル検証 `scripts/check.ps1` は5/5工程合格（backend 417 passed/2 skipped、frontend 109 passed、Playwright 16 passed、build成功）。
- referenceモードはトークン変換・公式語彙対応・単体テストまで確認したが、ABC併用の音響参照カバーの実生成は未実施。人による試聴・継ぎ目の聴感評価も未実施。

起動直後のHDD・vLLM初期化は長時間かかる場合がある。新CLIも通常サービスと同じ `prefetch_weights` を実行し、公式キャッシュを再利用する（`ACEMUSIC_FLASH_PREFETCH=0` で無効）。実生成試験はプリフェッチ処理追加前に開始し、DiT/デコーダーの重みは途中で先読みした。
