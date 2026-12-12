# Audio Edit / AuK 統合検証

確認日: 2026-09-13。対象: `LocalMusicStudio`。
基準コミット: `048df3dfaeaae6c92ac6880d591155471f812113`。
提供ZIPの実装差分を適用し、以下を追加修正した。

## 統合時の修正

- WindowsでCPU workerがNumPyのDLL初期化中に停止する問題を再現。
  ネイティブ音声ライブラリをLOAD時のメインスレッドで初期化し、実workerとブラウザで再確認。
- 元のRunが完了していることを汎用Run APIでも検証。派生編集のProject未指定時は元Runから継承。
- 波形ズームと範囲ループをサーバーに保存。比較結果の復元による編集フォーム範囲の上書きを修正。
- 専用Python、依存関係、AuK固定revision、CUDA、AuK importを調べるオンデマンド診断をUIへ追加。
- Qwenの全index shardとtokenizer・processor設定の不足確認を追加。
- Flashのconfigとcheckpoint選択の不一致を拒否。固定time gridをprovenanceにも記録。
- WindowsでもPOSIX絶対パス形式のsnapshot receiptを拒否。
- Qwen Research Licenseと商用利用の申請条件をUIにも表示。
- Audio Edit追加後のモバイルナビゲーションの横はみ出しを修正。
- GPUを模擬する既存テストに明示的なGPU probe fixtureを追加し、ホストのnvidia-smiへの依存を除去。
  実運用のCUDA・GPU資源検証は変更しない。参照workerテストはテスト用Pythonを明示。
- CIに実FastAPI + 本番CPU workerのPlaywright受入検証を追加。

## ローカルで実行した検証

Windows / Python 3.10.11 / pytest 8.4.2。API検証環境にはtorch・AuKを導入していない。

| 検証 | 結果 |
| --- | --- |
| `python -m pytest tests/backend -q` | 309 passed |
| `npm --prefix frontend test` | 83 passed |
| `npm --prefix frontend run build` | TypeScript 7.0.2 / Vite 8.2.1 本番ビルド成功 |
| `E2E_AUDIO=1` / `audio_editor.spec.ts` | 2 passed、実API・本番CPU worker |
| `E2E_REAL=1` / `w6-real.spec.ts` / `w7-lab.spec.ts` | 2 passed、実API・生成側はreference worker |
| `w6.spec.ts` | 4 passed、本番bundle・API境界fixture |
| `smoke_audio_edit.py --engine cpu` | passed、実HTTP・本番CPU worker |
| `setup_auk.py --check` | 専用Python未配置を正しく報告 |
| `download_auk.py --variant both --check` | モデル未配置を正しく報告 |
| `POST /api/audio/diagnostics` | ready=false / CUDA未確認、未配置理由を返却 |

CPU smokeでは原本バイト列一致、出力WAV、SHA-256、PCM24、親Artifact、
実worker PIDを確認した。回帰テストではmono/stereoの範囲外サンプル保持、
派生結果からの再編集、採用、原本の削除防止、保存状態の復元を確認した。

## ローカル検証（GitHub Actions廃止）

PowerShell 7 から scripts/check.ps1 を実行する。backend pytest、frontend test/build、実CPU worker audio editorブラウザQA、studio品質・W6実APIブラウザQAをローカルで実行する。依存導入が必要なら専用テスト環境のPythonを LOCAL_CHECK_PYTHON に設定し、-InstallDependencies を指定する。-Plan は予定表示であり合格ではない。GitHub Actionsの再実行は不要。

## 要件と実装箇所

| 要件 | 主な実装 |
| --- | --- |
| 素材ライブラリ、外部音声、原本、メモ、お気に入り、アーカイブ | `backend/audio_edit/workspace.py`, `api.py` |
| 生成済みの楽曲・テイクから編集へ | `frontend/src/App.tsx` のHistory・Projects導線 |
| 波形、範囲、数値入力、ズーム、名前付き範囲、復元 | `frontend/src/components/audio/AudioEditor.tsx`, `WaveformEditor.tsx` |
| A/B、ループ、複数テイク、採用、次の編集元、条件再利用 | `AudioEditor.tsx`, `ComparePlayer.tsx` と既存Run選択API |
| AuK 25操作、CPU 7操作、長尺計画、分割禁止 | `backend/audio_edit/contracts.py`, `dsp.py` |
| 独立Engine・runtime・GPU排他 | `backend/engines/auk.py`, `audio_edit/runtime.py` と既存Resource Scheduler |
| hash・lineage・task/model/profile/seed履歴 | `domain_service.py`, `workers/audio_worker.py` と既存Artifact/Provenance |
| Base/Flash/encoder導入・不足診断・取得支援 | `model_files.py`, `diagnostics.py`, `scripts/setup_auk.py`, `scripts/download_auk.py` |
| 導入、長尺制約、ライセンス、実機smoke | `docs/AUDIO_EDITOR.md`, `THIRD_PARTY_NOTICES.md`, `scripts/smoke_audio_edit.py` |

## 実モデルでの未検証事項

AuK Base / FlashとQwen2.5-Omni-3Bの重み、および専用worker環境はこの検証では未配置。
AuKのGPU推論、長尺境界の聴感、日本語の歌詞・話者・声質保持を合格扱いにはしない。
MiniMax / ACE-Stepのブラウザ回帰はreference workerを利用し、実モデルの再生成ではない。

AuKの実機検証には導入後に `scripts/smoke_audio_edit.py --engine auk --variant flash
--input <実録音> --seconds 2` を実行する。Baseも同様に別途検証する。
モデル品質は出力を試聴して判断する。分割不可タスク、モノラル化、伴奏再ミックス非対応、
Qwenの別ライセンスは [AUDIO_EDITOR.md](AUDIO_EDITOR.md) を参照。
