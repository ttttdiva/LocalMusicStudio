# Audio Edit — 音声素材の非破壊編集

Audio Edit は、生成済みの音楽や外部から取り込んだ音声を素材として扱うワークスペースです。
通常の楽曲生成を置き換える機能ではありません。原本、選択範囲、モデルへの指示、編集結果、
採用テイクを分けて保存します。音声編集は、既存の Run / Take / Artifact と同じ履歴へ登録されます。

## 画面の使い方

上部の **Audio Edit** から開きます。History の **Audio Edit** はその履歴の音声を、Projects の
各テイクにある **Audio Edit** は選んだ音声 Artifact を直接開きます。古い履歴も、直近500素材の
一覧とは別に対象履歴から検索します。

素材ライブラリへファイルをドロップするか、取り込みボタンを使います。アップロードした原本の
バイト列と、編集用の PCM24 WAV を別々に保持します。入力は1ファイル256 MiB、30分、
1〜2チャンネル、8〜192 kHz、展開後1億2000万サンプルまでです。複数ファイルは一度に16個まで
順番に取り込みます。WAV / FLAC / OGG / AIFF / MP3 など、導入された libsndfile が実際に
デコードできる形式を受け付けます。拡張子だけで成功扱いにはしません。

中央の波形をドラッグして範囲を指定します。開始秒と終了秒の数値入力、全範囲ボタン、
ズーム、名前付き範囲の保存も使えます。表示される Peak / RMS / Clip は実音声から計算した
値で、LUFS や音質の評価値ではありません。ファイル名、メモ、お気に入り、非表示、保存範囲は
サーバーに残ります。一覧は500件ごとに追加読み込みでき、検索対象は読み込み済み素材です。

操作と出力方法を選ぶと、実行前にサーバーが入力範囲、長さ、チャンク数、指示文、注意事項を
検証します。無効な条件では実行できません。**選択範囲を新しいクリップへ** は処理部分だけを、
**範囲外を残した全体版へ** は元音声の範囲外を残した新しい全体ファイルを作ります。
元音声に上書きしません。全体版には、処理部分のネイティブ音声も別 Artifact として保存します。

編集結果はキュー・テイク欄で選び、A/B試聴、WAV書き出し、採用、次の編集元への指定ができます。
比較時の範囲は、その結果を実際に作った実行プランに固定されます。現在のフォームを変更しても
比較範囲が勝手に変わりません。話速変更後は編集後の長さで停止・ループします。削除編集の結果は
つなぎ目の前後0.5秒を試聴します。音節位置まで保証する自動アライメントではありません。

**この実行の条件を読み込む** は、元の素材、範囲、パラメータ、モデル選択、解決済みSeedを
編集欄へ戻します。自動的には再実行しません。操作を重ねて元に戻したい場合は、親の音声へ戻るか
以前のテイクを選びます。サンプル単位の編集履歴を破壊する Undo スタックではなく、派生テイクを
残す方式です。フォーム、波形ズーム、範囲ループ、選択中の比較結果はサーバーへ保存されます。
比較結果を復元しても、その後変更した編集フォームの範囲は上書きしません。
保存先Projectが指定されていない派生編集は、元のRunのProjectを継承します。

## 操作一覧

| 分類 | 操作 | 実行環境 |
|---|---|---|
| 基本編集 | 切り出し、ゲイン、ピーク正規化、フェード、逆再生、無音化、区間削除 | Audio Tools / CPU |
| クリーンアップ | ノイズ除去、残響除去、音声強調、こもり・クリッピング等の音質修復 | AuK |
| 分離 | 歌声抽出、全人声抽出、発話順の話者抽出、発言内容による話者抽出 | AuK |
| 内容編集 | 歌詞置換、発言の置換・挿入・削除 | AuK |
| 声・表現 | 感情、声質、アクセント、囁き⇔通常発声、息・笑い・咳の追加・除去 | AuK |
| AI音響編集 | ピッチ、話速、音量 | AuK |
| 生成・詳細 | 声の説明からTTS、参照音声からTTS、自由指示 | AuK |

32操作のうち7操作はCPUだけで使えます。通常の音量調整には、波形を再生成しない **ゲイン** を
選んでください。**AI音量変更** はモデルによる再生成で、同じ処理ではありません。
音量を上げてピークが1を超える場合は警告します。無断で正規化しません。

## AuK特有の制約

この統合は AuK の公式ソース `fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e` に固定しています。
モデルの正式タスクは [公式Cookbook](https://github.com/Tencent-Hunyuan/AuK/blob/fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e/docs/COOKBOOK.md)
を基にしています。**自然言語指示はモデルへの要求であり、出力品質や完全な話者・歌詞保持の保証ではありません。**
日本語の歌詞・発音・感情編集の品質は実録音で評価してください。

公式ComfyUI実装は、入力と出力を合わせた30秒のシーケンス枠を検証します。本アプリはVAEフレーム丸めの
余裕を確保するため、**1回の入力＋出力を29秒以内**に制限します。これは本統合の保守的な
安全策であり、AuK Python API全経路の普遍的な最大長を断定したものではありません。

等長処理の1チャンクは原則12秒（設定可能1〜14秒）です。話速変更では出力長も含めて自動的に
チャンクを縮めます。最大0.5秒の重なりを重み付きで合成し、長尺の全体タイムラインへ配置します。
長尺合成はこのアプリ独自の処理で、継ぎ目の音質や話者一貫性を保証するものではありません。

発話順・発言内容による話者抽出、歌詞編集、発言編集、非言語音の追加・削除、自由指示、TTSは
自動分割しません。例えば「2番目に話し始める人」は、分割位置が変わると別人になるためです。
これらは選択範囲と生成長が安全枠を超えるとエラーになり、Previewで制限を迂回することもできません。
歌詞編集は伴奏を含まない音声が前提です。「分離済みアカペラ」を指定するか、
「先に歌声を抽出する」で **歌声抽出→歌詞置換** の2段階処理を使います。

歌声抽出はドラム・ベース・ギター等の多ステム分離ではありません。話者抽出も声紋の登録ではなく、
発話順または発言内容の指定です。**歌詞編集後に伴奏を自動復元する機能はありません。**
元のミックスから再生成した声を差し引いて完全な伴奏が得られるとは限らないため、実装していません。
全体版を選んでも、選択区間内の伴奏や他話者まで保持する意味にはなりません。

AuK入力はモノラル化されます。ネイティブ出力のサンプルレートはエンジンから取得し、実WAVを
読み直して記録します。全体版ではその区間を元のサンプルレートへ変換し、ステレオ元音声には
処理区間のみ同じモノラルを左右へ配置します。元のステレオ像が復元されるわけではありません。
範囲外は元のサンプル配列を保持しますが、出力はPCM24なので元音声が浮動小数点・PCM32の場合は
書き出し精度が変わります。アップロード原本は別途保持されます。

**AuK Base / Flash を明示選択**します。Previewが別モデルへ勝手に切り替わることはありません。
Previewは1テイク、分割可能な等長処理のみ選択範囲の先頭5秒です。それ以外は指定した範囲・長さを
使います。AuKは1〜4テイク、CPU基本編集は1テイクです。Flashの4-step/CFG-offは公式エンジンに
従い、Base用の自由なサンプラーパラメータをFlashへ強制しません。

## 導入 — 既存環境を壊さない

API/通常生成とAuKを同じvenvへ入れないでください。MiniMax workerのTransformers 5系と、
AuK固定版のTransformers 4系・PyTorch 2.7系は別環境で扱います。

CPU編集だけなら、API環境の更新とフロントエンド再ビルドで使えます。

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-base.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

AuK専用環境はPython 3.10〜3.12で準備します。以下は **CUDA 12.8ビルドを選択する場合の例**です。
ドライバーとGPUに適したビルドであることは実機で確認してください。
[PyTorch公式の2.7.1配布表](https://pytorch.org/get-started/previous-versions/#v271) にある
`torch==2.7.1 / torchaudio==2.7.1 / torchvision==0.22.1` の組み合わせを使っています。
この例はVRAM容量・推論速度・モデル品質の保証ではありません。

```powershell
# Windows / repository root / 専用venvを新規作成して導入する場合
py -3.12 scripts/setup_auk.py --torch-index-url https://download.pytorch.org/whl/cu128
py -3.12 scripts/setup_auk.py --check

# 重みはAPI/downloader環境で取得する。Baseだけなら --variant base
.venv\Scripts\python.exe scripts/download_auk.py --variant both
.venv\Scripts\python.exe scripts/download_auk.py --variant both --check
```

Linuxでは同じ操作を `python3.12 scripts/setup_auk.py ...` と `.venv/bin/python scripts/download_auk.py ...`
で実行できます。手動でTorchを導入したい場合は `--prepare-only` で空の専用venvだけを作成し、
そのvenvに対応CUDA wheelを入れてから、引数なしの `setup_auk.py` を実行します。
既存Torchがある場合、スクリプトはビルドを固定して保持し、不適合なら停止します。
API・MiniMax・ACE-StepのvenvをAuK環境として再利用する指定は拒否します。

既定の配置は次のとおりです。

```text
.venv-auk/                     # AuK専用Python + 固定ソース
models/
  AuK/                         # Base + VAE + config + license + snapshot receipt
  AuK-Flash/                   # Flash + VAE + config + license + snapshot receipt
  Qwen2.5-Omni-3B/             # 別ライセンスのエンコーダー
```

初回起動前に `AUK_WORKER_ENV` と `AUK_MODELS_DIR` で変更できます。Windowsの例:

```powershell
$env:AUK_MODELS_DIR = 'models'
.venv\Scripts\python.exe scripts/download_auk.py --variant both --root $env:AUK_MODELS_DIR
# この環境変数を設定したシェルからアプリを起動する。
```

**初回登録済みのModel Catalogのパスは、環境変数変更だけでは上書きしません。**
既存配置を変更した場合はModels & Runtimesで `auk.base` / `auk.flash` / `auk.encoder` の保存先を更新し、
`auk.cuda-default` のenvironmentも起動時の `AUK_WORKER_ENV` に合わせます。実行中のモデルを先にUnloadし、
過去Runのスナップショットを変更しないでください。

モデル取得はHub上の指定refを不変SHAへ解決し、ファイルのLFS SHA-256 / Git blobと取得後の内容を検査して
`localmusicstudio-snapshot.json` を書きます。`--check` はネットワークに接続せず全ファイルを確認します。
`--base-revision` / `--flash-revision` / `--encoder-revision` に取得済みreceiptのSHAを指定すれば
取得revisionを固定できます。古いモデルファイルが混在する場合は削除せず停止します。
モデルLoad時にはreceiptのハッシュと、AuK Pythonパッケージの固定Git commitを再検証します。

手動コピーのモデルでreceiptがない場合、モデルのrevisionは「未検証」として記録します。
取得記録のないモデルへ検証済みrevisionを捏造しません。Catalogでpinned_revisionを指定している場合は
一致するreceiptが必須です。Models画面の「配置済み」はファイル確認であり、CUDAや推論成功を意味しません。

## ローカル性・ライセンス

Audio Editの **AuK worker・CUDAを診断** は、専用環境のPythonで依存関係、
固定ソースrevision、CUDA、AuKモジュールのimportを検査します。モデル重みはロードせず、
ネットワークにも接続しません。30秒でタイムアウトし、失敗内容を画面に表示します。
APIは `POST /api/audio/diagnostics` です。モデル配置確認ではQwenのindexに記載された
全shardとtokenizer・processor設定も検査します。診断通過と実モデル推論成功は別の状態です。

実行workerは `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` で起動します。モデルの自動取得、
クラウドPrompt Enhancer、クラウドASRは使用しません。セットアップ・モデルの明示ダウンロードには
ネットワークが必要です。LANへサーバーを公開した場合の認証・アクセス制御は既存アプリと同じです。
素材、メモ、作業状態はサーバー共有で、ユーザー別の編集権限や共同編集の競合解決を追加するものではありません。

AuK本体はTencentのMITライセンスですが、**Qwen2.5-Omni-3Bのエンコーダーには別の
Qwen Research Licenseが適用されます**。その[LICENSE第2.b項](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE) は:

> If you are commercially using the Materials, you shall request a license from us.

訳: 「本資料を商用利用する場合、当社にライセンスを申請しなければなりません。」

AuKがMITであることだけから、組み合わせ全体の商用利用を無条件に許可されたと扱わないでください。
取得した各モデルのLICENSE/NOTICEを保持し、導入時のrevisionに対応する条件を確認してください。
このリポジトリはモデル重みを同梱しません。録音・声・歌詞は利用権限のある素材を使用してください。
詳細は [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES.md) を参照してください。

## 実行確認

アプリ起動後、CPUの実worker経路を確認します。入力を省略した場合はスモーク用の合成正弦波を作り、
通常のアップロード・Run登録・worker実行・WAV保存を通します。既存素材を編集しません。

```powershell
.venv\Scripts\python.exe scripts/smoke_audio_edit.py --engine cpu
# AuKは実録音・実重み・GPUが必要。失敗を合成音で埋めません。
.venv\Scripts\python.exe scripts/smoke_audio_edit.py --engine auk --variant flash --input D:\audio\voice.wav --seconds 2 --timeout 600
```

スモークは原本一致、出力SHA-256、PCM24ヘッダー、ネイティブモノラル、親Artifact、実worker PIDを確認し、
`.tmp/audio-smoke/report.json` と出力WAVを残します。音声の意味・音質を自動で合格にするテストではありません。

```powershell
python -m pytest tests/backend/test_audio_edit.py -q
python -m pytest tests/backend -q
npm --prefix frontend test -- src/components/audio
npm --prefix frontend run build
# CPU実workerのブラウザー検証。API環境のPythonをPATHへ入れてから実行。
$env:E2E_AUDIO = '1'
npm --prefix frontend run test:e2e
```

Linuxのブラウザー検証は `E2E_AUDIO=1 npm --prefix frontend run test:e2e` です。
このモードは専用の実サーバーを起動し、従来のreference workerへ差し替えません。
本番フロントエンドのビルドとPlaywrightブラウザーの導入が必要です。

## 保存・復旧・既知の限界

Run/Take/Artifactは既存SQLiteとoutputs、メモ・範囲・作業状態はstate_dirの
`audio-workspace.sqlite3` に保存されます。バックアップ時はアプリを停止し、両DBとoutputsを一緒に保管します。
原本・編集元・編集結果は履歴の自動保持件数により削除されないよう保護します。**非表示は削除ではないため、
ディスク容量は減りません。** この版には派生グラフを壊さない一括完全削除のUIはありません。

GPU編集は既存スケジューラーの排他GPU枠を使います。MiniMaxがロード済みなら、Models & Runtimesから
UnloadしてからAuKを使ってください。GPU情報取得失敗、空きメモリー不足、venv不在、重み不足は実際のエラーを
表示します。CUDAが使えないときにAuKをCPUやダミー生成へ黙って切り替えません。

キャンセルはチャンク境界で協調停止します。実行中の1回のAuK生成が即座に中断する保証はありません。
強制停止が必要なら既存Runtime画面のプロセス停止を使います。中断・失敗した部分結果を完成テイクとして公開しません。
長さの大きく異なるモデル出力を勝手に伸縮して成功にしません。モデルフレーム丸め相当の150 msまでだけを補正します。

DAWのマルチトラック配置、伴奏との自動再ミックス、任意楽器のステム分離、サンプル精度の歌詞アライメント、
音質を保証する自動マスタリングは含みません。編集したボーカルは別トラックとして書き出して扱ってください。
