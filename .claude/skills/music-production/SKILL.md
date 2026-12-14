---
name: music-production
description: Produce, arrange, cover, or regenerate songs from a user's audio or text using LocalMusicStudio, SheetSage2 and ACE Music v1 Flash. Use for requests to make a song or preserve the melody and lyrics while changing style or vocals, without requiring the WebUI.
---

# 音楽制作（エージェント用）

参考曲名・過去の分析・好みを使う依頼では、入力準備の前に [music-reference](../music-reference/SKILL.md) で曲別の知識と出典区間を引き、旋律・伴奏・構成など指定された役割を新しい制作条件に変換する。新曲では既存の録音や採譜を丸ごと渡さない。分析・調査だけの依頼は同スキルで完結する。譜面やDAWなど出力先が指定された場合は該当する工程だけを使う。

ユーザーが曲を作る／既存曲をアレンジする依頼をしたら使用する。UI操作の案内だけで終わらず、依頼された実音源を作って保存・検証する。リポジトリの AGENTS.md に従う。Windows では Windows ネイティブの既存環境を使う。推論は公式エンジンのまま。

## 1. 入力・曲の特定・歌詞の準備

- 音源ファイルと希望する曲調・歌声・アレンジを確認。歌詞ファイルはユーザーに必須で要求しない。曲名や歌手はまずファイル名（拡張子除外、番号・品質・版表記を整理）、埋め込みタグ（ffprobe 等の既存ツール）、依頼文から推定する。曲名と歌手を検索して、同名曲・別版・TVサイズ・カバー・言語違いを取り違えない。曲名から無関係なジャンルを連想せず、参考曲の実際の音楽的特徴を調べる。
- 原曲の歌詞を維持するカバーでは、提供済み歌詞を優先。それがなければ曲名・歌手で自分から検索し、公式・正規の歌詞提供元を確認する。利用・取得が許可された歌詞（ライセンス、ユーザーの権利、正規API等）を自動取得できる場合は、その条件の範囲で制作入力として保存する。アクセス制限や規約を回避しない。一般の歌詞掲載ページを無断で全文転載・公開しない。
- 取得が許可された全文を用意できない場合は、ユーザー提供音源を既存の音声認識／歌声分離環境でローカル文字起こしする。必要なら docs/AUDIO_EDITOR.md の既存AuK歌声抽出を利用し、利用可能なローカルASRを調査する（このSkill自体はASRや歌詞検索APIの新規実装ではない）。曲名で確認した版・構成と照合し、歌唱音声の聞き取り誤りを点検する。全文が確実に取得できなかったこと、ASR由来の不確かな箇所を明記する。歌詞を捏造しない。権利・曲の同定・認識が解決できず、原詞維持が必要な場合のみユーザーに確認する。
- 原詞は改変せず保存し、制作向けに別ファイルを作る。日本語の括弧ルビは実際の歌唱読みを採用、難読語・読みの曖昧な漢字のみかなにする。原詞の語句、意味、順番、英語の発音、繰り返しは保持する。実際の曲構成に沿って [Intro] / [Verse] / [Chorus] / [Bridge] / [Outro] 等のタグと歌唱フレーズの改行を付ける。歌詞の出典、取得・転記方法、版、読みの判断、不確実性を制作メモに記録する。歌詞の全文をチャット報告やGitに含めない。
- 新規歌唱曲なら依頼に沿ってオリジナル歌詞を作成。インストなら lyrics は空。明示的な音声クローン等を依頼されていない場合、歌声はcaptionで特徴を指定する。音源がない新規曲では採譜を省く。

## 2. 作業場所・GPUの確認

- 元音源・歌詞は読み取り専用扱い。成果物はユーザー指定フォルダ（未指定ならリポジトリの Git 非追跡の outputs/ 配下の新規制作フォルダ）、一時物は .local/tmp/<制作ID>/。実体と既存差分を確認する。公開リポジトリに音源、歌詞、実行記録、ローカル絶対パス、モデル、認証情報を入れない。
- docs/ACE_MUSIC_FLASH.md、backend/acemusic_flash/contracts.py、scripts/acemusic_service.py、現在の構成を確認。GPU利用状況・LocalMusicStudioのキュー・モデルロード状態・他ジョブを確認し、競合するなら準備作業まで進める。既存ジョブやサービスを勝手に停止しない。
- 採譜→採譜プロセス終了・GPU解放→ACE生成の順。既存ランタイムを再利用し、モデル・venvを勝手に重複取得しない。生成後の再採譜もACEの利用状況を確認してから行う。

## 3. 原曲の採譜（カバー時）

- ffprobe等で音源の実長・サンプルレートを確認。必要ならffmpegで一時領域に44.1 kHz WAVを作る（原本は不変）。
- LocalMusicStudioの既存Composition採譜API（backend/composition/api.py）または同じローカルSheetSage2を用いる。ACE Music v1 Flashの通常生成にMP3を直接渡すのではなく、ABC譜を score に渡す。LocalMusicStudioでは公式の音源→譜面連携は未実装のため、必要なら次の補助CLIを使う。
- 既存の管理対象SheetSage2 Python（Windows: .runtime/venvs/sheetsage2-py31117/Scripts/python.exe、現行runtime_paths.pyで再確認）と設定済みSheetSage2/MERT-v2-FullSongの実在パスを使う。モデルは信頼済みローカル資産のみ。
- scripts/music_production/transcribe.py はfullとmelody-onlyを同一ロードで抽出し、ABC・MIDI・構造・診断レポートを保存する。実行例（パスは実環境に置換）:

```powershell
& .runtime/venvs/sheetsage2-py31117/Scripts/python.exe -B scripts/music_production/transcribe.py --audio "<一時WAV>" --model "<SheetSage2>" --encoder "<MERT-v2-FullSong>" --out "<新規採譜フォルダ>" --temp-dir "<repo内のタスク一時フォルダ>"
```

- ABCのK:、Q:、拍子、Vocal/Ins、曲構成、採譜エラーや極端な音域・無音を確認。fullは和音も拘束し、melody-onlyは伴奏の自由度を確保する。両者を比較して選ぶ。移調が必要なら音符・調・和音を整合させ、元譜と編集差分を保存。単なるジャンル変更なら原テンポ・調をまず基準にする。採譜が不良なら区間・音源版・既存採譜経路を調査し、失敗したまま「原曲再現」と主張しない。

## 4. プロンプトと生成

- Captionはジャンル、テンポ、音色、楽器、リズム、ベース、歌声、曲構成、各セクションの演出、避けたい特徴を具体的に書く。必要に応じて英語の音楽用語を使う。歌唱言語は歌詞と整合させる。参考曲の音楽的特徴を言語化する。
- 現行Flashの制約は caption + lyrics 合計4096文字、scoreはK:ヘッダー付き、durationは最大600秒、seedは32bit整数（現行契約を確認）。ユーザーが長さを指定しないカバーは原曲構成・長さを目標にする。収まらない場合はcaptionを整理し、歌詞を勝手に切らない。
- まず同一caption/lyrics/seedでfull譜とmelody-only譜の短い試聴版（例えば60〜80秒）を生成し、必要に応じて2〜4方向のcaption・seedを比較する。単純な依頼なら比較本数を減らす。前回の特定のジャンル、seed、長さは固定要件ではない。
- LocalMusicStudioの管理キュー（Run/Take）を優先。独立したファイル制作で直接APIを使う場合、同じ公式サービスを使い、LocalMusicStudioのキューと競合させない。scripts/acemusic_service.py status/start/stop を使い、起動済みサービスのモデル・出力先・readiness・busyを確認する。起動は必要時だけ。
- scripts/music_production/render.py は公式のローカルHTTP APIに順次送信し、request/session/events/plan/score/WAV/FLAC/Opus/runを保存する。直接APIの成果物はLocalMusicStudioの管理Takeとして自動登録されない。出力先は manifest のあるフォルダからの相対パス（新規フォルダ）で指定し、歌詞・ABCはUTF-8のテキストファイルから読み込める。

```json
{
  "defaults": {"abc": true, "streaming": true, "duration": 60},
  "jobs": [
    {"name": "preview-full", "out": "previews/full", "body": {"caption": "Describe the desired arrangement", "seed": 1001}, "lyrics_file": "lyrics_sung.txt", "score_file": "transcription/full.abc"},
    {"name": "preview-melody", "out": "previews/melody", "body": {"caption": "Describe the desired arrangement", "seed": 1001}, "lyrics_file": "lyrics_sung.txt", "score_file": "transcription/melody.abc"}
  ]
}
```

```powershell
& .venv/Scripts/python.exe scripts/acemusic_service.py status
# GPU・キューが空いていてサービスが未起動の場合のみ start
& .venv/Scripts/python.exe scripts/music_production/render.py --jobs "<制作フォルダ>/jobs.json" --check
& .venv/Scripts/python.exe scripts/music_production/render.py --jobs "<制作フォルダ>/jobs.json"
```

- 多数のseedを試す必要がある場合だけ、公式APIの music:false で計画だけ生成し、モデルが書き直したcaptionが意図から逸れていないか確認する。render.py の body に music:false を指定できる。計画選別は音質評価ではない。上位少数を同じ条件・seedで実音源にし、実際に再評価する。計画と本生成の一致を仮定しない。無制限の大量生成はしない。
- 途中失敗・通信途絶では request/session ID/ログを先に確認。曖昧なPOSTの結果を自動再送しない。render.py は既存完成品を同じリクエストの場合だけ再利用し、不完全な出力先は上書きしない。別出力先を使う前に元セッションの状態を確認する。

## 4a. 外部音源の音響参照・続きの生成（任意・実験的）

標準の採譜＋ABCカバーを変更しない。元音色を参照したい、または提供音源の続きを生成したいという明示的な依頼の場合だけ、[外部音源モード](../../../docs/ACE_MUSIC_FLASH_EXTERNAL.md) を検討する。音響参照を求めない大幅アレンジでは従来経路を優先する。コミュニティモデルは研究・個人用途の非商用限定で、音質・再現性は保証されない。

- `scripts/music_production/flash_external.py status --verify-hashes` で任意導入のアセットを確認する。未導入なら依頼目的に応じて install（referenceだけなら --reference-only）を使う。既存YuE2/Flash環境を再利用する。
- 通常WebUI/backendと公式Flashサービスを終了し、GPUが空いている場合に限る。独立CLIであり、管理キューと同時に動かさない。別の利用者やJobが使用しているサービスを停止しない。
- referenceモードは最大40秒の音楽トークンと任意のABC譜・歌詞・captionで新しい曲を生成する。continueモードは原音の保持範囲を0.08秒単位に合わせ、音響潜在表現とトークンを使って続きを生成する。durationは保持音源を含めた全体の秒数。prepareとrenderは分離でき、準備済み成果物を再利用できる。
- CLIの詳細・制限は外部音源モードのドキュメントを参照する。結果は管理Run/Takeへ自動登録されない。音質・継ぎ目・原曲との関係を評価し、未検証の結果を完成品扱いしない。

## 5. 品質確認・完成

- 短尺を選んだら、原曲の全構成を含む長さで最終候補を生成する。短尺プレビューや計画だけを完成品としない。
- WAV/FLACと軽量試聴用の .opus が開けるか、実長、サンプルレート、クリップ、無音、途切れ、歌詞抜け、発音、メロディ、歌声、曲調、伴奏を点検。試聴できる手段があれば実際に比較試聴する。聴取できないなら明示し、分析やメタデータだけで聴感品質を保証しない。
- メロディ維持が重要なら生成曲をSheetSage2で再採譜し、原曲と拍単位の音高クラス一致、歌唱区間の一致、BPM/調性、移調・オクターブ差を比較する。補助CLI scripts/music_production/compare_melody.py を利用可（4分割/拍、全体オフセット探索、診断的な目安であり聴感保証ではない。拍子や意図的移調に留意）。
- 成果物は最終WAV/FLACと同名の軽量 .opus、必要なら短尺候補、採譜、使用したcaption/lyrics/score/seed、リクエストとQA・出典メモを整理して保存。ユーザーには完成ファイルの実パス、実長、候補の差、検証結果、不足・制約を日本語で報告。
- すべての音源出力（短尺候補・最終版）に、WAVを保持したまま同名の .opus（FFmpeg/libopus、64 kbps VBR、compression_level 10、ステレオ維持）を自動生成する。render.py と管理キューの共通保存処理が対応済み。独自経路でWAVを生成した場合は backend.opus_export.export_opus(Path(...)) を呼ぶ。FFmpegがPATHにあること、.opus がデコードできることを確認し、共有・試聴向けには .opus の実パスとサイズを報告する。変換失敗時は原本を保護し、失敗を報告する。render.py の完成済みWAVは同一manifestの再実行で再推論せず軽量版を補完できる。
- 自分が起動した不要なサービスと採譜プロセスを停止し、既存サービス・他ジョブは維持する。自分の不要な一時物のみ清掃。実行履歴や私的制作素材をコミット・公開しない。

## 手順の根拠

過去の実制作では、原曲を採譜してfull/melody-onlyのABCを作り、ルビを調整した歌詞とcaptionで同一seedの80秒プレビューを2本生成できた。計画captionのスクリーニングも行ったが、最終フル尺の制作・試聴品質確認は中断されており、完成・品質保証の実績ではない。補助CLIはこの手順を一般化したもの。公式API・モデルの変更時は現行仕様を優先する。
