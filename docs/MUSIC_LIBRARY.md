# 曲を聴き、次の制作で使う

このリポジトリで「この曲を分析して残して」「Aの旋律とBの伴奏で」「以前の好みを使って」と依頼すると、[music-reference](../.agents/skills/music-reference/SKILL.md) が曲と時刻を特定し、使える関係を制作条件に翻訳する。通常は下のコマンドを自分で実行する必要はない。参照した内容はファイルに残る。生成モデルやエージェントの重みは更新しない。

## 取り出す

リポジトリ直下の PowerShell から既存環境を使う。以下の曲名とIDは書式例。実在するIDは `list` で確認する。

```powershell
$python = '.venv/Scripts/python.exe'
$library = 'scripts/music_production/music_library.py'
& $python -B $library list
& $python -B $library show '曲名A'
& $python -B $library find '返事'
& $python -B $library find --role harmony
& $python -B $library taste
& $python -B $library brief 'melody=曲名A' 'arrangement=曲名B' 'rhythm=曲名B'
& $python -B $library brief 'melody=song-a#landing' 'arrangement=song-b#reply'
& $python -B $library check --sources
& $python -B $library page song-a
```

- `list` と `show` は作品と分析全文を返す。IDを第一候補にし、次に曲名・別名の完全一致、最後に曲名・別名・歌手表記・IDの部分一致を探す。全半角と英字の大小は正規化する。複数候補なら版を特定してIDで選ぶ。ID指定の `show` と `page` は他曲の編集中も独立して読める。
- `find` は技法と、その出典の文章を検索する。候補を絞って `brief` に渡す。担当は `melody` 旋律、`harmony` 和声、`rhythm` 拍とリズム、`form` 構成、`arrangement` 編曲、`vocal` 歌唱、`sound` 音色、`mix` 音響。技法IDを省くと担当の全候補を返す。出典の `song-a@2/turn` は、曲ID、改訂番号、区間IDを表す。
- `page` は `data/music_knowledge/pages/<id>.html` に聴き比べ用のローカルページを作る。ブラウザで直接開き、区間ボタンで再生、ループ、減速。技法と根拠は相互リンク。生成済みページは同じコマンドで置き換わる。音は元ファイルへの相対参照で、再生はブラウザのコーデック対応とパスに依存する。コンテナ表示が長くても区間は音声の終端まで。資料だけでも読める。
- `check` は全曲の記録形式・切れた参照・区間の穴と重複・同一ファイルの重複登録・評価の宛先を調べる。`--sources` で原本のSHA-256も再計算する。音楽的に正しいかは必ず耳で判定する。

## 新しい曲を加える

1. 依頼された録音を特定する。実際に使う版の音声ストリーム・開始位置・長さを調べる。再生用ページにはブラウザで音声と時刻がそろい、最初の音声トラックが対象になるファイルを使う。ずれがある映像なら音声起点と映像起点を混同せず、再生できる正規の音源を使う。ページの仕様だけを理由に原本を移動しない。
2. スキルに従い、通して聴く→反復を対照する→有力な仮説に必要な測定を行う→反例を再聴する。曲の長短に応じて粒度を選ぶ。分析中のファイル・途中の採譜はリポジトリ内のタスク用一時領域だけに置く。
3. `data/music_knowledge/songs/<id>.json` をUTF-8で一つ追加する。下の例は架空の構造見本。確認できた事実と出典を記入する。実在しない曲を登録しない。特に根拠の強い比較を `comparisons` に入れるとページ先頭から切り替えられる。
4. `check --sources` と名前検索、出典からの再生、用途を絞った `brief` を確認。別作品を追加しても他曲を書き直す必要はない。同一ファイルは既存のIDを使う。再エンコードはハッシュが違うので、楽曲名・版・時間・音を照合してから重複を判断する。
5. 訂正では該当の記録だけ変更し、`revision` を上げて `methods` に変更理由を書く。出典や評価に使ったIDは意味を変えず保つ。旧説が重要なら反証と併記する。ページを再作成する。原本を移した場合は同じハッシュを確認して `source.path` を直す。別テイクには別IDを与える。

### 最小の書式

```json
{
  "schema": 1, "revision": 1,
  "id": "song-a", "title": "曲名A", "aliases": ["別名A"], "artist": "演者未確認",
  "source": {
    "path": "outputs/example.wav",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "seconds": 8
  },
  "pulse": "4拍子、約120 BPM", "overview": "独奏の問いに合奏が応じる。",
  "methods": ["実際に確認した版、聴いた範囲、計測方法、残る不確実性を書く。"],
  "sections": [
    {"id":"call","start":0,"end":4,"title":"問い","heard":"単音で終わる。","reading":"返事を待たせる。","confidence":"聴取 高"},
    {"id":"reply","start":4,"end":8,"title":"返事","heard":"二声が同時に入る。","reading":"視点が変わる。","confidence":"重なり 高／編成 未確定"}
  ],
  "details": [],
  "comparisons": [{"title":"音数の変化","anchors":["call","reply"]}],
  "techniques": [{
    "id":"landing", "roles":["melody","arrangement"], "family":"応答の配置",
    "title":"問いの終音だけを返事に残す", "anchors":["call","reply"],
    "effect":"声数が変わっても一続きに聞こえる。",
    "score":"先の終音を次の内声に移し、新しい上声を加える。",
    "daw":"受け渡しの直前で独奏を切り、合奏を同じ音域から始める。",
    "prompt":"Pass the last solo note to the inner voice of the answering ensemble.",
    "risk":"残響が長ければ同音のアタックをずらす。",
    "test":"内声を外し、応答が別の場面に聞こえてしまうかを比べる。"
  }]
}
```

IDは英小文字・数字と区切りのハイフン。秒は音声先頭が0、終点を含まない。全体地図の `sections` は先頭から末尾まで連続させる。`details` は重複可能な局所観察。両者を通じてIDは一意。測定で裏づけた言葉、耳で捉えた事実や採譜候補を `heard` に区別して書き、効果の解釈を `reading` に置く。`confidence` には判断の根拠と弱い部分を明記する。

`comparisons` には聴き方を示す `listen` と比較表 `table` を追加できる。表は文字列の二次元配列で、見出し行の後に `anchors` と同じ順序で1区間1行を置く。値の単位・分母・比較対象・測定窓を明記する。

`techniques` の `anchors` は必ず同じ録音の具体的な区間IDを指す。`family` は比較する観点。既存の観点と本当に同じ働きなら名前をそろえる。似た音色でも働きが違う場合は分ける。1曲の中で同じ技法が何度出ても、横断集計では1曲と数える。

## 再計測する

音響測定は任意。既存のNumPy・SciPy・FFmpegを使用し、音源をメモリで復号する。長大な収録は必要な楽曲区間に絞り、時刻の基準を残す。採譜は必要に応じて [制作スキルの採譜手順](../.agents/skills/music-production/SKILL.md) を利用し、結果の `full` フォルダーを指定する。

```powershell
$evidence = 'scripts/music_production/music_evidence.py'
& $python -B $evidence levels $media 12.2:20.2 36.2:44.2
& $python -B $evidence levels $media 12.2:20.2 --beat-lab "$full/beat.lab"
& $python -B $evidence compare $full 12.2:20.2:2 36.2:44.2:3
```

- `levels` は左右2chを44.1 kHzで扱う。全帯域は左右の平均電力、低域35–120 Hzと高域6–12 kHzは中央成分を全曲連続で4次Butterworth帯域通過処理したRMS。基準は振幅1、下限は約−120 dBFS。S/Mは左右差と和のRMS比で、片側成分がほぼ無音ならnull。追加の拍別低域は各拍頭の12〜152 msを使った中央値。音量の知覚や個別トラックのレベルとは区別する。
- `compare` は `開始秒:終了秒:主音` で同じ拍数の区間を渡す。境界は `beat.lab` の拍時刻を用いる。主音はC=0、D=2、E♭=3。歌メロの発音頭を拍内で線形補間し、既定で1拍4分割の最寄りへ量子化する。三連系は `--steps 3` などへ変更する。位置の衝突があれば細分を再検討する。先頭区間に対する発音位置の共通数と和集合、共有位置だけの相対音高一致数、主音から半音単位の12クラス別発音数を返す。休符同士は一致に数えない。オクターブ、音の長さ、声質、スイングの同一性を表さない。空集合は判断材料にならない。

## 好みと創作への接続

冒頭の引きを改善するときは、[歌のフックからイントロを作る](MUSIC_INTRO.md) の比較手順を使える。改訂前後を別の録音として扱い、本人が評価した版と、制作者が考えた理由を区別する。

本人が述べた評価だけを、任意の `data/music_knowledge/feedback.json` の配列に追加する。評価対象の `song`、任意の `technique`、`verdict`（`like`、`avoid`、`mixed`）、適用条件の `context`、本人の意図を要約した `note` を残す。曲を分析に出した事実から全技法を好みとみなさない。訂正は該当する記録に反映する。

```json
[{"song":"song-a","technique":"landing","verdict":"like","context":"静かな弦楽曲の間奏","note":"楽器が入れ替わる瞬間が好き"}]
```

`taste` は異なる曲での出現と本人の評価を別々に返す。制作では明示指定を優先し、次に同じ条件の評価と反例を確認する。共通性だけから作った仮説は一度に一つ程度に絞る。

複数曲の `brief` は選択材料。たとえばAの歌の休みが1拍、Bの返答が2拍なら、先に守る対象を決める。Aの語尾を守る場合はBの音色と着地だけを残し、返答を1拍に収める。採用した出典、維持した関係、新しく書いた音・言葉、捨てた候補と理由、完成後の確認結果を非公開の制作メモに残す。生成モデルへの指示は各技法の `prompt` を取捨選択し、セクション順の短い指示に統合する。

## 保管

本人が指定した曲別分析JSONは非公開リポジトリで追跡する。新規の記録は既定で除外される。clone後は音源なしでも検索・参照できる。ページの再作成には原本を記録した相対パスに置く。保管対象は `songs/`、存在すれば `feedback.json`、対応する原本。ページは再構築できる。研究データや歌詞を公開リポジトリへ入れない。作業用キャッシュや採譜全量は残す必要がない。
