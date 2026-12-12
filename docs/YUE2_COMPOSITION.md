# YuE2 作曲ワークスペース

Package: `LMS-YUE2-20260914-010433`
基準: `main / 238a63bee714e181b3b93e34365fea2e195a60fc`

74_LocalMusicStudioの既存 **Studio → Engine → YuE2** で操作します。
MiniMax・ACE-Stepの作曲画面、Audio EditのAuK・CPU編集も同じアプリに残っています。

## 操作

1. 既存Caption欄に曲調、Lyrics欄に歌詞を入力します。
2. 「参照音楽を取り込む」でローカル音楽を取り込みます。原本・WAV・ハッシュは既存の素材管理に保存されます。
3. 波形または開始／終了秒で1～300秒を指定し、「選択範囲を試聴」で確認します。
4. 「選択範囲を採譜」を実行し、完了テイクの「採譜メロディーを適用」を押します。
5. ピアノロールで音符を追加・削除し、音高・開始位置・長さを変更できます。歌唱／楽器の2パートとBPMを扱い、4小節ずつ試聴できます。
6. 「このメロディーをYuE2のABC条件に使用」を有効にして、実際に渡すABC譜を確認します。
7. 「YuE2で生成」を押します。GPU待ち・モデルロード・生成は既存の実行管理を通り、結果のWAV、ABC、設定、モデル識別情報を保存します。
8. 結果を並べて試聴・比較し、WAV保存または「この歌詞・メロディー・条件を再利用」で次のテイクを作成できます。

参照ファイル・範囲を変更すると採譜の適用状態は無効になります。新しい範囲を再採譜してください。
「参照を解除」後は、自分で編集したメロディーだけを有効にして作曲することもできます。
譜面のJSONとABC、作曲条件JSONは個別に書き出せます。

## 何が反映されるか

- YuE2の公式APIは `style`、`lyrics`、`abc`、`cot`、`seed`、CFG等を受け取ります。
- 参照波形をYuE2へ直接入力するaudio-prompt APIはありません。**SheetSage2で選択音声を採譜 → 編集したメロディーをABCとしてYuE2へ渡す**経路です。
- 音高・リズムは生成条件です。声質、原曲の音色、ミックス、原曲の演奏との完全一致、音節と音符の厳密な対応は保証しません。
- ピアノロールは一定BPM・4/4・16分音符単位、各パート単旋律です。採譜時の和音、拍子変化、テンポ変化をそのまま保持するエディターではありません。採譜の原ABCも別途保存します。
- 採譜の自動推定を確認・修正してください。音域はMIDI36～96。重複ノート、非有限数、範囲外入力をAPIでも拒否します。
- `cot=full`はモデルの和声計画モードです。ピアノロール自体には和音編集はありません。
- 秒数を保証する生成制御は提供しません。生成トークン上限到達は「途中で終了」と表示します。
- メロディー試聴はブラウザーの簡易音源です。YuE2の歌声や最終音色のプレビューではありません。

## 配置・導入

Windows既定配置先: `models`。`YUE2_MODELS_DIR`で初回登録先を指定できます。
登録後の配置先は既存モデル管理のinstallation行が正です。
Linuxの既定はリポジトリ内 `models`。API側にtorchを追加せず、専用環境を利用します。

```powershell
# 1回の実行でengineを1つだけ選択する。Windowsのmanaged YuE2/SheetSage2にはuv 0.13.5以上を明示。
$uv = 'PATH\TO\uv-0.13.5.exe' # Windows YuE2/SheetSage2で使うuv 0.13.5以上の実行ファイルを選択
.venv\Scripts\python.exe scripts\setup_yue2.py --engine yue2 --uv $uv
.venv\Scripts\python.exe scripts\setup_yue2.py --engine sheetsage2 --uv $uv
.venv\Scripts\python.exe scripts\download_yue2.py
.venv\Scripts\python.exe scripts\download_yue2.py --check
```

- Windows YuE2: `.runtime/venvs/yue2-py31117`。baseがない新規環境ではuv管理インストーラーでCPython 3.11.17 (build `20261021`) をrepo内 `.runtime/python` に導入し、`<base>/BUILD` の内容が `20261021` と完全一致すること、実行ファイルhash・Python identity・resolved baseを検証してからYuE2 venvを作ります。compile date はBUILD markerの代替にしません。baseが既にあれば再導入せず検証して再利用し、不完全または不一致なら停止します。37 packageをversion/hash固定・wheel-onlyで同期します。YuE2 inference wheelは固定revisionの公式URLとSHA256で直接指定し、torch/torchaudioは `2.10.0+cu128`、transformersは `4.57.6` です。
- Windows YuE2のwheel lockは [requirements/yue2-win-py31117-wheels.lock](../requirements/yue2-win-py31117-wheels.lock) です。source buildは許可せず、PyPI/PyTorch cu128と固定revisionの公式YuE2 inference wheelだけを使います。
- Linux YuE2: 既存 `.venv-yue2` のsetup経路を維持します。
- Windowsの旧 `.venv-yue2` はrollback用に保持します。`YUE2_WORKER_ENV=.venv-yue2` を明示指定できます。canonical `yue2.cuda` profileが旧既定pathを指す場合だけ新managed pathへメモリー上で移行し、DBは書き換えません。
- Windows SheetSage2: `.runtime/venvs/sheetsage2-py31117`。uvの管理インストーラーでCPython 3.11.17 (build `20261021`) を `.runtime/python` に導入し、requirements lockの39 packageをhash検証して同期します。torch/torchaudioは公式 `2.8.0+cu128` wheel、certifiは `2026.10.19` です。
- Windows SheetSage2の同期はlock内38 packageにwheelのみを許可し、hash固定した `pretty_midi==0.2.10` だけにsource buildを許可します。build backendはisolated `setuptools==78.1.1` です。
- Windowsでmanaged YuE2/SheetSage2を導入するときは `--uv <実行ファイル>` で使用するuvを明示します。uv 0.13.5未満は拒否します。どちらのengineも同一のbase-only helperを使い、baseが存在しないときだけ公式uv管理インストーラーでrepo内にCPython 3.11.17 build `20261021` を導入します。既存baseはhash・Python identity・build markerを検証して保持し、不完全・不一致のbaseを上書きしません。このsecurity更新作業では既に受入済みのbaseを保持し、再導入していません。
- Linux SheetSage2: 既存 `.venv-sheetsage2` 配置を維持します。
- Windowsの既存 `.venv-sheetsage2` はrollback用に残します。`SHEETSAGE2_WORKER_ENV=.venv-sheetsage2` を設定すると、その既存環境を明示選択できます。canonical `sheetsage2.cuda` profileが保存済みの既定pathを指す場合、Windowsの新しい既定pathへの移行はメモリー上だけで行い、DBを書き換えません。
- Windowsでは公式 `torch-eager` 経路を使用します。Windowsのtorch wheelに含まれないFlashAttention専用高速経路は使いません。Linuxでは公式 `torch` 経路を使用します。
- setupは1回に1 engineだけを導入します。`setup_yue2.py --check` のCUDA可用性検査は行わず、このsetupではCUDA API、モデルロード、推論を実行しません。Python/import/証明書の確認はfresh processで行います。実GPUでのSheetSage2品質検証は別途必要です。
- 生成・採譜はローカルファイルだけを読み、外部生成APIやASRを呼びません。入力デコードは既存の素材取込処理で行い、採譜には選択範囲の波形配列を渡します。
- 取得はrevision固定、再開可能なHTTP転送、公式LFS SHA256確認、取得記録を利用します。モデルロード時も取得記録と実ファイルを照合します。

| モデル | 固定revision | 重みサイズ |
|---|---|---:|
| m-a-p/YuE2-3B | 29b3558dd46954a0cd9021dc76d5c91864a0f1c7 | 7,261,441,640 bytes |
| m-a-p/YuE2-Vae | 9a94e1d0ea9f8087e98f77fa88df4a4068104d2a | 530,512,720 bytes |
| m-a-p/SheetSage2 | eab522a8168e8b8b8c4856bf8609cd86198f01fe | 228,738,564 bytes |
| m-a-p/MERT-v2-FullSong | d8ba1c745e733b3908ce6ad16ebeb17ac7600a42 | 2,529,812,848 bytes |

## 保存と再開

下書きは既存audio-workspace SQLiteの `composition:<project-id>`（未選択時default）へ保存します。
歌詞・曲調・seed・音符・BPM・参照範囲・採譜Run・有効な条件・生成上限を一緒に保存します。
Structuredの各欄とInstrumental切替前の歌詞も保存します。エンジンを切り替えて戻ると、そのプロジェクトのYuE2下書きが復元されます。プロジェクト未選択の下書きもページ再読込後に開けます。
変更の自動保存と画面移動時の保存は同じ順序で処理します。ブラウザーを閉じる前に「サーバーに保存済み」を確認してください。下書きの読込エラーはパネル内から再試行できます。

生成は編集途中の下書きから独立したスナップショットを持ち、実入力ABCと生成結果は既存Run/Takes/Artifactsへ保存されます。
プロジェクト選択時には参照と採譜Runの整合性などを確認してから、全条件を持つComposition Versionを作ります。
生成中に編集しても実行中Runは変わりません。サーバー再起動後も下書きと完了結果を開けます。
失敗・中止した生成でも、結果カードから送信済みの歌詞・メロディー・seed・条件を戻せます。履歴の「YuE2の条件を再利用」も同じ条件をStudioへ戻します。待機中の採譜と、保存前のYuE2生成は結果カードから中止できます。

このPCでは73が8000番ポートを利用しているため、74の検証・利用URLは `http://127.0.0.1:8074` です。
同じポートで起動する例:

```powershell
$env:MINIMAX_PORT='8074'
.\start.bat
```

## 一次資料・ライセンス

- [YuE2公式モデル・API・cover手順](https://huggingface.co/m-a-p/YuE2-3B)
- [SheetSage2公式採譜API](https://huggingface.co/m-a-p/SheetSage2)
- [YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae)
- [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong)

重みはCC BY-NC 4.0。アプリのライセンスとモデル重みの利用条件は別です。
取得した各ディレクトリに公式LICENSE・THIRD_PARTY_NOTICESを保存します。
