"""Code-owned editing operations, validation and reproducible segment plans.

The 29-second budget deliberately leaves space for AuK VAE frame rounding
under the upstream ComfyUI source+target 30-second guard. Long-form support is
application-owned, not an upstream model guarantee.
"""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AUK_REVISION = "fa94a87d3d47905a9f3de2bf7f7a22c0471fe61e"
SEQUENCE_BUDGET = 29.0
MAX_AUDIO_SECONDS = 1800.0
MAX_SAFE_SEED = 2**53 - 1


def field(name: str, label: str, kind: str = "text", **kwargs: Any) -> dict:
    return {"name": name, "label": label, "kind": kind, **kwargs}


def operation(id: str, label: str, group: str, *, engine: str = "auk", chunkable: bool = True,
              fields: list[dict] | None = None, description: str = "") -> dict:
    return dict(id=id, label=label, group=group, engine_id=engine, chunkable=chunkable,
                fields=fields or [], description=description)


OPERATIONS = [
    operation("denoise", "ノイズ除去", "クリーンアップ", description="背景ノイズを除去。除去強度の数値制御はモデルにありません。"),
    operation("dereverb", "残響除去", "クリーンアップ"),
    operation("enhance", "音声強調", "クリーンアップ", description="全話者を残し、ノイズと残響を除去します。"),
    operation("restore", "音質修復", "クリーンアップ", fields=[field("damage", "修復対象", "select", options=["telephone effect", "muffling", "clipping", "dropouts"], default="muffling")]),
    operation("vocals", "歌声を抽出", "分離", description="歌声のみ。ドラム・ベース等の楽器別ステム分離ではありません。"),
    operation("human_voices", "すべての人声を抽出", "分離"),
    operation("speaker_order", "発話順で話者を抽出", "分離", chunkable=False, fields=[field("speaker", "何番目に話し始めた人か", "number", min=1, max=8, step=1, default=1)], description="話者番号がチャンク間で変わるため、短い選択範囲のみ対応。"),
    operation("target_speaker", "発言内容で話者を抽出", "分離", chunkable=False, fields=[field("text", "対象話者が言った言葉")]),
    operation("lyrics", "歌詞を置換", "内容編集", chunkable=False, fields=[field("original", "元の歌詞"), field("replacement", "変更後の歌詞")], description="アカペラ専用。伴奏入りの場合は「先に歌声を抽出」を有効にしてください。"),
    operation("speech_replace", "発言を置換", "内容編集", chunkable=False, fields=[field("original", "元の発言"), field("replacement", "変更後の発言")]),
    operation("speech_insert", "発言を挿入", "内容編集", chunkable=False, fields=[field("text", "挿入する発言"), field("anchor", "挿入位置の発言"), field("position", "位置", "select", options=["before", "after"], default="after")]),
    operation("speech_remove", "発言を削除", "内容編集", chunkable=False, fields=[field("text", "削除する発言")]),
    operation("emotion", "感情を変更", "声・表現", fields=[field("emotion", "感情", "select", options=["happy", "angry", "sad", "fearful", "surprised", "disgusted", "calm", "excited"], default="calm")]),
    operation("timbre", "声質を変更", "声・表現", fields=[field("description", "声の説明（英語・中国語推奨）")]),
    operation("deaccent", "アクセント除去", "声・表現", description="日本語の方言変換品質は未検証です。"),
    operation("whisper", "囁きへ変換", "声・表現"),
    operation("normal_voice", "囁きから通常発声へ", "声・表現"),
    operation("nonverbal_remove", "息・笑い・咳を除去", "声・表現", chunkable=False, fields=[field("sound", "対象", "select", options=["breaths", "laughs", "coughs", "humming"], default="breaths")]),
    operation("nonverbal_add", "非言語音を追加", "声・表現", chunkable=False, fields=[field("sound", "音", "select", options=["breath", "laugh", "cough"], default="laugh"), field("position", "位置", "select", options=["beginning", "end"], default="end")]),
    operation("pitch", "AIピッチ変更", "AI音響編集", fields=[field("semitones", "半音", "select", options=[-3, -2, -1, 1, 2, 3], default=1)]),
    operation("speed", "AI話速変更", "AI音響編集", fields=[field("factor", "倍率", "select", options=[0.5, 0.75, 1.25, 1.5, 2.0], default=1.25)]),
    operation("ai_volume", "AI音量変更", "AI音響編集", fields=[field("db", "dB", "select", options=[-15, -10, -5, 5, 10, 15], default=5)], description="単純な音量調整にはGPU不要のゲインを推奨。"),
    operation("custom", "自由指示", "詳細", chunkable=False, fields=[field("instruction", "AuKへ送る指示（英語・中国語推奨）")], description="未対応の機能を保証するものではありません。短い範囲で比較してください。"),
    operation("tts", "声の説明から音声生成", "音声生成", chunkable=False, fields=[field("description", "声の説明"), field("text", "発話テキスト")]),
    operation("reference_tts", "参照音声から音声生成", "音声生成", chunkable=False, fields=[field("text", "発話テキスト")], description="利用権限のある参照音声を使用してください。"),
    operation("trim", "選択範囲を書き出す", "基本編集", engine="audio-tools"),
    operation("gain", "ゲイン", "基本編集", engine="audio-tools", fields=[field("db", "dB", "number", min=-60, max=24, step=0.5, default=0)]),
    operation("normalize", "ピーク正規化", "基本編集", engine="audio-tools", fields=[field("peak_db", "目標ピーク dBFS", "number", min=-30, max=0, step=0.1, default=-1)]),
    operation("fade", "フェードイン／アウト", "基本編集", engine="audio-tools", fields=[field("fade_in", "フェードイン（秒）", "number", min=0, max=30, step=0.1, default=0.1), field("fade_out", "フェードアウト（秒）", "number", min=0, max=30, step=0.1, default=0.1)]),
    operation("reverse", "逆再生", "基本編集", engine="audio-tools"),
    operation("silence", "選択範囲を無音化", "基本編集", engine="audio-tools"),
    operation("remove", "選択範囲を削除", "基本編集", engine="audio-tools", description="範囲外を保持してリップル削除。元音声は変更しません。"),
]
OPERATION_MAP = {item["id"]: item for item in OPERATIONS}
LENGTH_CHANGING = {"speed", "speech_replace", "speech_insert", "speech_remove", "nonverbal_add", "nonverbal_remove", "custom", "tts", "reference_tts"}


class EditTask(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    operation: str
    source_artifact_id: str | None = None
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: float | None = Field(default=None, gt=0)
    output_mode: Literal["clip", "full"] = "clip"
    parameters: dict[str, Any] = Field(default_factory=dict)
    target_seconds: float | None = Field(default=None, gt=0, le=SEQUENCE_BUDGET)
    chunk_seconds: float = Field(default=12, ge=1, le=14)
    overlap_seconds: float = Field(default=0.1, ge=0, le=0.5)
    seed: int | None = Field(default=None, ge=0, le=MAX_SAFE_SEED)
    num_takes: int = Field(default=1, ge=1, le=4)
    preview: bool = False
    auto_extract_vocals: bool = False
    isolated_vocals: bool = False

    @field_validator("source_artifact_id")
    @classmethod
    def safe_id(cls, value: str | None) -> str | None:
        if value is not None and (not value or len(value) > 128 or any(x in value for x in ("/", "\\", ".."))):
            raise ValueError("source_artifact_id must be a managed ID, not a path")
        return value

    @field_validator("seed", "num_takes", mode="before")
    @classmethod
    def integer_only(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("must be an integer")
        return value

    @model_validator(mode="after")
    def validate_operation(self) -> "EditTask":
        op = OPERATION_MAP.get(self.operation)
        if op is None:
            raise ValueError("unsupported audio operation")
        if self.operation != "tts" and not self.source_artifact_id:
            raise ValueError("select a managed source audio file")
        if self.operation == "tts" and self.source_artifact_id:
            raise ValueError("description TTS does not accept a reference; use reference_tts")
        if self.operation == "tts" and (self.start_seconds != 0 or self.end_seconds is not None):
            raise ValueError("description TTS has no source selection")
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("selection end must be after start")
        specs = {spec["name"]: spec for spec in op["fields"]}
        if set(self.parameters) - set(specs):
            raise ValueError("unsupported operation parameters")
        normalized = {}
        for name, spec in specs.items():
            value = self.parameters.get(name, spec.get("default"))
            if spec["kind"] == "text":
                if not isinstance(value, str) or not value.strip() or len(value) > 4000:
                    raise ValueError(f"{name}: enter text (1–4000 characters)")
            elif spec["kind"] == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{name}: enter a finite number")
                if not spec["min"] <= value <= spec["max"]:
                    raise ValueError(f"{name}: outside supported range")
                if name == "speaker" and int(value) != value:
                    raise ValueError("speaker must be an integer")
            elif isinstance(value, bool) or value not in spec["options"]:
                raise ValueError(f"{name}: unsupported option")
            normalized[name] = value
        self.parameters = normalized
        if self.auto_extract_vocals and self.operation != "lyrics":
            raise ValueError("automatic vocal extraction is only available for lyric editing")
        if self.operation == "lyrics" and not (self.isolated_vocals or self.auto_extract_vocals):
            raise ValueError("lyric editing requires isolated vocals or prior vocal extraction")
        if self.operation in LENGTH_CHANGING - {"speed"} and self.target_seconds is None:
            raise ValueError("this operation needs an explicit target duration")
        if self.operation not in LENGTH_CHANGING and self.target_seconds is not None:
            raise ValueError("this operation preserves duration; omit target_seconds")
        if self.operation in {"tts", "reference_tts", "trim"} and self.output_mode != "clip":
            raise ValueError("this operation exports a new clip")
        if self.operation == "remove" and self.preview:
            raise ValueError("range deletion has no isolated preview; create a full derived take")
        if self.operation == "remove" and self.output_mode != "full":
            raise ValueError("range deletion requires full output mode")
        return self


class AukEditTask(EditTask):
    @model_validator(mode="after")
    def auk_only(self) -> "AukEditTask":
        if OPERATION_MAP[self.operation]["engine_id"] != "auk":
            raise ValueError("operation belongs to the CPU audio-tools engine")
        return self


class AudioToolsTask(EditTask):
    @model_validator(mode="after")
    def cpu_only(self) -> "AudioToolsTask":
        if OPERATION_MAP[self.operation]["engine_id"] != "audio-tools":
            raise ValueError("operation requires the AuK engine")
        if self.num_takes != 1:
            raise ValueError("deterministic CPU edits produce one take")
        return self


def instruction(task: EditTask) -> str:
    p, op = task.parameters, task.operation
    templates = {
        "denoise": "Remove only the background noise, preserve everything else, and output audio of the same length.",
        "dereverb": "Remove only the room reverberation, preserve everything else, and output audio of the same length.",
        "enhance": "Preserve all speakers, remove noise and reverberation, and output clean speech of the same length.",
        "vocals": "Keep only the singing voice and remove everything else.",
        "human_voices": "Keep all human voices, including speech and singing, and remove everything else.",
        "deaccent": "Remove the regional accent while preserving the speaker's voice and content.",
        "whisper": "Convert this speech into a soft whisper while preserving the speaker and content.",
        "normal_voice": "Convert this whispered speech into a normal speaking voice while preserving the speaker and content.",
    }
    if op in templates:
        return templates[op]
    if op == "restore": return f"Repair the {p['damage']} and restore natural, clear speech."
    if op == "speaker_order":
        ordinal = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"][int(p["speaker"]) - 1]
        return f"Keep only the {ordinal} speaker to start talking and remove all other speakers."
    if op == "target_speaker": return f"Keep only the speaker who says \"{p['text']}\" and remove all other speakers."
    if op == "lyrics": return f"Change \"{p['original']}\" to \"{p['replacement']}\" in the vocal recording."
    if op == "speech_replace": return f"Replace '{p['original']}' with '{p['replacement']}'."
    if op == "speech_insert": return f"Add '{p['text']}' {p['position']} '{p['anchor']}'."
    if op == "speech_remove": return f"Remove '{p['text']}'."
    if op == "emotion": return f"Change the emotion to {p['emotion']}."
    if op == "timbre": return f"Keep the spoken content unchanged and change the timbre to: \"{p['description']}\"."
    if op == "nonverbal_remove": return f"Remove all {p['sound']} from the audio."
    if op == "nonverbal_add": return f"Add a {p['sound']} at the {p['position']} of the speech."
    if op == "pitch": return f"{'Raise' if p['semitones'] > 0 else 'Lower'} the pitch by {abs(p['semitones'])} semitones."
    if op == "speed": return f"Adjust the speech speed to {p['factor']}x."
    if op == "ai_volume": return f"{'Increase' if p['db'] > 0 else 'Decrease'} the volume by {abs(p['db'])} dB."
    if op == "tts": return f"Generate speech based on the following description: \"{p['description']}\". The content to speak is: \"{p['text']}\"."
    if op == "reference_tts": return f"Say the following with the same voice: \"{p['text']}\""
    if op == "custom": return p["instruction"]
    return ""


def build_plan(task: EditTask, source_seconds: float | None) -> dict[str, Any]:
    op = OPERATION_MAP[task.operation]
    warnings = []
    if task.operation == "tts":
        source_seconds = 0.0
        end = 0.0
    else:
        if source_seconds is None or not math.isfinite(source_seconds) or not 0 < source_seconds <= MAX_AUDIO_SECONDS:
            raise ValueError("source must contain 0–1800 seconds of audio")
        end = task.end_seconds if task.end_seconds is not None else source_seconds
        if task.start_seconds >= source_seconds or end > source_seconds + 1e-6:
            raise ValueError("selection is outside the source audio")
    length = end - task.start_seconds
    if task.preview and op["chunkable"] and length > 5 and task.operation not in LENGTH_CHANGING:
        length = 5.0
        end = task.start_seconds + length
        warnings.append("プレビューは選択範囲の先頭5秒のみを処理します。")
    target = task.target_seconds if task.target_seconds is not None else length
    if task.operation == "speed":
        target = length / float(task.parameters["factor"])
        if task.target_seconds is not None and abs(task.target_seconds - target) > 0.05:
            raise ValueError("speed target duration must equal selection duration / factor")
    if task.operation == "remove":
        target = 0
        if length >= float(source_seconds):
            raise ValueError("cannot remove the entire recording")
    if task.operation == "fade" and (task.parameters["fade_in"] + task.parameters["fade_out"] > length):
        raise ValueError("fade durations must fit inside the selected range")
    chunks = []
    if op["engine_id"] == "auk":
        warnings.append("AuKは音声を再生成します。編集クリップはモノラル。日本語・歌詞・声質の忠実度は実音声で確認してください。")
        if not op["chunkable"]:
            if length + target > SEQUENCE_BUDGET:
                raise ValueError("this operation cannot be split safely: shorten source + target to at most 29 seconds")
            chunks = [dict(start=0.0, end=length, target_seconds=target, output_start=0.0)]
        else:
            factor = target / length
            chunk_size = min(task.chunk_seconds, SEQUENCE_BUDGET / (1 + factor))
            overlap = task.overlap_seconds
            pos = 0.0
            while pos < length - 1e-7:
                stop = min(length, pos + chunk_size)
                chunks.append(dict(start=pos, end=stop, target_seconds=(stop - pos) * factor, output_start=pos * factor))
                if stop >= length - 1e-7: break
                pos = stop - overlap
            if len(chunks) > 1:
                warnings.append("長尺はアプリ側で分割・重ね合わせます。境界の音色差や分離漏れは試聴確認が必要です。")
    else:
        chunks = [dict(start=0.0, end=length, target_seconds=target, output_start=0.0)]
    if task.auto_extract_vocals:
        if 2 * length > SEQUENCE_BUDGET:
            raise ValueError("vocal extraction before lyric editing requires a source of at most 14.5 seconds")
        warnings.append("歌声抽出→歌詞編集の2段処理。伴奏は生成・再構成しません。")
    mode = "clip" if task.preview else task.output_mode
    if mode == "full" and op["engine_id"] == "auk":
        warnings.append("範囲外は元音声を保持。編集部分だけ元レートへ変換し、モノラルを各チャンネルへ配置します。元の空間情報は復元しません。")
    if mode == "full" and task.operation in {"vocals", "human_voices", "speaker_order", "target_speaker", "lyrics"}:
        warnings.append("選択範囲内の伴奏・他話者は保持しません。伴奏付きの再ミックスには別途伴奏ステムが必要です。")
    if mode == "full" and abs(target - length) > .05:
        warnings.append("編集後の長さが変わるため、選択範囲より後ろの音声を移動します（リップル編集）。")
    return dict(schema_version=1, operation=task.operation, engine_id=op["engine_id"],
                start_seconds=task.start_seconds, end_seconds=end, source_seconds=source_seconds,
                selected_seconds=length, target_seconds=target, output_mode=mode,
                output_seconds=(float(source_seconds) - length + target) if mode == "full" else target,
                instruction=instruction(task), chunks=chunks, calls_per_take=len(chunks) + int(task.auto_extract_vocals),
                warnings=warnings)
