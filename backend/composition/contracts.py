"""The score is the only reference condition supported by YuE2's public API."""
from __future__ import annotations

from fractions import Fraction
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

REVISIONS = {
    "YuE2-3B": "29b3558dd46954a0cd9021dc76d5c91864a0f1c7",
    "YuE2-Vae": "9a94e1d0ea9f8087e98f77fa88df4a4068104d2a",
    "SheetSage2": "eab522a8168e8b8b8c4856bf8609cd86198f01fe",
    "MERT-v2-FullSong": "d8ba1c745e733b3908ce6ad16ebeb17ac7600a42",
}

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

class Note(StrictModel):
    id: str = Field(min_length=1, max_length=80)
    pitch: int = Field(ge=36, le=96)
    start: float = Field(ge=0, le=4096)
    duration: float = Field(ge=0.25, le=256)
    voice: Literal["Vocal", "Ins"] = "Vocal"

class Melody(StrictModel):
    bpm: int = Field(default=120, ge=30, le=300)
    notes: list[Note] = Field(default_factory=list, max_length=4096)

    @model_validator(mode="after")
    def validate_grid(self):
        if len({n.id for n in self.notes}) != len(self.notes):
            raise ValueError("Note IDs must be unique")
        for voice in ("Vocal", "Ins"):
            end = 0.0
            for note in sorted((n for n in self.notes if n.voice == voice), key=lambda n: n.start):
                if any(abs(v * 4 - round(v * 4)) > 1e-6 for v in (note.start, note.duration)):
                    raise ValueError("Notes use a sixteenth-note grid (0.25 beats)")
                if note.start < end - 1e-6:
                    raise ValueError(f"{voice}: overlapping notes are not supported; move or shorten the note")
                end = note.start + note.duration
        return self

def melody_abc(melody: Melody) -> str:
    """Emit explicit accidentals in C, bar splitting and ties; no implicit pitch state."""
    names = ["=C", "^C", "=D", "^D", "=E", "=F", "^F", "=G", "^G", "=A", "^A", "=B"]
    def pitch_name(pitch):
        name = names[pitch % 12]
        octave = pitch // 12 - 5  # MIDI 60 is middle C in ABC.
        return name + ("'" * octave if octave >= 0 else "," * -octave)
    lines = ["X:1", "T:", "M:4/4", "L:1/16", f"Q:1/4={melody.bpm}",
             'V: Vocal clef=treble name="Vocal Melody"', 'V: Ins clef=treble name="Ins Melody"', "K:C"]
    total = max((n.start + n.duration for n in melody.notes), default=4)
    for voice in ("Vocal", "Ins"):
        cursor, tokens = 0.0, []
        def emit(symbol, length):
            nonlocal cursor
            while length > 1e-6:
                piece = min(length, 4 - cursor % 4)
                length -= piece
                units = Fraction(round(piece * 4), 1)
                tokens.append(symbol + str(units) + ("-" if symbol != "z" and length > 1e-6 else ""))
                cursor += piece
                if abs(cursor % 4) < 1e-6: tokens.append("|")
        for note in sorted((n for n in melody.notes if n.voice == voice), key=lambda n: n.start):
            emit("z", note.start - cursor)
            emit(pitch_name(note.pitch), note.duration)
        emit("z", total - cursor)
        lines.extend([f"[V: {voice}]", " ".join(tokens)])
    return "\n".join(lines) + "\n"

class DraftReference(StrictModel):
    source_artifact_id: str = Field(min_length=1, max_length=128)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    transcription_run_id: str | None = None

class Reference(DraftReference):
    @model_validator(mode="after")
    def range_valid(self):
        if not 1 <= self.end_seconds - self.start_seconds <= 300:
            raise ValueError("Reference range must be between 1 and 300 seconds")
        return self

class TranscribeTask(Reference):
    pass

class YueTask(StrictModel):
    caption: str = Field(min_length=1, max_length=12000)
    lyrics: str = Field(min_length=1, max_length=20000)
    seed: int = Field(ge=0, le=2**53-1)
    cot: Literal["full", "melody", "off"] = "full"
    melody: Melody = Field(default_factory=Melody)
    use_melody: bool = False
    reference: Reference | None = None
    cfg_scale: float = Field(default=1, ge=1, le=3)
    max_tokens: int = Field(default=6000, ge=250, le=12000)

    @model_validator(mode="after")
    def conditioning(self):
        if not self.caption.strip() or not self.lyrics.strip():
            raise ValueError("Style and lyrics must not be blank")
        if self.use_melody and (not self.melody.notes or self.cot == "off"):
            raise ValueError("Melody conditioning requires notes and cot=melody/full")
        if self.reference and (not self.use_melody or not self.reference.transcription_run_id):
            raise ValueError("Reference must be transcribed and its reviewed melody enabled")
        return self

class StructuredCaption(StrictModel):
    globalMetadata: str = Field(max_length=12000)
    vocalDetails: str = Field(max_length=12000)
    arrangement: str = Field(max_length=12000)

class CompositionEditor(StrictModel):
    caption: str = Field(max_length=12000)
    lyrics: str = Field(max_length=20000)
    caption_mode: Literal["simple", "structured"]
    structured: StructuredCaption
    instrumental: bool

class CompositionDraft(StrictModel):
    caption: str = Field(default="", max_length=12000)
    lyrics: str = Field(default="", max_length=20000)
    seed: int = Field(default=831001, ge=0, le=2**53-1)
    cot: Literal["full", "melody", "off"] = "melody"
    melody: Melody = Field(default_factory=Melody)
    use_melody: bool = False
    reference: DraftReference | None = None
    cfg_scale: float = Field(default=1, ge=1, le=3)
    max_tokens: int = Field(default=6000, ge=250, le=12000)
    run_ids: list[str] = Field(default_factory=list, max_length=100)
    editor: CompositionEditor | None = None
