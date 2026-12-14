"""Render a prepared external-audio request using the pinned official Python pipeline.

The upstream HTTP service is unmodified. This separate CLI uses official
Session, Timeline, Pipeline and worker commands; it supplies the otherwise
unavailable reference slot or an external retake cursor.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from flash_external_assets import LATENT_REV, TOKENIZER_REV
from flash_external_contract import (
    FPS, HOP, RATE, music_cursor, reference_text, validate_codes,
    validate_duration, validate_latent,
)


def run(args):
    import numpy as np
    import soundfile as sf
    from tokenizers import Tokenizer

    from acemusic.audio_output import committed_pcm, write_wav
    from acemusic.backend import worker_commands
    from acemusic.host.logging_setup import configure
    from acemusic.lm import contract
    from acemusic.options import validate_options
    from acemusic.pipeline import Pipeline
    from acemusic.session import Session

    configure("cli")
    prepared = args.prepared.resolve(strict=True)
    meta = json.loads((prepared / "prepared.json").read_text(encoding="utf-8"))
    mode, frames = meta["mode"], meta["frames"]
    if (meta.get("schema") != 1 or meta.get("tokenizer_revision") != TOKENIZER_REV
            or meta.get("sample_rate") != RATE or type(frames) is not int
            or not 0 < frames <= 600 * FPS or mode not in ("continue", "reference")):
        raise ValueError("invalid preparation receipt")
    codes = validate_codes(np.load(prepared / "codes.npy", allow_pickle=False), frames)
    if mode == "continue":
        if meta.get("latent_revision") != LATENT_REV or frames % 2:
            raise ValueError("incompatible or unaligned continuation")
        latent = validate_latent(np.load(prepared / "latent.npy", allow_pickle=False), frames)
        pcm = np.load(prepared / "pcm.npy", allow_pickle=False)
        if pcm.shape != (frames * HOP, 2) or pcm.dtype != np.float32 or not np.isfinite(pcm).all():
            raise ValueError("invalid retained PCM")
        if np.max(np.abs(pcm)) > 1:
            raise ValueError("source PCM exceeds full scale; use a normalized copy to avoid clipping the retained prefix")
        validate_duration(args.duration, frames)
        if args.score:
            raise ValueError("use reference mode for a score-conditioned cover")
    else:
        validate_duration(args.duration, 0)
        if frames > 40 * FPS:
            raise ValueError("reference is longer than 40 seconds")
        latent = pcm = None

    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    model_dir = args.models.resolve(strict=True)
    # Tokenizer.json is already part of the verified official model installation.
    target = (args.target or model_dir / "lm").resolve(strict=True)
    tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
    first, last = (tokenizer.token_to_id(f"<|{raw:05d}|>") for raw in (0, 32767))
    if first is None or last is None or last - first != 32767:
        raise ValueError("official codec vocabulary is incompatible")
    for raw in (0, 1, 17, 1024, 32767):
        token = f"<|{raw:05d}|>"
        if tokenizer.encode(token, add_special_tokens=False).ids != [first + raw]:
            raise ValueError(f"invalid official tokenizer mapping: {token}")

    score = args.score.read_text(encoding="utf-8-sig") if args.score else None
    lyrics = args.lyrics_file.read_text(encoding="utf-8-sig") if args.lyrics_file else ""
    values = dict(caption=args.caption, lyrics=lyrics, duration=args.duration,
                  seed=args.seed, abc=bool(score), score=score, bpm=args.bpm,
                  keyscale=args.keyscale, timesignature=args.timesignature,
                  streaming=True, music=True)
    options = validate_options(values)
    score = options.get("score")
    reference = reference_text(codes) if mode == "reference" else "none"
    user = contract.prepare_user_prompt(options["caption"], options["lyrics"])
    chat = contract.build_chat_prompt(
        user + f"\n\n# Reference\n{reference}\nuse_abc: {str(bool(score)).lower()}")
    encode = lambda value: tokenizer.encode(value, add_special_tokens=False).ids
    # The plan-only pass uses the same explicit reference prompt, and the same
    # total duration as the resumed music pass. It never renders audio.
    plan_root = out / "plan"
    plan_root.mkdir()
    plan_options = dict(options, music=False)
    plan_session = Session(plan_root, plan_options)
    plan_session.state = dict(stage="plan", prefix=encode(chat), ids=[], music_tokens=[])
    pipeline = Pipeline(worker_commands(args), out / "logs", staged=True, quiet=False)
    try:
        pipeline.run(plan_session)
        if plan_session.status != "complete" or not plan_session.state:
            raise RuntimeError(f"Flash planning failed: {plan_session.status}")
        state = plan_session.state
        if not state.get("plan") or not state.get("condition"):
            raise RuntimeError("Flash returned an incomplete plan")
        # Rebuild exactly the official music-stage prefix, but retain the
        # community Reference slot (official run_stages otherwise inserts none).
        if score:
            prefix = chat + state["plan"] + "\n<abc>\n" + score + "\n</abc>\n\n"
        else:
            prefix = chat + state["plan"] + "\n\n"
        retained = codes if mode == "continue" else np.empty(0, dtype=np.int32)
        render_root = out / "render"
        render_root.mkdir()
        session = Session(render_root, options)
        session.state = music_cursor(state, encode(prefix), retained, first, last)
        if mode == "continue":
            # Identical coordinates to Session.fork; keep the actual decoded
            # input PCM, not the lossy reconstruction of its latent.
            session.timeline.latent = latent
            session.timeline.committed = len(pcm)
            session.timeline.retake = True
            session.append(0, pcm, retained=True)
        session.emit("external_audio", mode=mode, input_frames=frames)
        session.save()
        pipeline.run(session)
        if session.status != "complete":
            raise RuntimeError(f"Flash render failed: {session.status}")
        audio = committed_pcm(session.pcm)
        if not len(audio) or not np.isfinite(audio).all():
            raise RuntimeError("no valid rendered audio")
        if mode == "continue":
            if len(audio) <= len(pcm) or not np.array_equal(audio[:len(pcm)], pcm):
                raise RuntimeError("continuation is empty or the retained PCM changed")
            # PCM24 quantization is the only change to the retained PCM (no
            # whole-track loudness normalization). Keep raw float32 in session.
            sf.write(out / "song.tmp.wav", audio, RATE, subtype="PCM_24")
            (out / "song.tmp.wav").replace(out / "song.wav")
            sf.write(out / "extension.tmp.wav", audio[len(pcm):], RATE, subtype="PCM_24")
            (out / "extension.tmp.wav").replace(out / "extension.wav")
        else:
            write_wav(audio, out / "song.wav")
        generated_pcm = audio[len(pcm):] if mode == "continue" else audio
        report = dict(mode=mode, model="ACE-Music-v1-Flash", seed=options["seed"],
                      plan=state["plan"], source=meta, samples=len(audio),
                      seconds=len(audio) / RATE, session=str(session.directory),
                      generated_frames=len(session.state["music_tokens"]) - len(retained),
                      generated_peak=float(np.max(np.abs(generated_pcm))),
                      generated_overrange_samples=int(np.count_nonzero(np.abs(generated_pcm) > 1)),
                      experimental=True)
        (out / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if score:
            (out / "score.abc").write_text(score, encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        pipeline.close()


def main():
    from acemusic.backend import add_model_arguments
    from acemusic.host.encoding import utf8_streams

    utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--lyrics-file", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--duration", required=True, type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bpm", type=float)
    parser.add_argument("--keyscale")
    parser.add_argument("--timesignature")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
