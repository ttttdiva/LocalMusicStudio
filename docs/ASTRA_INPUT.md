# Audio-focused video input for Astra

Use this utility when the receiving model or client accepts video but does not
accept an audio file directly. It discards the source picture and makes a black
64 x 64 H.264 MP4 at 1 fps, retaining the first audio track. Compatible mono or
stereo AAC-LC at 44.1/48 kHz is copied without re-encoding if its reported
bitrate is at or below the new size target (with a 5% encoder tolerance):
96 kbps (mono) or 160 kbps (stereo).
Other audio is encoded as AAC-LC at these target bitrates, approximately
half the previous stereo target of 320 kbps. Existing low-bitrate audio in
other codecs may not become smaller. Multichannel audio is downmixed to stereo;
other sample rates are resampled to 48 kHz. There is no trimming, loudness
normalization, or deliberate change to tempo/pitch. AAC encoding is lossy;
retain the original for precision audio analysis.

## Windows drag and drop

Drop one or multiple audio/video files onto `prepare_astra_video.bat` in the
repository root. FFmpeg and FFprobe must be available on PATH; the BAT uses the
project's Python environment if present, otherwise Python on PATH.

The resulting files are saved under `outputs/astra-input/` as
`<original-name>.astra.mp4`, with numbered suffixes on filename collisions.
The original files are untouched. The outputs are gitignored. The converter
prints the input and output sizes in MB.

## CLI (including non-Windows)

```sh
python scripts/music_production/prepare_astra_video.py "reference.mp3" "reference.mp4"
```

Optionally specify an output directory using `--output-dir`. Keep generated
media in the repository's ignored output directory unless explicitly authorized
otherwise. One failed conversion does not stop the remaining inputs.

This is a media preparation utility, not a music analysis or model invocation.
The ability of a particular Astra client to ingest the resulting MP4 must be
checked in that client; successful local conversion does not establish it.
