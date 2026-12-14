"""Small, invented records. No personal study, browser, model or music required."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.music_production import music_evidence as evidence
from scripts.music_production import music_library as lib


def study(key="one", title="曙", role="melody"):
    return {
        "schema": 1, "revision": 2, "id": key, "title": title, "artist": "Example",
        "aliases": ["ＬＩＧＨＴ"], "pulse": "自由拍", "overview": "二つの音",
        "methods": ["手で記録"],
        "source": {"path": key + " #1.wav", "sha256": hashlib.sha256(key.encode()).hexdigest(),
                   "seconds": 6},
        "sections": [
            dict(id="a", start=0, end=4, title="呼ぶ", heard="独奏", reading="予告", confidence="高"),
            dict(id="b", start=4, end=6, title="答える", heard="合奏", reading="解決", confidence="高"),
        ],
        "details": [dict(id="breath", start=3.5, end=4.1, title="息", heard="空白",
                         reading="待つ", confidence="中")],
        "comparisons": [{"title": "前後", "anchors": ["a", "b"]}],
        "techniques": [dict(id="wait", roles=[role], title="間をとる", family="応答",
                            anchors=["breath", "b"], effect="予期", score="休符", daw="切る",
                            prompt="leave space", risk="拍を失う", test="間を詰める")],
    }


def save(folder, song):
    path = folder / "songs" / (song["id"] + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(song), encoding="utf-8")
    return path


def test_two_sources_and_context(tmp_path, capsys):
    save(tmp_path, study())
    save(tmp_path, study("two", "暮れ", "arrangement"))
    rows = [
        dict(song="one", verdict="like", note="曲だけ", context="全体"),
        dict(song="two", technique="wait", verdict="avoid", context="速い曲", note="遅すぎる"),
    ]
    (tmp_path / "feedback.json").write_text(json.dumps(rows), encoding="utf-8")
    songs, feedback = lib.load_library(tmp_path)
    lib.brief(songs, ["melody=曙#wait", "arrangement=Two"], feedback)
    out = capsys.readouterr().out
    assert "one@2/breath [00:03.500–00:04.100]" in out and "two@2/b" in out
    assert "曲だけ" not in out and "遅すぎる" in out and "速い曲" in out
    lib.find(songs, "空白", "melody")
    out = capsys.readouterr().out
    assert "one#wait" in out and "two#" not in out
    lib.taste(songs, feedback)
    assert "観察 2 曲" in capsys.readouterr().out
    with pytest.raises(ValueError):
        lib.picks(songs, "arrangement=one")


def test_resolve_alias_or_ambiguity():
    songs = {"one": study()}
    assert lib.resolve(songs, "light")["id"] == "one"
    songs["two"] = study("two")
    for query in ("曙", "LIGHT", "Example", "missing", ""):
        with pytest.raises(ValueError):
            lib.resolve(songs, query)


@pytest.mark.parametrize("change", [
    lambda s: s["details"][0].update(end=7),
    lambda s: s["details"][0].update(id="a"),
    lambda s: s["sections"][1].update(start=4.1),
    lambda s: s["sections"][1].update(start=float("nan")),
    lambda s: s["sections"].pop(),
    lambda s: s["source"].update(path="../escape"),
    lambda s: s["source"].update(path="https://example.org/test.wav"),
    lambda s: s["comparisons"][0].update(anchors=["b", "x"]),
    lambda s: s["comparisons"][0].update(listen="test", table=[["part"], ["a"]]),
    lambda s: s["techniques"][0].update(roles=["unknown"]),
    lambda s: s["techniques"][0].update(anchors=["x"]),
    lambda s: s["techniques"][0].pop("test"),
    lambda s: s["techniques"].append(s["techniques"][0]),
])
def test_validation(change):
    s = study()
    change(s)
    with pytest.raises(ValueError):
        lib.validate(s)


def test_duplicate_source_and_broken_feedback(tmp_path):
    s = study()
    save(tmp_path, s)
    other = study("two")
    other["source"] = s["source"]
    path = save(tmp_path, other)
    with pytest.raises(ValueError, match="Duplicate recording"):
        lib.load_library(tmp_path)
    path.unlink()
    (tmp_path / "feedback.json").write_text(json.dumps([
        dict(song="one", technique="gone", verdict="like", context="intro", note="test")]))
    with pytest.raises(ValueError, match="Unknown technique"):
        lib.load_library(tmp_path)


def test_page_escaping_integrity_and_isolation(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "data/music_knowledge"
    monkeypatch.setattr(lib, "ROOT", tmp_path)
    monkeypatch.setattr(lib, "LIBRARY", folder)
    s = study(title="</script><script>unsafe</script>")
    save(folder, s)
    (folder / "songs/broken.json").write_text('{"id":"unfinished"')
    media = tmp_path / s["source"]["path"]
    media.write_bytes(b"one")
    monkeypatch.setattr(sys, "argv", ["music_library", "page", "one"])
    lib.main()
    page = Path(capsys.readouterr().out.strip())
    html = page.read_text(encoding="utf-8")
    assert "one%20%231.wav" in html and s["title"] not in html and "%%PAYLOAD%%" not in html
    lib.make_page(s)
    page.write_text("personal", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing"):
        lib.make_page(s)
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        lib.source(s)


def test_aligned_onset_and_transposition():
    beats = np.arange(5) / 2
    notes = np.array([[0, .1, 60], [.25, .6, 64], [1, 1.1, 61], [1.25, 1.6, 66], [1.75, 2, 68]])
    result = evidence.compare(beats, notes, [(0, 1, 0), (1, 2, 1)])[1]
    assert result["onset_intersection"] == 2 and result["onset_union"] == 3
    assert result["same_relative_pc"] == 1
    with pytest.raises(ValueError, match="same number"):
        evidence.compare(beats, notes, [(0, 1, 0), (1, 1.5, 1)])
    with pytest.raises(ValueError, match="boundaries"):
        evidence.compare(beats, notes, [(0.2, 1, 0)])
    with pytest.raises(ValueError, match="Ambiguous"):
        evidence.compare(beats, np.vstack([notes, notes[0]]), [(0, 1, 0)])


def test_levels_and_invalid_region():
    samples = np.zeros((evidence.RATE, 2))
    samples[::100, :] = .5
    result = evidence.measure(samples, [(0, 1)], [(0, 1), (.5, 2)])["windows"][0]
    assert result["side_mid_db"] is None and result["rms_dbfs"] == -26.0
    assert set(result["median_low_attack_by_beat"]) == {1, 2}
    with pytest.raises(ValueError, match="Out of audio"):
        evidence.measure(samples, [(0, 1.5)])


@pytest.mark.parametrize("name", ["music-reference", "music-production"])
def test_mirrors(name):
    root = Path(__file__).resolve().parents[2]
    path = Path("skills") / name / "SKILL.md"
    assert (root / ".agents" / path).read_bytes() == (root / ".claude" / path).read_bytes()
